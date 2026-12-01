#include "core/runtime/coccl_primitive_dispatch.h"

#include "checks.h"
#include "core/memory/coccl_buffer_management.h"
#include "core/config/coccl_config.h"
#include "core/communication/coccl_frame_exchange.h"
#include "core/pipeline/coccl_pipeline.h"
#include "core/runtime/coccl_group_internal.h"
#include "core/runtime/coccl_prepared_call.h"
#include "runtime/coccl_runtime.h"
#include "collectives.h"
#include "comm.h"
#include "core/compression/compress.h"
#include "group.h"
#include "nccl.h"

#include <array>
#include <limits>
#include <vector>

namespace {

constexpr size_t kMetadataAlignment = 256;

struct cocclSendRecvCallState {
  cocclBufferHandle buffer;
  cocclCompressorView encoded = {};
  cocclCompressorFrameMetadata metadata = {};
  size_t rawBytes = 0;
  size_t metadataOffset = 0;
  bool framed = false;
  bool readMetadata = false;
};

bool sendRecvLayout(size_t count, ncclDataType_t datatype,
                    size_t* rawBytes, size_t* metadataOffset,
                    size_t* allocationBytes) {
  const int typeBytes = ncclTypeSize(datatype);
  if (typeBytes <= 0 ||
      count > std::numeric_limits<size_t>::max() / (size_t)typeBytes) {
    return false;
  }
  *rawBytes = count * (size_t)typeBytes;
  if (*rawBytes > std::numeric_limits<size_t>::max() -
                      (kMetadataAlignment - 1)) {
    return false;
  }
  *metadataOffset =
      (*rawBytes + kMetadataAlignment - 1) & ~(kMetadataAlignment - 1);
  if (*metadataOffset > std::numeric_limits<size_t>::max() -
                            sizeof(cocclCompressorFrameMetadata)) {
    return false;
  }
  *allocationBytes =
      *metadataOffset + sizeof(cocclCompressorFrameMetadata);
  return true;
}

cocclCompressorFrameMetadata* deviceMetadata(
    const cocclSendRecvCallState& state) {
  return reinterpret_cast<cocclCompressorFrameMetadata*>(
      static_cast<char*>(state.buffer.ptr) + state.metadataOffset);
}

cocclPreparedCall directCall(
    const void* sendbuff, void* recvbuff, size_t count,
    ncclDataType_t datatype, int peer, ncclFunc_t func, ncclComm_t comm,
    cudaStream_t stream) {
  cocclPreparedCall prepared;
  prepared.info.sendbuff = sendbuff;
  prepared.info.recvbuff = recvbuff;
  prepared.info.count = count;
  prepared.info.datatype = datatype;
  prepared.info.peer = peer;
  prepared.info.func = func;
  prepared.info.operation = cocclOperation::SendRecv;
  prepared.info.comm = comm;
  prepared.info.stream = stream;
  return prepared;
}

ncclResult_t submitDirect(cocclPreparedCall* prepared) {
  if (prepared->info.count == 0) {
    return ncclGroupDepth > 0
        ? cocclGroupEnqueueNative(&prepared->info)
        : cocclReplayNativeCall(prepared->info);
  }
  return cocclEnqueueExplicitCall(
      &prepared->info, cocclAlgorithmNone);
}

void* sendRecvCompressor(const cocclPreparedCall& prepared) {
  const cocclInfo& info = prepared.info;
  const cocclCompressionScope scope =
      info.comm->rankToNode[info.peer] == info.comm->node
      ? cocclCompressionScope::Intra
      : cocclCompressionScope::Inter;
  return prepared.compressors.get(scope);
}

}  // namespace

namespace {

// Direct path: per-call frame exchange with an explicit payload copy through
// the per-communicator buffer. This is the default; the pipeline-batch path
// below is opt-in through [pipeline] batch_enabled.
ncclResult_t runDirectBatch(
    const cocclPreparedCall* calls, size_t count) {
  ncclResult_t ret = ncclSuccess;
  std::vector<cocclSendRecvCallState> states(count);
  std::vector<cocclFrameExchange> metadataExchanges(count);
  std::vector<cocclFrameExchange> payloadExchanges(count);

  CUDACHECKGOTO(cudaSetDevice(calls[0].info.comm->cudaDev), ret, exit);
  for (size_t i = 0; i < count; ++i) {
    const cocclPreparedCall& prepared = calls[i];
    const cocclInfo& info = prepared.info;
    cocclSendRecvCallState& state = states[i];
    void* const compressor = sendRecvCompressor(prepared);
    size_t allocationBytes = 0;
    if (!sendRecvLayout(info.count, info.datatype, &state.rawBytes,
                        &state.metadataOffset, &allocationBytes)) {
      ret = ncclInvalidArgument;
      goto exit;
    }
    NCCLCHECKGOTO(cocclGetBufferForComm(
                      info.comm, info.comm, allocationBytes,
                      cocclBufferRegistrationKind::Ordinary, info.stream,
                      &state.buffer),
                  ret, exit);

    cocclCompressorFrameMetadata* metadata = deviceMetadata(state);
    state.framed = cocclCompressorSupports(
        compressor, cocclCompressorCapabilityFramed);
    if (info.func == ncclFuncSend) {
      const cocclCompressorView input = {
          const_cast<void*>(info.sendbuff), state.rawBytes, state.rawBytes,
          info.count, 1, info.datatype, nullptr, 0};
      state.encoded = {
          state.buffer.ptr, state.rawBytes, 0, 0, 1, ncclInt8,
          state.framed ? metadata : nullptr,
          state.framed ? state.rawBytes : 0};
      NCCLCHECKGOTO(ncclCompress(
                        compressor, input, &state.encoded,
                        info.comm->rank, info.stream),
                    ret, exit);

      if (state.framed) {
        state.readMetadata = true;
      } else {
        state.metadata.payloadBytes = state.encoded.bytes;
        state.metadata.encoding =
            state.encoded.datatype == COCCL_COMPRESSOR_RAW_PASSTHROUGH
            ? cocclCompressorFrameRaw
            : cocclCompressorFrameEncoded;
        state.metadata.reserved = 0;
        CUDACHECKGOTO(cudaMemcpyAsync(
                          metadata, &state.metadata, sizeof(state.metadata),
                          cudaMemcpyHostToDevice, info.stream),
                      ret, exit);
      }
    } else {
      state.readMetadata = true;
    }

    metadataExchanges[i] = {
        info.peer,
        info.func == ncclFuncSend ? metadata : nullptr,
        info.func == ncclFuncRecv ? metadata : nullptr,
        info.func == ncclFuncSend ? sizeof(*metadata) : 0,
        info.func == ncclFuncRecv ? sizeof(*metadata) : 0,
        sizeof(*metadata), info.comm, info.stream};
  }

  NCCLCHECKGOTO(cocclCommitFrameExchange(
                    metadataExchanges.data(), metadataExchanges.size()),
                ret, exit);

  for (size_t i = 0; i < count; ++i) {
    if (!states[i].readMetadata) continue;
    CUDACHECKGOTO(cudaMemcpyAsync(
                      &states[i].metadata, deviceMetadata(states[i]),
                      sizeof(states[i].metadata), cudaMemcpyDeviceToHost,
                      calls[i].info.stream),
                  ret, exit);
  }
  for (size_t i = 0; i < count; ++i) {
    if (!states[i].readMetadata) continue;
    CUDACHECKGOTO(cudaStreamSynchronize(calls[i].info.stream), ret, exit);
  }

  for (size_t i = 0; i < count; ++i) {
    const cocclInfo& info = calls[i].info;
    cocclSendRecvCallState& state = states[i];
    if (!cocclFrameMetadataValid(state.metadata, state.rawBytes)) {
      ret = ncclInvalidUsage;
      goto exit;
    }
    payloadExchanges[i] = {
        info.peer,
        info.func == ncclFuncSend ? state.encoded.data : nullptr,
        info.func == ncclFuncRecv ? state.buffer.ptr : nullptr,
        info.func == ncclFuncSend
            ? (size_t)state.metadata.payloadBytes : 0,
        info.func == ncclFuncRecv
            ? (size_t)state.metadata.payloadBytes : 0,
        state.rawBytes, info.comm, info.stream};
  }

  NCCLCHECKGOTO(cocclCommitFrameExchange(
                    payloadExchanges.data(), payloadExchanges.size()),
                ret, exit);

  for (size_t i = 0; i < count; ++i) {
    const cocclPreparedCall& prepared = calls[i];
    const cocclInfo& info = prepared.info;
    cocclSendRecvCallState& state = states[i];
    void* const compressor = sendRecvCompressor(prepared);
    if (info.func != ncclFuncRecv) continue;

    cocclCompressorView input = {};
    input.data = state.buffer.ptr;
    input.chunks = 1;
    if (state.framed) {
      input.capacityBytes = state.rawBytes;
      input.bytes = state.rawBytes;
      input.elements = state.rawBytes;
      input.datatype = ncclInt8;
      input.frameMetadata = deviceMetadata(state);
      input.frameStrideBytes = state.rawBytes;
    } else {
      input.capacityBytes = (size_t)state.metadata.payloadBytes;
      input.bytes = (size_t)state.metadata.payloadBytes;
      input.elements = (size_t)state.metadata.payloadBytes;
      input.datatype =
          state.metadata.encoding == cocclCompressorFrameRaw
          ? COCCL_COMPRESSOR_RAW_PASSTHROUGH
          : ncclInt8;
    }
    cocclCompressorView output = {
        info.recvbuff, state.rawBytes, 0, info.count, 1,
        info.datatype, nullptr, 0};
    NCCLCHECKGOTO(ncclDecompress(
                      compressor, input, &output, info.stream),
                  ret, exit);
  }

exit:
  for (size_t i = 0; i < count; ++i) {
    if (states[i].buffer.ptr == nullptr) continue;
    const ncclResult_t releaseResult =
        cocclReleaseBuffer(&states[i].buffer, calls[i].info.stream);
    if (ret == ncclSuccess) ret = releaseResult;
  }
  return ret;
}

}  // namespace

NCCL_API(ncclResult_t, cocclSendComp, const void* sendbuff, size_t count,
  ncclDataType_t datatype, int peer, ncclComm_t comm, cudaStream_t stream);
ncclResult_t cocclSendComp(const void* sendbuff, size_t count,
  ncclDataType_t datatype, int peer, ncclComm_t comm, cudaStream_t stream) {
  if (comm == nullptr) return ncclInvalidArgument;
  cocclPreparedCall prepared = directCall(
      sendbuff, nullptr, count, datatype, peer, ncclFuncSend, comm, stream);
  return submitDirect(&prepared);
}

NCCL_API(ncclResult_t, cocclRecvDecomp, void* recvbuff, size_t count,
  ncclDataType_t datatype, int peer, ncclComm_t comm, cudaStream_t stream);
ncclResult_t cocclRecvDecomp(void* recvbuff, size_t count,
  ncclDataType_t datatype, int peer, ncclComm_t comm, cudaStream_t stream) {
  if (comm == nullptr) return ncclInvalidArgument;
  cocclPreparedCall prepared = directCall(
      nullptr, recvbuff, count, datatype, peer, ncclFuncRecv, comm, stream);
  return submitDirect(&prepared);
}

namespace {

// Pipeline path: one two-stage pipeline per message (Compress+SendRecv for a
// send, SendRecv+Decompress for a recv). The compressed payload stays in the
// caller's buffer, and the plan, frame-metadata and payload waves are shared
// by every message of the group so sends and recvs meet on the same wave.
ncclResult_t runPipelineBatch(
    const cocclPreparedCall* calls, size_t count) {
  std::vector<std::array<cocclPipelineStage, 2>> stages(count);
  std::vector<cocclPipelineSpec> specs;
  std::vector<cocclInfo> nativeCalls;
  specs.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    const cocclInfo& info = calls[i].info;
    void* const compressor = sendRecvCompressor(calls[i]);
    if (compressor == nullptr) {
      nativeCalls.push_back(info);
      continue;
    }
    const cocclPipelineStage exchange = cocclPipelineSendRecv(
        info.comm, info.peer,
        info.func == ncclFuncSend ? cocclPipelineSend : cocclPipelineRecv,
        compressor);
    if (info.func == ncclFuncSend) {
      stages[i] = {cocclPipelineCompress(compressor), exchange};
    } else {
      stages[i] = {exchange, cocclPipelineDecompress()};
    }
    const void* buffer =
        info.func == ncclFuncSend ? info.sendbuff : info.recvbuff;
    specs.push_back({
        info.func == ncclFuncSend ? "send" : "recv",
        buffer, const_cast<void*>(buffer), info.count, 1, info.datatype,
        info.comm, info.stream, stages[i].data(), 2,
        cocclPipelineInPlaceSameBuffer,
        cocclPipelineInputContiguous});
  }
  return cocclRunPipelineBatch(specs.data(), specs.size(),
                               nativeCalls.data(), nativeCalls.size());
}

}  // namespace

ncclResult_t cocclExecuteSendRecvBatch(
    const cocclPreparedCall* calls, size_t count) {
  return cocclGetConfig().pipeline.batchEnabled
      ? runPipelineBatch(calls, count)
      : runDirectBatch(calls, count);
}

ncclResult_t cocclExecuteSendRecv(const cocclPreparedCall* prepared) {
  return cocclExecuteSendRecvBatch(prepared, 1);
}
