#include "core/pipeline/coccl_pipeline_internal.h"

#include "checks.h"
#include "collectives.h"
#include "comm.h"
#include "core/compression/compress.h"
#include "core/pipeline/coccl_pipeline_layout.h"
#include "debug.h"
#include "runtime/coccl_runtime.h"

#include <stdlib.h>

namespace {

bool buffersOverlap(const void* first, size_t firstBytes,
                    const void* second, size_t secondBytes) {
  const uintptr_t firstBegin = reinterpret_cast<uintptr_t>(first);
  const uintptr_t secondBegin = reinterpret_cast<uintptr_t>(second);
  return firstBegin < secondBegin + secondBytes &&
      secondBegin < firstBegin + firstBytes;
}

ncclResult_t ensureFrameMetadataCapacity(
    cocclPipelineFrameResources* resources, size_t frames) {
  if (resources->metadataCapacity >= frames) return ncclSuccess;
  const size_t bytes =
      frames * sizeof(cocclCompressorFrameMetadata);
  cocclCompressorFrameMetadata* sendMetadata = nullptr;
  cocclCompressorFrameMetadata* recvMetadata = nullptr;
  CUDACHECK(cudaHostAlloc(
      reinterpret_cast<void**>(&sendMetadata), bytes,
      cudaHostAllocPortable));
  const cudaError_t recvResult = cudaHostAlloc(
      reinterpret_cast<void**>(&recvMetadata), bytes,
      cudaHostAllocPortable);
  if (recvResult != cudaSuccess) {
    (void)cudaFreeHost(sendMetadata);
    return ncclUnhandledCudaError;
  }
  if (resources->sendMetadata != nullptr) {
    (void)cudaFreeHost(resources->sendMetadata);
  }
  if (resources->recvMetadata != nullptr) {
    (void)cudaFreeHost(resources->recvMetadata);
  }
  resources->sendMetadata = sendMetadata;
  resources->recvMetadata = recvMetadata;
  resources->metadataCapacity = frames;
  return ncclSuccess;
}

ncclResult_t ensureFrameExchangeCapacity(
    cocclPipelineFrameResources* resources, size_t count) {
  if (resources->exchangeCapacity >= count) return ncclSuccess;
  void* storage =
      realloc(resources->exchanges, count * sizeof(cocclFrameExchange));
  if (storage == nullptr) return ncclSystemError;
  resources->exchanges = static_cast<cocclFrameExchange*>(storage);
  resources->exchangeCapacity = count;
  return ncclSuccess;
}

ncclResult_t readFrameMetadata(
    const cocclPipelineStageContext* context,
    const cocclPipelineEdge* edge,
    const cocclPipelineStageOutput* output, size_t outputFrames,
    cudaStream_t stream) {
  const size_t capacity = edge->logicalChunks > outputFrames
      ? edge->logicalChunks : outputFrames;
  NCCLCHECK(ensureFrameMetadataCapacity(
      context->frameResources, capacity));
  CUDACHECK(cudaMemcpyAsync(
      context->frameResources->sendMetadata, edge->frameMetadata,
      edge->logicalChunks * sizeof(cocclCompressorFrameMetadata),
      cudaMemcpyDeviceToHost, stream));
  CUDACHECK(cudaMemcpyAsync(
      context->frameResources->recvMetadata, output->frameMetadata,
      outputFrames * sizeof(cocclCompressorFrameMetadata),
      cudaMemcpyDeviceToHost, stream));
  CUDACHECK(cudaStreamSynchronize(stream));
  return ncclSuccess;
}

ncclResult_t runCompress(const cocclPipelineStageContext* context,
                         const cocclPipelineStage* stage,
                         cocclPipelineEdge* edge,
                         const cocclPipelineStageOutput* output,
                         cudaStream_t stream) {
  const cocclCompressorView input = {
      edge->ptr, edge->bytes, edge->bytes, edge->totalElements,
      edge->logicalChunks, edge->datatype, edge->frameMetadata,
      edge->frameStrideBytes};
  cocclCompressorView encoded = {
      output->ptr, output->capacityBytes, 0, 0, edge->logicalChunks,
      ncclInt8, output->frameMetadata, output->frameStrideBytes};
  NCCLCHECK(ncclCompress(
      stage->compressor, input, &encoded, context->ownerComm->rank,
      stream, &context->compressorScope));
  if (output->frameMetadata != nullptr &&
      !cocclCompressorSupports(
          stage->compressor, cocclCompressorCapabilityFramed)) {
    const cocclCompressorFrameMetadata metadata = {
        encoded.bytes,
        encoded.datatype == COCCL_COMPRESSOR_RAW_PASSTHROUGH
            ? cocclCompressorFrameRaw
            : cocclCompressorFrameEncoded,
        0};
    CUDACHECK(cudaMemcpyAsync(
        output->frameMetadata, &metadata, sizeof(metadata),
        cudaMemcpyHostToDevice, stream));
    encoded.frameMetadata = output->frameMetadata;
    encoded.frameStrideBytes = output->frameStrideBytes;
  }
  edge->ptr = encoded.data;
  edge->bytes = encoded.bytes;
  edge->totalElements = encoded.elements;
  edge->datatype = encoded.datatype;
  edge->logicalChunks = encoded.chunks;
  edge->compressor = stage->compressor;
  edge->frameMetadata = encoded.frameMetadata;
  edge->frameStrideBytes = encoded.frameStrideBytes;
  return ncclSuccess;
}

ncclResult_t runAllToAll(const cocclPipelineStageContext* context,
                         const cocclPipelineStage* stage,
                         cocclPipelineEdge* edge,
                         const cocclPipelineStageOutput* output,
                         cudaStream_t stream) {
  if (edge->frameMetadata != nullptr) {
    NCCLCHECK(cocclPreparePipelineFrameExchange(
        context, stage, edge, output, stream));
    return cocclCommitPipelineFrameExchange(
        context, stage, edge, output, stream);
  }
  const size_t sendBytes = edge->bytes / (size_t)stage->comm->nRanks;
  const ncclResult_t nativeResult = cocclBackendAllToAll(
      edge->ptr, output->ptr, sendBytes, ncclUint8, stage->comm, stream);
  if (nativeResult != ncclSuccess) {
    WARN("COCCL native a2a failed (no frame metadata): result=%d ranks=%d "
         "edgeBytes=%zu sendBytes=%zu chunks=%zu send=%p recv=%p",
         (int)nativeResult, stage->comm->nRanks, edge->bytes, sendBytes,
         edge->logicalChunks, edge->ptr, output->ptr);
  }
  NCCLCHECK(nativeResult);
  edge->ptr = output->ptr;
  return ncclSuccess;
}

ncclResult_t runAllGather(const cocclPipelineStageContext* context,
                          const cocclPipelineStage* stage,
                          cocclPipelineEdge* edge,
                          const cocclPipelineStageOutput* output,
                          cudaStream_t stream) {
  if (edge->frameMetadata != nullptr) {
    NCCLCHECK(cocclPreparePipelineFrameExchange(
        context, stage, edge, output, stream));
    return cocclCommitPipelineFrameExchange(
        context, stage, edge, output, stream);
  }
  NCCLCHECK(cocclBackendAllGather(edge->ptr, output->ptr, edge->bytes, ncclUint8,
                          stage->comm, stream));
  const size_t ranks = (size_t)stage->comm->nRanks;
  edge->ptr = output->ptr;
  edge->bytes *= ranks;
  edge->totalElements *= ranks;
  edge->logicalChunks *= ranks;
  return ncclSuccess;
}

// Decodes each gathered frame straight into the chunk owning it. Stacked
// AllGather stages produce block peer-major order, so chunk i belongs to the
// global rank recorded in outputChunkOwner; a linear decode would silently
// misplace data whenever that mapping is not the identity. Restored from the
// pre-2.27 pipeline: when one slice holds the whole buffer, writing straight
// into the owner positions removes the staging buffer and the trailing
// unpackSlice copy (RESULTS-M6 section 9: 1.0-4.2 ms per call at 64-256 MiB).
ncclResult_t runPermutedDecompress(const cocclPipelineStageContext* context,
                                   const cocclPipelineEdge* edge,
                                   const cocclPipelineStageOutput* output,
                                   cudaStream_t stream) {
  const size_t chunks = edge->logicalChunks;
  const size_t nodes = (size_t)context->nNodes;
  const size_t ranksPerNode = (size_t)context->ranksPerNode;
  const int* owners = context->outputChunkOwner;
  if (nodes == 0 || ranksPerNode == 0 || owners == nullptr ||
      chunks != nodes * ranksPerNode) {
    return ncclInvalidArgument;
  }
  size_t sourceStride = edge->frameStrideBytes;
  if (sourceStride == 0) sourceStride = edge->bytes / chunks;
  const size_t chunkBytes = context->rawSliceBytes;
  for (size_t chunk = 0; chunk < chunks; ++chunk) {
    const size_t owner = (size_t)owners[chunk];
    cocclCompressorView input = {
        static_cast<char*>(edge->ptr) + chunk * sourceStride,
        sourceStride, sourceStride, sourceStride, 1, edge->datatype,
        edge->frameMetadata == nullptr
            ? nullptr : edge->frameMetadata + chunk,
        edge->frameStrideBytes};
    cocclCompressorView decoded = {
        static_cast<char*>(output->ptr) + owner * chunkBytes,
        chunkBytes, chunkBytes, context->rawSliceCount, 1,
        context->rawDatatype, nullptr, 0};
    NCCLCHECK(ncclDecompress(
        edge->compressor, input, &decoded, stream,
        &context->compressorScope));
  }
  return ncclSuccess;
}

ncclResult_t runDecompress(const cocclPipelineStageContext* context,
                           const cocclPipelineStage*,
                           cocclPipelineEdge* edge,
                           const cocclPipelineStageOutput* output,
                           cudaStream_t stream) {
  const bool directPermuted =
      context->outputLayout == cocclPipelineOutputHierarchicalAllGather &&
      context->outputChunkOwner != nullptr &&
      context->rawSliceBytes == context->rawChunkBytes &&
      edge->logicalChunks > 1;
  if (directPermuted) {
    NCCLCHECK(runPermutedDecompress(context, edge, output, stream));
    const size_t chunks = edge->logicalChunks;
    edge->ptr = output->ptr;
    edge->bytes = context->rawSliceBytes * chunks;
    edge->totalElements = context->rawSliceCount * chunks;
    edge->datatype = context->rawDatatype;
    edge->logicalChunks = chunks;
    edge->compressor = nullptr;
    edge->frameMetadata = nullptr;
    edge->frameStrideBytes = 0;
    return ncclSuccess;
  }
  const cocclCompressorView input = {
      edge->ptr, edge->bytes, edge->bytes, edge->totalElements,
      edge->logicalChunks, edge->datatype, edge->frameMetadata,
      edge->frameStrideBytes};
  cocclCompressorView decoded = {
      output->ptr, output->capacityBytes, 0,
      context->rawSliceCount * edge->logicalChunks,
      edge->logicalChunks, context->rawDatatype, nullptr, 0};
  NCCLCHECK(ncclDecompress(
      edge->compressor, input, &decoded, stream, &context->compressorScope));
  edge->ptr = decoded.data;
  edge->bytes = decoded.bytes;
  edge->totalElements = decoded.elements;
  edge->datatype = decoded.datatype;
  edge->logicalChunks = decoded.chunks;
  edge->compressor = nullptr;
  edge->frameMetadata = nullptr;
  edge->frameStrideBytes = 0;
  return ncclSuccess;
}

ncclResult_t runDecompReduceComp(
    const cocclPipelineStageContext* context,
    const cocclPipelineStage* stage, cocclPipelineEdge* edge,
    const cocclPipelineStageOutput* output, cudaStream_t stream) {
  const size_t outputChunks = edge->logicalChunks / stage->reduceChunks;
  size_t reductionElements = 0;
  if (!cocclPipelineCheckedMultiply(context->rawSliceCount, outputChunks,
                                    &reductionElements)) {
    return ncclInvalidArgument;
  }

  const cocclCompressorView input = {
      edge->ptr, edge->bytes, edge->bytes, edge->totalElements,
      edge->logicalChunks, edge->datatype, edge->frameMetadata,
      edge->frameStrideBytes};
  cocclCompressorView encoded = {
      output->ptr, output->capacityBytes, 0, 0, outputChunks,
      ncclInt8, output->frameMetadata, output->frameStrideBytes};
  NCCLCHECK(ncclDecompReduceComp(
      edge->compressor, stage->compressor, context->ownerComm,
      input, &encoded,
      stage->reduceChunks, context->rawDatatype, reductionElements,
      stream));
  edge->ptr = encoded.data;
  edge->bytes = encoded.bytes;
  edge->totalElements = encoded.elements;
  edge->datatype = encoded.datatype;
  edge->logicalChunks = encoded.chunks;
  edge->compressor = stage->compressor;
  edge->frameMetadata = encoded.frameMetadata;
  edge->frameStrideBytes = encoded.frameStrideBytes;
  return ncclSuccess;
}

ncclResult_t runDecompressReduce(
    const cocclPipelineStageContext* context,
    const cocclPipelineStage* stage, cocclPipelineEdge* edge,
    const cocclPipelineStageOutput* output, cudaStream_t stream) {
  const size_t outputChunks = edge->logicalChunks / stage->reduceChunks;
  size_t reductionElements = 0;
  if (!cocclPipelineCheckedMultiply(context->rawSliceCount, outputChunks,
                                    &reductionElements)) {
    return ncclInvalidArgument;
  }
  const cocclCompressorView input = {
      edge->ptr, edge->bytes, edge->bytes, edge->totalElements,
      edge->logicalChunks, edge->datatype, edge->frameMetadata,
      edge->frameStrideBytes};
  cocclCompressorView reduced = {
      output->ptr, output->capacityBytes, 0, reductionElements,
      outputChunks, context->rawDatatype, nullptr, 0};
  NCCLCHECK(ncclDecompressReduce(
      edge->compressor, context->ownerComm, input, &reduced,
      stage->reduceChunks, stream));
  edge->ptr = reduced.data;
  edge->bytes = reduced.bytes;
  edge->totalElements = reduced.elements;
  edge->datatype = reduced.datatype;
  edge->logicalChunks = reduced.chunks;
  edge->compressor = nullptr;
  edge->frameMetadata = nullptr;
  edge->frameStrideBytes = 0;
  return ncclSuccess;
}

ncclResult_t runReduceScatter(
    const cocclPipelineStageContext* context,
    const cocclPipelineStage* stage, cocclPipelineEdge* edge,
    const cocclPipelineStageOutput* output, cudaStream_t stream) {
  const size_t outputChunks =
      edge->logicalChunks / (size_t)stage->comm->nRanks;
  const size_t recvcount = context->rawSliceCount * outputChunks;
  NCCLCHECK(cocclBackendReduceScatter(
      edge->ptr, output->ptr, recvcount, context->rawDatatype, ncclSum,
      stage->comm, stream));
  edge->ptr = output->ptr;
  edge->bytes = recvcount * (size_t)ncclTypeSize(context->rawDatatype);
  edge->totalElements = recvcount;
  edge->datatype = context->rawDatatype;
  edge->logicalChunks = outputChunks;
  edge->compressor = nullptr;
  edge->frameMetadata = nullptr;
  edge->frameStrideBytes = 0;
  return ncclSuccess;
}

ncclResult_t runPack(const cocclPipelineStageContext* context,
                     const cocclPipelineStage*, cocclPipelineEdge* edge,
                     const cocclPipelineStageOutput* output,
                     cudaStream_t stream) {
  NCCLCHECK(cocclLaunchPackSlice(
      edge->ptr, context->rawChunkBytes, output->ptr,
      context->rawSliceBytes, edge->logicalChunks, context->inputLayout,
      context->nNodes, context->ranksPerNode,
      context->inputLayout == cocclPipelineInputHierarchicalSwizzle
          ? context->inputChunkPosition
          : nullptr,
      stream));
  edge->ptr = output->ptr;
  return ncclSuccess;
}

ncclResult_t runUnpack(const cocclPipelineStageContext* context,
                       const cocclPipelineStage*, cocclPipelineEdge* edge,
                       const cocclPipelineStageOutput* output,
                       cudaStream_t stream) {
  NCCLCHECK(cocclLaunchUnpackSlice(
      edge->ptr, output->ptr, context->rawChunkBytes,
      context->rawSliceBytes, edge->logicalChunks,
      context->outputLayout, context->nNodes,
      context->ranksPerNode,
      context->outputLayout == cocclPipelineOutputHierarchicalAllGather
          ? context->outputChunkOwner
          : nullptr,
      stream));
  edge->ptr = output->ptr;
  return ncclSuccess;
}

ncclResult_t runSendRecv(const cocclPipelineStageContext* context,
                         const cocclPipelineStage* stage,
                         cocclPipelineEdge* edge,
                         const cocclPipelineStageOutput* output,
                         cudaStream_t stream) {
  NCCLCHECK(cocclPreparePipelineFrameExchange(
      context, stage, edge, output, stream));
  return cocclCommitPipelineFrameExchange(
      context, stage, edge, output, stream);
}

typedef ncclResult_t (*StageHandler)(
    const cocclPipelineStageContext*, const cocclPipelineStage*,
    cocclPipelineEdge*, const cocclPipelineStageOutput*, cudaStream_t);

static_assert(cocclPipelineStageCompress == 0 &&
                  cocclPipelineStageAllToAll == 1 &&
                  cocclPipelineStageAllGather == 2 &&
                  cocclPipelineStageDecompReduceComp == 3 &&
                  cocclPipelineStageDecompressReduce == 4 &&
                  cocclPipelineStageDecompress == 5 &&
                  cocclPipelineStageReduceScatter == 6 &&
                  cocclPipelineStagePack == 7 &&
                  cocclPipelineStageUnpack == 8,
              "pipeline stage kinds must match the handler table");

const StageHandler handlers[kCocclPipelineStageKindCount] = {
    runCompress, runAllToAll, runAllGather,
    runDecompReduceComp, runDecompressReduce, runDecompress,
    runReduceScatter, runPack, runUnpack, runSendRecv};

}  // namespace

// Both receive executors call this after validating the wire metadata.
void cocclPipelineApplyReceivedFrame(
    const cocclPipelineStage& stage,
    const cocclCompressorFrameMetadata& metadata,
    cocclPipelineEdge* edge, const cocclPipelineStageOutput& output) {
  edge->ptr = output.ptr;
  edge->compressor = stage.compressor;
  if (cocclCompressorSupports(
          stage.compressor, cocclCompressorCapabilityFramed)) {
    edge->bytes = output.capacityBytes;
    edge->totalElements = output.capacityBytes;
    edge->datatype = ncclInt8;
    edge->frameMetadata = output.frameMetadata;
    edge->frameStrideBytes = output.frameStrideBytes;
  } else {
    edge->bytes = (size_t)metadata.payloadBytes;
    edge->totalElements = edge->bytes;
    edge->datatype = metadata.encoding == cocclCompressorFrameRaw
        ? COCCL_COMPRESSOR_RAW_PASSTHROUGH : ncclInt8;
    edge->frameMetadata = nullptr;
    edge->frameStrideBytes = 0;
  }
}

bool cocclPipelineStageUsesFrameExchange(
    const cocclPipelineStage& stage, const cocclPipelineEdge& edge) {
  return (edge.frameMetadata != nullptr &&
          (stage.kind == cocclPipelineStageAllToAll ||
           stage.kind == cocclPipelineStageAllGather)) ||
      stage.kind == cocclPipelineStageSendRecv;
}

// RCCL implements AllToAll as grouped ncclSend/ncclRecv, so the self pair
// becomes a same-rank p2p with distinct send and recv buffers. NCCL only
// special-cases that pair when the buffers are equal ("sent to self in-place"),
// so exercise it as little as possible: copy our own metadata block device to
// device and put only real peers on the wire.
ncclResult_t exchangeFrameMetadataAllToAll(
    cocclCompressorFrameMetadata* send, cocclCompressorFrameMetadata* recv,
    size_t metadataBytes, ncclComm_t comm, cudaStream_t stream) {
  const int ranks = comm->nRanks;
  // ncclAllToAll's count is the number of bytes exchanged with each peer.
  const size_t perPeer = metadataBytes;
  const int self = comm->rank;
  if (send == nullptr || recv == nullptr || ranks <= 0 || perPeer == 0 ||
      perPeer % sizeof(cocclCompressorFrameMetadata) != 0) {
    return ncclInvalidUsage;
  }
  if (cudaMemcpyAsync(static_cast<char*>(static_cast<void*>(recv)) +
                          (size_t)self * perPeer,
                      static_cast<const char*>(static_cast<const void*>(send)) +
                          (size_t)self * perPeer,
                      perPeer, cudaMemcpyDeviceToDevice, stream) !=
      cudaSuccess) {
    return ncclUnhandledCudaError;
  }
  ncclResult_t ret = ncclGroupStart();
  if (ret != ncclSuccess) return ret;
  for (int peer = 0; peer < ranks && ret == ncclSuccess; ++peer) {
    if (peer == self) continue;
    cocclInfo info;
    info.recvbuff = static_cast<char*>(static_cast<void*>(recv)) +
        (size_t)peer * perPeer;
    info.count = perPeer;
    info.datatype = ncclUint8;
    info.peer = peer;
    info.func = ncclFuncRecv;
    info.operation = cocclOperation::SendRecv;
    info.comm = comm;
    info.stream = stream;
    ret = cocclReplayNativeCall(info);
  }
  for (int peer = 0; peer < ranks && ret == ncclSuccess; ++peer) {
    if (peer == self) continue;
    cocclInfo info;
    info.sendbuff = static_cast<char*>(static_cast<void*>(send)) +
        (size_t)peer * perPeer;
    info.count = perPeer;
    info.datatype = ncclUint8;
    info.peer = peer;
    info.func = ncclFuncSend;
    info.operation = cocclOperation::SendRecv;
    info.comm = comm;
    info.stream = stream;
    ret = cocclReplayNativeCall(info);
  }
  const ncclResult_t endResult = ncclGroupEnd();
  return ret == ncclSuccess ? endResult : ret;
}

ncclResult_t cocclPreparePipelineFrameExchange(
    const cocclPipelineStageContext*,
    const cocclPipelineStage* stage, const cocclPipelineEdge* edge,
    const cocclPipelineStageOutput* output, cudaStream_t stream) {
  if (!(stage->kind == cocclPipelineStageSendRecv &&
        stage->direction == cocclPipelineSend) && buffersOverlap(
          edge->ptr, edge->bytes, output->ptr, output->capacityBytes)) {
    WARN("COCCL frame-exchange overlap (prepare): kind=%d direction=%d "
         "edge=%p edgeBytes=%zu out=%p outCapacity=%zu chunks=%zu",
         (int)stage->kind, (int)stage->direction, edge->ptr, edge->bytes,
         output->ptr, output->capacityBytes, edge->logicalChunks);
    return ncclInvalidUsage;
  }
  if (stage->kind == cocclPipelineStageSendRecv) {
    cocclCompressorFrameMetadata* metadata =
        stage->direction == cocclPipelineSend
        ? edge->frameMetadata : output->frameMetadata;
    const cocclFrameExchange exchange = {
        stage->peer,
        stage->direction == cocclPipelineSend ? metadata : nullptr,
        stage->direction == cocclPipelineRecv ? metadata : nullptr,
        stage->direction == cocclPipelineSend ? sizeof(*metadata) : 0,
        stage->direction == cocclPipelineRecv ? sizeof(*metadata) : 0,
        sizeof(*metadata), stage->comm, stream};
    return cocclCommitFrameExchange(&exchange, 1);
  }
  if (stage->kind == cocclPipelineStageAllToAll) {
    const size_t metadataBytes =
        edge->logicalChunks / (size_t)stage->comm->nRanks *
        sizeof(cocclCompressorFrameMetadata);
    const ncclResult_t metadataResult = exchangeFrameMetadataAllToAll(
        edge->frameMetadata, output->frameMetadata, metadataBytes,
        stage->comm, stream);
    if (metadataResult != ncclSuccess) {
      WARN("COCCL metadata a2a failed: result=%d ranks=%d bytes=%zu "
           "chunks=%zu send=%p recv=%p",
           (int)metadataResult, stage->comm->nRanks, metadataBytes,
           edge->logicalChunks, edge->frameMetadata, output->frameMetadata);
    }
    return metadataResult;
  }
  const size_t metadataBytes =
      edge->logicalChunks * sizeof(cocclCompressorFrameMetadata);
  return cocclBackendAllGather(
      edge->frameMetadata, output->frameMetadata, metadataBytes,
      ncclUint8, stage->comm, stream);
}

ncclResult_t cocclCommitPipelineFrameExchange(
    const cocclPipelineStageContext* context,
    const cocclPipelineStage* stage, cocclPipelineEdge* edge,
    const cocclPipelineStageOutput* output, cudaStream_t stream) {
  size_t outputFrames = edge->logicalChunks;
  if (stage->kind == cocclPipelineStageSendRecv) {
    NCCLCHECK(ensureFrameMetadataCapacity(context->frameResources, 1));
    cocclCompressorFrameMetadata* metadata =
        stage->direction == cocclPipelineSend
        ? context->frameResources->sendMetadata
        : context->frameResources->recvMetadata;
    cocclCompressorFrameMetadata* device =
        stage->direction == cocclPipelineSend
        ? edge->frameMetadata : output->frameMetadata;
    CUDACHECK(cudaMemcpyAsync(
        metadata, device, sizeof(*metadata), cudaMemcpyDeviceToHost,
        stream));
    CUDACHECK(cudaStreamSynchronize(stream));
    const size_t slotBytes = stage->direction == cocclPipelineSend
        ? edge->frameStrideBytes : output->frameStrideBytes;
    if (!cocclFrameMetadataValid(*metadata, slotBytes)) {
      return ncclInvalidUsage;
    }
    const cocclFrameExchange exchange = {
        stage->peer,
        stage->direction == cocclPipelineSend ? edge->ptr : nullptr,
        stage->direction == cocclPipelineRecv ? output->ptr : nullptr,
        stage->direction == cocclPipelineSend
            ? (size_t)metadata->payloadBytes : 0,
        stage->direction == cocclPipelineRecv
            ? (size_t)metadata->payloadBytes : 0,
        slotBytes, stage->comm, stream};
    NCCLCHECK(cocclCommitFrameExchange(&exchange, 1));
    if (stage->direction == cocclPipelineRecv) {
      cocclPipelineApplyReceivedFrame(*stage, *metadata, edge, *output);
    }
    return ncclSuccess;
  }
  if (stage->kind == cocclPipelineStageAllGather) {
    outputFrames *= (size_t)stage->comm->nRanks;
  }
  NCCLCHECK(readFrameMetadata(
      context, edge, output, outputFrames, stream));
  NCCLCHECK(ensureFrameExchangeCapacity(
      context->frameResources, outputFrames));

  size_t exchangeCount = 0;
  if (stage->kind == cocclPipelineStageAllToAll) {
    NCCLCHECK(cocclBuildAllToAllFrameExchanges(
        edge->ptr, output->ptr, edge->logicalChunks,
        edge->frameStrideBytes, stage->comm, stream,
        context->frameResources->sendMetadata,
        context->frameResources->recvMetadata,
        context->frameResources->exchanges,
        context->frameResources->exchangeCapacity, &exchangeCount));
  } else {
    NCCLCHECK(cocclBuildAllGatherFrameExchanges(
        edge->ptr, output->ptr, edge->logicalChunks,
        edge->frameStrideBytes, stage->comm, stream,
        context->frameResources->sendMetadata,
        context->frameResources->recvMetadata,
        context->frameResources->exchanges,
        context->frameResources->exchangeCapacity, &exchangeCount));
  }
  NCCLCHECK(cocclCommitFrameExchange(
      context->frameResources->exchanges, exchangeCount));
  if (stage->kind == cocclPipelineStageAllGather) {
    edge->bytes *= (size_t)stage->comm->nRanks;
    edge->totalElements *= (size_t)stage->comm->nRanks;
    edge->logicalChunks = outputFrames;
  }
  edge->ptr = output->ptr;
  edge->frameMetadata = output->frameMetadata;
  edge->frameStrideBytes = output->frameStrideBytes;
  return ncclSuccess;
}

ncclResult_t cocclExecutePipelineStage(
    const cocclPipelineStageContext* context,
    const cocclPipelineStage* stage, cocclPipelineEdge* edge,
    const cocclPipelineStageOutput* output, cudaStream_t stream) {
  size_t inputSpan = edge->bytes;
  size_t outputSpan = output->capacityBytes;
  if (stage->kind == cocclPipelineStagePack ||
      stage->kind == cocclPipelineStageUnpack) {
    const size_t pitchedSpan =
        (edge->logicalChunks - 1) * context->rawChunkBytes +
        context->rawSliceBytes;
    if (stage->kind == cocclPipelineStagePack) {
      inputSpan = pitchedSpan;
      outputSpan = edge->bytes;
    } else {
      outputSpan = pitchedSpan;
    }
  }
  if (!(stage->kind == cocclPipelineStageSendRecv &&
        stage->direction == cocclPipelineSend) &&
      buffersOverlap(edge->ptr, inputSpan, output->ptr, outputSpan)) {
    WARN("COCCL stage buffer overlap (execute): kind=%d edge=%p inSpan=%zu "
         "out=%p outSpan=%zu chunks=%zu",
         (int)stage->kind, edge->ptr, inputSpan, output->ptr, outputSpan,
         edge->logicalChunks);
    return ncclInvalidUsage;
  }
  const ncclResult_t result =
      handlers[(int)stage->kind](context, stage, edge, output, stream);
  if (result != ncclSuccess) {
    WARN("COCCL pipeline stage %d failed with result %d bytes %zu "
         "elements %zu datatype %d chunks %zu",
         (int)stage->kind, (int)result, edge->bytes,
         edge->totalElements, (int)edge->datatype, edge->logicalChunks);
  }
  return result;
}
