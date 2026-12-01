// p2p pass-through compressor (COCCL compressor ABI v8).
//
// This plugin is the control for the framed transport: the payload is copied
// byte-for-byte like the `raw` compressor, but the plugin advertises the
// Framed capability. COCCL's pipeline then replaces the unframed
// ncclAllGather/ncclAllToAll stage with the per-peer frame exchange
// (metadata all-gather followed by grouped ncclSend/ncclRecv), which on a
// 4-DCU HSL mesh uses all three peer links instead of one ring successor.
//
// The payload layout is identical to the input: every frame is exactly
// frameStrideBytes long and is announced with payloadBytes == frameStrideBytes
// and encoding == Raw. There is therefore no decompression work beyond the
// copy, and the wire carries no extra bytes apart from the 16-byte per-frame
// metadata that the framework already exchanges separately.

#include "compressor_plugin/coccl_compressor_plugin.h"

namespace {

constexpr size_t kMetadataThreads = 256;

__global__ void writeRawFrameMetadataKernel(
    cocclCompressorFrameMetadata* metadata, size_t frames,
    unsigned long long payloadBytes) {
  const size_t index =
      (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
  if (index < frames) {
    metadata[index].payloadBytes = payloadBytes;
    metadata[index].encoding = cocclCompressorFrameRaw;
    metadata[index].reserved = 0;
  }
}

coccl::Status copyFrames(void* dst, size_t dstStride, const void* src,
                         size_t srcStride, size_t frameBytes, size_t frames,
                         cudaStream_t stream) {
  if (dst == nullptr || src == nullptr || frameBytes == 0 || frames == 0) {
    return ncclInvalidArgument;
  }
  if (dst == src) return ncclSuccess;
  if (dstStride == frameBytes && srcStride == frameBytes) {
    size_t bytes = 0;
    if (!coccl::checkedMultiply(frameBytes, frames, &bytes)) {
      return ncclInvalidArgument;
    }
    return coccl::copyDeviceToDevice(dst, src, bytes, stream);
  }
#if defined(__HIP_PLATFORM_AMD__) || defined(USE_HIP)
  return coccl::fromCuda(
      hipMemcpy2DAsync(dst, dstStride, src, srcStride, frameBytes, frames,
                       hipMemcpyDeviceToDevice, stream));
#else
  return coccl::fromCuda(
      cudaMemcpy2DAsync(dst, dstStride, src, srcStride, frameBytes, frames,
                        cudaMemcpyDeviceToDevice, stream));
#endif
}

struct P2PCompressor {
  // The whole point of this plugin: tell the pipeline to use the framed
  // per-peer exchange. No bytes are actually saved.
  static constexpr bool kFramed = true;

  static coccl::Status encodedSizeBound(const coccl::Shape& shape,
                                        size_t* bytes,
                                        const coccl::SizeContext& context) {
    if (bytes == nullptr ||
        context.operation() != cocclCompressorOperationCompress ||
        shape.bytes() == 0 || shape.chunks() == 0 ||
        shape.bytes() % shape.chunks() != 0) {
      return ncclInvalidUsage;
    }
    *bytes = shape.bytes();
    return ncclSuccess;
  }

  static coccl::Status compress(const coccl::Input& input,
                                coccl::Output& output,
                                coccl::Context& context) {
    const size_t frames = input.chunks();
    if (!output.framed() || frames == 0 ||
        output.chunks() != frames ||
        input.bytes() % frames != 0) {
      return ncclInvalidArgument;
    }
    const size_t frameBytes = input.bytes() / frames;
    const size_t stride = output.frameStrideBytes();
    size_t payloadBytes = 0;
    if (frameBytes == 0 || frameBytes > stride ||
        !coccl::checkedMultiply(stride, frames, &payloadBytes) ||
        payloadBytes > output.capacityBytes() ||
        output.frameMetadata() == nullptr) {
      return ncclInvalidArgument;
    }
    coccl::Status result = copyFrames(
        output.data(), stride, input.data(), frameBytes, frameBytes, frames,
        context.stream());
    if (result != ncclSuccess) return result;
    const unsigned int blocks =
        (unsigned int)((frames + kMetadataThreads - 1) / kMetadataThreads);
    writeRawFrameMetadataKernel<<<blocks, kMetadataThreads, 0,
                                  context.stream()>>>(
        output.frameMetadata(), frames,
        (unsigned long long)frameBytes);
#if defined(__HIP_PLATFORM_AMD__) || defined(USE_HIP)
    result = coccl::fromCuda(hipGetLastError());
#else
    result = coccl::fromCuda(cudaGetLastError());
#endif
    if (result != ncclSuccess) return result;
    return output.commitFrames();
  }

  static coccl::Status decompress(const coccl::Input& input,
                                  coccl::Output& output,
                                  coccl::Context& context) {
    const size_t frames = input.chunks();
    if (!input.framed() || output.framed() || frames == 0 ||
        output.chunks() != frames) {
      return ncclInvalidArgument;
    }
    const size_t stride = input.frameStrideBytes();
    size_t inputBytes = 0;
    if (stride == 0 ||
        !coccl::checkedMultiply(stride, frames, &inputBytes) ||
        inputBytes != input.bytes()) {
      return ncclInvalidArgument;
    }
    const size_t elementBytes = coccl::dataTypeSize(output.datatype());
    size_t outputBytes = 0;
    if (elementBytes == 0 ||
        !coccl::checkedMultiply(output.elements(), elementBytes,
                                &outputBytes) ||
        outputBytes == 0 || outputBytes > output.capacityBytes() ||
        outputBytes % frames != 0) {
      return ncclInvalidArgument;
    }
    const size_t frameBytes = outputBytes / frames;
    // Every frame was encoded full-width with encoding == Raw, so the
    // per-frame metadata cannot shrink the copy; this is the same invariant
    // the encoder above establishes.
    if (frameBytes == 0 || frameBytes > stride) return ncclInvalidArgument;
    const coccl::Status result = copyFrames(
        output.data(), frameBytes, input.data(), stride, frameBytes, frames,
        context.stream());
    if (result != ncclSuccess) return result;
    return output.commitPlanned();
  }
};

}  // namespace

COCCL_REGISTER_COMPRESSOR("p2p", P2PCompressor)
