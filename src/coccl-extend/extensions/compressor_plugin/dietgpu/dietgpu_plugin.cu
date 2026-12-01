// Must come before the COCCL plugin SDK header: that header spells CUDA
// runtime types (cudaStream_t, cudaError_t) directly and relies on the
// including TU to provide them. CudaCompat.h supplies them on both CUDA and
// HIP, so this translation unit builds unchanged on either.
#include "dietgpu/utils/CudaCompat.h"

#include "compressor_plugin/coccl_compressor_plugin.h"

#include "dietgpu/ans/BatchPrefixSum.cuh"
#include "dietgpu/ans/GpuANSCodec.h"
#include "dietgpu/ans/GpuANSEncode.cuh"
#include "dietgpu/ans/GpuANSUtils.cuh"
#include "dietgpu/float/GpuFloatCodec.h"
#include "dietgpu/utils/StackDeviceMemory.h"

#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <vector>

namespace {

constexpr size_t kScratchAlignment = dietgpu::kSDMAlignment;
constexpr uint32_t kMaxBatchFrames = 65535;

// Which codec the payload is handed to.
//
// kBytes is the original behaviour: the payload is opaque, and every byte is
// an ANS symbol, so an f32 word costs four symbols. kF32/kBF16/kF16 use the
// library's floating point codec, which splits each word into one exponent
// byte (the only ANS-coded symbol) plus raw mantissa bits: one symbol per word
// and a better ratio. kAuto picks the float codec whenever the collective's
// datatype is one of those three and the bytes codec otherwise, so non-float
// payloads keep exactly the old behaviour.
enum class DietGpuDtype {
  kAuto = 0,
  kBytes = 1,
  kF32 = 2,
  kBF16 = 3,
  kF16 = 4,
};

struct DietGpuConfig {
  int probBits = dietgpu::kANSDefaultProbBits;
  DietGpuDtype dtype = DietGpuDtype::kAuto;
};

uint32_t elementBytesFor(DietGpuDtype dtype) {
  switch (dtype) {
    case DietGpuDtype::kF32:
      return sizeof(float);
    case DietGpuDtype::kBF16:
    case DietGpuDtype::kF16:
      return sizeof(uint16_t);
    default:
      return 1;
  }
}

dietgpu::FloatType floatTypeFor(DietGpuDtype dtype) {
  switch (dtype) {
    case DietGpuDtype::kF32:
      return dietgpu::FloatType::kFloat32;
    case DietGpuDtype::kBF16:
      return dietgpu::FloatType::kBFloat16;
    case DietGpuDtype::kF16:
      return dietgpu::FloatType::kFloat16;
    default:
      return dietgpu::FloatType::kUndefined;
  }
}

DietGpuDtype resolveDtype(DietGpuDtype configured, ncclDataType_t type) {
  if (configured != DietGpuDtype::kAuto) return configured;
  switch (type) {
    case ncclFloat32:
      return DietGpuDtype::kF32;
    case ncclBfloat16:
      return DietGpuDtype::kBF16;
    case ncclFloat16:
      return DietGpuDtype::kF16;
    default:
      // Includes COCCL_COMPRESSOR_RAW_PASSTHROUGH and the integer types.
      return DietGpuDtype::kBytes;
  }
}

// The float decoder derives every archive's length from its own header and has
// no per-frame mask, so the decision to use it must depend only on the shape
// the *sender* also saw (frame size and chunk count), never on pointer
// alignment: a frame stored raw by the compressor could not be decoded.
bool floatShapeSupported(size_t frames, size_t frameBytes,
                         uint32_t elementBytes) {
  if (frames == 0 || frames > kMaxBatchFrames || frameBytes == 0 ||
      frameBytes % elementBytes != 0) {
    return false;
  }
  const size_t elements = frameBytes / elementBytes;
  return frameBytes <= (size_t)INT32_MAX / 2 &&
      elements <= (size_t)UINT32_MAX;
}

size_t floatArchiveBound(dietgpu::FloatType floatType, size_t frameBytes,
                         uint32_t elementBytes) {
  const size_t elements = frameBytes / elementBytes;
  const size_t bound =
      dietgpu::getMaxFloatCompressedSize(floatType, (uint32_t)elements);
  return (bound + 15u) & ~(size_t)15u;
}

bool alignedBytes(size_t bytes, size_t* aligned) {
  if (aligned == nullptr) return false;
  bytes = bytes == 0 ? 1 : bytes;
  size_t padded = 0;
  if (!coccl::checkedAdd(bytes, kScratchAlignment - 1, &padded)) {
    return false;
  }
  *aligned = padded / kScratchAlignment * kScratchAlignment;
  return *aligned >= kScratchAlignment;
}

bool alignedProduct(size_t count, size_t elementBytes, size_t* bytes) {
  size_t rawBytes = 0;
  return coccl::checkedMultiply(count, elementBytes, &rawBytes) &&
      alignedBytes(rawBytes, bytes);
}

bool addBytes(size_t bytes, size_t* total) {
  return coccl::checkedAdd(*total, bytes, total);
}

bool encodeStackBytes(uint32_t frames, uint32_t frameBytes,
                      size_t* stackBytes) {
  if (frames == 0 || frameBytes == 0 || stackBytes == nullptr) return false;
  const uint32_t blocks =
      dietgpu::divUp(frameBytes, dietgpu::kDefaultBlockSize);
  const size_t uncoalescedStride =
      dietgpu::getMaxBlockSizeUnCoalesced(dietgpu::kDefaultBlockSize);

  size_t table = 0;
  size_t histogram = 0;
  size_t checksum = 0;
  size_t compressedBlocks = 0;
  size_t compressedWords = 0;
  size_t compressedPrefix = 0;
  if (!alignedProduct((size_t)frames * dietgpu::kNumSymbols,
                      sizeof(uint4), &table) ||
      !alignedProduct((size_t)frames * dietgpu::kNumSymbols,
                      sizeof(uint32_t), &histogram) ||
      !alignedProduct(frames, sizeof(uint32_t), &checksum)) {
    return false;
  }
  size_t frameBlocks = 0;
  if (!coccl::checkedMultiply((size_t)frames, (size_t)blocks,
                              &frameBlocks) ||
      !alignedProduct(frameBlocks, uncoalescedStride, &compressedBlocks) ||
      !alignedProduct(frameBlocks, sizeof(uint32_t), &compressedWords) ||
      !alignedProduct(frameBlocks, sizeof(uint32_t), &compressedPrefix)) {
    return false;
  }

  size_t histogramPhase = 0;
  if (!coccl::checkedAdd(table, histogram, &histogramPhase)) return false;
  size_t encodePhase = table;
  if (!addBytes(checksum, &encodePhase) ||
      !addBytes(compressedBlocks, &encodePhase) ||
      !addBytes(compressedWords, &encodePhase) ||
      !addBytes(compressedPrefix, &encodePhase)) {
    return false;
  }
  const size_t prefixTemp =
      dietgpu::getBatchExclusivePrefixSumTempSize(frames, blocks);
  if (prefixTemp != 0) {
    size_t alignedPrefixTemp = 0;
    if (!alignedBytes(prefixTemp, &alignedPrefixTemp) ||
        !addBytes(alignedPrefixTemp, &encodePhase)) {
      return false;
    }
  }
  *stackBytes = histogramPhase > encodePhase
      ? histogramPhase : encodePhase;
  return *stackBytes >= kScratchAlignment;
}

bool decodeStackBytes(uint32_t frames, int probBits, size_t* stackBytes) {
  if (frames == 0 || probBits < 9 || probBits > 11 ||
      stackBytes == nullptr) {
    return false;
  }
  return alignedProduct(
      (size_t)frames * ((size_t)1 << probBits), sizeof(uint32_t),
      stackBytes);
}

// Temporary memory the floating point compressor allocates from the stack:
// the per-frame compressible-symbol scratch (one byte per element, rounded to
// 16), the per-frame histogram, the per-chunk split sizes/prefixes and the
// ANS encode scratch for `elements` symbols per frame. A 1 MiB slack absorbs
// the small bookkeeping allocations; the codec aborts (CHECK) rather than
// spilling to cudaMalloc if this is short.
bool floatEncodeStackBytes(size_t frames, size_t elements,
                           size_t* stackBytes) {
  if (frames == 0 || stackBytes == nullptr) return false;
  size_t compRow = 0;
  size_t frameComp = 0;
  size_t symbols = 0;
  size_t comp = 0;
  size_t histogram = 0;
  size_t sizes = 0;
  size_t ans = 0;
  size_t total = 0;
  if (!coccl::checkedAdd(elements, (size_t)15, &compRow)) return false;
  compRow = compRow / 16 * 16;
  if (!coccl::checkedMultiply(frames, compRow, &frameComp) ||
      !alignedProduct(frameComp, sizeof(uint8_t), &comp) ||
      !coccl::checkedMultiply(frames, (size_t)dietgpu::kNumSymbols,
                              &symbols) ||
      !alignedProduct(symbols, sizeof(uint32_t), &histogram) ||
      !alignedProduct(frames * 2, sizeof(uint32_t), &sizes) ||
      !encodeStackBytes((uint32_t)frames, (uint32_t)elements, &ans) ||
      !coccl::checkedAdd(comp, histogram, &total) ||
      !addBytes(sizes, &total) ||
      !addBytes(ans, &total) ||
      !addBytes((size_t)1 << 20, &total)) {
    return false;
  }
  *stackBytes = total;
  return true;
}

bool floatDecodeStackBytes(size_t frames, int probBits, size_t* stackBytes) {
  size_t tables = 0;
  size_t sizes = 0;
  size_t pointers = 0;
  size_t total = 0;
  return decodeStackBytes((uint32_t)frames, probBits, &tables) &&
      alignedProduct(frames * 2, sizeof(uint32_t), &sizes) &&
      alignedProduct(frames, sizeof(void*), &pointers) &&
      coccl::checkedAdd(tables, sizes, &total) &&
      addBytes(pointers, &total) &&
      addBytes((size_t)1 << 20, &total) &&
      (*stackBytes = total, true);
}

bool ansBatchShapeSupported(size_t frames, size_t frameBytes) {
  return frames <= kMaxBatchFrames && frameBytes != 0 &&
      frameBytes <= (size_t)INT32_MAX / 2 &&
      frameBytes % dietgpu::kANSRequiredAlignment == 0;
}

bool ansShapeSupported(const coccl::Input& input, size_t frameBytes) {
  return ansBatchShapeSupported(input.chunks(), frameBytes) &&
      ((uintptr_t)input.data() % dietgpu::kANSRequiredAlignment) == 0;
}

bool encodedFramesAligned(const coccl::Output& output) {
  constexpr size_t alignment = alignof(dietgpu::ANSCoalescedHeader);
  return (uintptr_t)output.data() % alignment == 0 &&
      output.frameStrideBytes() % alignment == 0;
}

// The frame copies below are pure data movement. They are split into fixed
// slices so a 1 MiB frame is not served by a single block, and each lane moves
// 16 bytes per access instead of one.
//
// Slice size and block size for the compress-side frame copy. 4 KiB per slice
// is one uint4 per lane; sweeping 1-64 KiB on this device put the optimum
// there (96.4 GB/s end-to-end vs 91.2 at 32 KiB and 80.0 at 1 KiB). Overridable
// at build time so the geometry can be re-swept without touching the kernel.
#ifndef DIETGPU_FRAME_COPY_SLICE
#define DIETGPU_FRAME_COPY_SLICE 4096u
#endif
#ifndef DIETGPU_FRAME_COPY_THREADS
#define DIETGPU_FRAME_COPY_THREADS 256
#endif
constexpr size_t kFrameCopySliceBytes = DIETGPU_FRAME_COPY_SLICE;
constexpr int kFrameCopyThreads = DIETGPU_FRAME_COPY_THREADS;

unsigned int frameCopyParts(size_t frameBytes) {
  const size_t parts = (frameBytes + kFrameCopySliceBytes - 1) /
      kFrameCopySliceBytes;
  return (unsigned int)(parts < 1 ? 1
      : (parts > (size_t)kMaxBatchFrames ? (size_t)kMaxBatchFrames : parts));
}

unsigned int frameCopyGrid(size_t frames, unsigned int parts) {
  const size_t total = frames * (size_t)parts;
  return (unsigned int)(total < (size_t)kMaxBatchFrames
      ? total : (size_t)kMaxBatchFrames);
}

// Copies [0, copyBytes) of one frame. `part` selects this block's slice of
// `parts` slices; slice 0 also drains the sub-16-byte tail. 16-byte accesses
// need both bases aligned, which the shapes admitted by the plugin guarantee;
// the byte path keeps the kernel correct if one ever is not.
__device__ __forceinline__ void copyFrameRange(
    uint8_t* destination, const uint8_t* source, size_t copyBytes,
    unsigned int part, unsigned int parts) {
  const size_t first = (size_t)part * blockDim.x + threadIdx.x;
  const size_t step = (size_t)parts * blockDim.x;
  if ((((uintptr_t)source | (uintptr_t)destination) & 15u) != 0) {
    for (size_t offset = first; offset < copyBytes; offset += step) {
      destination[offset] = source[offset];
    }
    return;
  }
  const size_t vectorBytes = copyBytes & ~(size_t)15u;
  const uint4* sourceVectors = reinterpret_cast<const uint4*>(source);
  uint4* destinationVectors = reinterpret_cast<uint4*>(destination);
  const size_t vectors = vectorBytes >> 4;
  for (size_t index = first; index < vectors; index += step) {
    destinationVectors[index] = sourceVectors[index];
  }
  if (part == 0) {
    for (size_t offset = vectorBytes + threadIdx.x; offset < copyBytes;
         offset += blockDim.x) {
      destination[offset] = source[offset];
    }
  }
}

__global__ void markRawFrames(
    cocclCompressorFrameMetadata* metadata, size_t frameBytes,
    size_t frames) {
  for (size_t frame = blockIdx.x * blockDim.x + threadIdx.x;
       frame < frames; frame += (size_t)blockDim.x * gridDim.x) {
    metadata[frame] = {
        frameBytes, cocclCompressorFrameRaw, 0};
  }
}

// The float codec produces an archive for every frame: unlike the byte path it
// has no raw fallback, so the metadata is a pure function of the per-frame
// archive sizes the codec just wrote.
__global__ void markEncodedFrames(
    cocclCompressorFrameMetadata* metadata, const uint32_t* archiveBytes,
    size_t frames) {
  for (size_t frame = blockIdx.x * blockDim.x + threadIdx.x;
       frame < frames; frame += (size_t)blockDim.x * gridDim.x) {
    metadata[frame] = {
        archiveBytes[frame], cocclCompressorFrameEncoded, 0};
  }
}

__global__ void finalizeFrames(
    const uint8_t* input, size_t inputStride,
    const uint8_t* candidate, size_t candidateStride,
    const uint32_t* candidateBytes, uint8_t* output, size_t outputStride,
    cocclCompressorFrameMetadata* metadata, size_t frameBytes,
    size_t frames, bool useCandidate, unsigned int parts) {
  const size_t total = frames * (size_t)parts;
  for (size_t index = blockIdx.x; index < total; index += gridDim.x) {
    const size_t frame = index / parts;
    const unsigned int part = (unsigned int)(index % parts);
    const uint32_t encodedBytes =
        useCandidate ? candidateBytes[frame] : UINT32_MAX;
    const bool encoded = encodedBytes > 0 && encodedBytes < frameBytes;
    const size_t copyBytes = encoded ? (size_t)encodedBytes : frameBytes;
    const uint8_t* source = encoded
        ? candidate + frame * candidateStride
        : input + frame * inputStride;
    uint8_t* destination = output + frame * outputStride;
    if (part == 0 && threadIdx.x == 0) {
      metadata[frame] = {
          copyBytes,
          encoded ? cocclCompressorFrameEncoded : cocclCompressorFrameRaw,
          0};
    }
    copyFrameRange(destination, source, copyBytes, part, parts);
  }
}

__global__ void prepareDecodeFrames(
    const uint8_t* input, size_t inputStride,
    const cocclCompressorFrameMetadata* metadata, uint8_t* output,
    size_t outputStride, size_t frameBytes, size_t frames,
    uint8_t* active, bool forceRaw, unsigned int parts) {
  const size_t total = frames * (size_t)parts;
  for (size_t index = blockIdx.x; index < total; index += gridDim.x) {
    const size_t frame = index / parts;
    const unsigned int part = (unsigned int)(index % parts);
    const cocclCompressorFrameMetadata frameMetadata = metadata[frame];
    const bool encoded = !forceRaw &&
        frameMetadata.encoding == cocclCompressorFrameEncoded;
    if (part == 0 && threadIdx.x == 0 && active != nullptr) {
      active[frame] = encoded ? 1 : 0;
    }
    if (!encoded) {
      copyFrameRange(output + frame * outputStride,
                     input + frame * inputStride, frameBytes, part, parts);
    }
  }
}

struct DietGpuCompressor {
  using Config = DietGpuConfig;
  static constexpr bool kFramed = true;
  static constexpr bool kBytewiseLossless = true;

  static coccl::Status configure(coccl::ConfigReader& reader,
                                 Config& config,
                                 const coccl::ConfigContext&) {
    // "dtype=bytes" keeps the original opaque-byte codec; it is the escape
    // hatch for payloads that are not floating point. The default follows the
    // collective's datatype (see resolveDtype).
    reader.get("probBits", config.probBits, 9, 11)
        .getEnum("dtype", config.dtype,
                 {{"auto", DietGpuDtype::kAuto},
                  {"bytes", DietGpuDtype::kBytes},
                  {"f32", DietGpuDtype::kF32},
                  {"fp32", DietGpuDtype::kF32},
                  {"bf16", DietGpuDtype::kBF16},
                  {"bfloat16", DietGpuDtype::kBF16},
                  {"f16", DietGpuDtype::kF16},
                  {"fp16", DietGpuDtype::kF16}});
    const coccl::Status result = reader.finish();
    if (result != ncclSuccess) return result;
    return config.probBits == 9 || config.probBits == 10 ||
            config.probBits == 11
        ? ncclSuccess : ncclInvalidArgument;
  }

  static coccl::Status encodedSizeBound(
      const coccl::Shape& input, size_t* encodedBytes,
      const coccl::SizeContext& context) {
    if (encodedBytes == nullptr ||
        context.operation() != cocclCompressorOperationCompress ||
        input.bytes() == 0 || input.chunks() == 0) {
      return ncclInvalidUsage;
    }
    constexpr size_t alignment = alignof(dietgpu::ANSCoalescedHeader);
    const size_t frameBytes = input.bytes() / input.chunks();
    size_t paddedFrameBytes = 0;
    if (!coccl::checkedAdd(frameBytes, alignment - 1, &paddedFrameBytes)) {
      return ncclInvalidUsage;
    }
    size_t frameStride = paddedFrameBytes / alignment * alignment;

    // The float codec writes each archive straight into its framed slot, so
    // the slot has to cover the codec's worst case, which is a little larger
    // than the raw frame (header + 3/4 of the frame raw + ANS overhead). The
    // wire only carries the archive length recorded in the frame metadata, so
    // the wider local stride does not cost bandwidth.
    const DietGpuConfig& config = context.config<DietGpuConfig>();
    const DietGpuDtype dtype = resolveDtype(config.dtype, input.datatype());
    const uint32_t elementBytes = elementBytesFor(dtype);
    if (dtype != DietGpuDtype::kBytes &&
        floatShapeSupported(input.chunks(), frameBytes, elementBytes)) {
      const size_t bound =
          floatArchiveBound(floatTypeFor(dtype), frameBytes, elementBytes);
      if (bound > frameStride) frameStride = bound;
    }
    return coccl::checkedMultiply(frameStride, input.chunks(), encodedBytes)
        ? ncclSuccess : ncclInvalidUsage;
  }

  // Floating point path. The codec writes each archive straight into its
  // framed slot (floatCompressSplitSize takes the strided output base), so the
  // frame copy that dominates the byte path does not exist here. In exchange
  // the slot must be at least floatArchiveBound() -- guaranteed by
  // encodedSizeBound() -- and the buffers must have the alignment the
  // framework gives us; anything else is reported instead of silently coding
  // some frames another way, because the float decoder has no per-frame mask.
  static coccl::Status compressFloat(
      const coccl::Input& input, coccl::Output& output,
      coccl::Context& context, const DietGpuConfig& config,
      DietGpuDtype dtype, size_t frameBytes) {
    const uint32_t frames = (uint32_t)input.chunks();
    const uint32_t elementBytes = elementBytesFor(dtype);
    const dietgpu::FloatType floatType = floatTypeFor(dtype);
    const uint32_t elements = (uint32_t)(frameBytes / elementBytes);
    const size_t stride = output.frameStrideBytes();
    if (stride > (size_t)UINT32_MAX ||
        stride < floatArchiveBound(floatType, frameBytes, elementBytes) ||
        (uintptr_t)input.data() % elementBytes != 0 ||
        (uintptr_t)output.data() % 16u != 0 || stride % 16u != 0) {
      return ncclInvalidUsage;
    }

    size_t sizeRegion = 0;
    size_t stackBytes = 0;
    size_t scratchBytes = 0;
    if (!alignedProduct(frames, sizeof(uint32_t), &sizeRegion) ||
        !floatEncodeStackBytes(frames, elements, &stackBytes) ||
        !coccl::checkedAdd(sizeRegion, stackBytes, &scratchBytes)) {
      return ncclInvalidArgument;
    }
    coccl::Buffer scratch;
    const coccl::Status result = context.scratch(scratchBytes, &scratch);
    if (result != ncclSuccess) return result;
    uint32_t* archiveBytes = static_cast<uint32_t*>(scratch.data());
    void* stackBase = static_cast<char*>(scratch.data()) + sizeRegion;
    dietgpu::StackDeviceMemory stack(
        context.cudaDevice(), stackBase, stackBytes);

    // The codec's 16-byte fast path is only valid when every chunk start is
    // 16-byte aligned; it handles the general case itself.
    const bool aligned16 =
        (uintptr_t)input.data() % 16u == 0 && frameBytes % 16u == 0;
    const dietgpu::FloatCompressConfig codecConfig(
        floatType, dietgpu::ANSCodecConfig(config.probBits, false), aligned16,
        false);
    const std::vector<uint32_t> splitSizes(frames, elements);
    dietgpu::floatCompressSplitSize(
        stack, codecConfig, frames, input.data(), splitSizes.data(),
        output.data(), (uint32_t)stride, archiveBytes, context.stream());
    constexpr int kThreads = 256;
    const unsigned int blocks =
        (unsigned int)((frames + kThreads - 1) / kThreads);
    markEncodedFrames<<<blocks, kThreads, 0, context.stream()>>>(
        output.frameMetadata(), archiveBytes, frames);
    if (cudaGetLastError() != cudaSuccess) return ncclUnhandledCudaError;
    return output.commitFrames();
  }

  static coccl::Status decompressFloat(
      const coccl::Input& input, coccl::Output& output,
      coccl::Context& context, const DietGpuConfig& config,
      DietGpuDtype dtype, size_t frameBytes) {
    const uint32_t frames = (uint32_t)input.chunks();
    const uint32_t elementBytes = elementBytesFor(dtype);
    const uint32_t elements = (uint32_t)(frameBytes / elementBytes);
    const size_t stride = input.frameStrideBytes();
    if ((uintptr_t)input.data() % 16u != 0 || stride % 16u != 0 ||
        (uintptr_t)output.data() % elementBytes != 0) {
      return ncclInvalidUsage;
    }
    size_t stackBytes = 0;
    if (!floatDecodeStackBytes(frames, config.probBits, &stackBytes)) {
      return ncclInvalidArgument;
    }
    coccl::Buffer scratch;
    const coccl::Status result = context.scratch(stackBytes, &scratch);
    if (result != ncclSuccess) return result;
    dietgpu::StackDeviceMemory stack(
        context.cudaDevice(), scratch.data(), stackBytes);

    // Row i starts at its slot; the decoder reads each archive's length from
    // that row's header, so the padding after it is never touched.
    const uint8_t* base = static_cast<const uint8_t*>(input.data());
    std::vector<const void*> rows(frames);
    for (uint32_t i = 0; i < frames; ++i) {
      rows[i] = base + (size_t)i * stride;
    }
    const std::vector<uint32_t> splitSizes(frames, elements);
    const dietgpu::FloatDecompressConfig codecConfig(
        floatTypeFor(dtype), dietgpu::ANSCodecConfig(config.probBits, false),
        false, false);
    const dietgpu::FloatDecompressStatus status =
        dietgpu::floatDecompressSplitSize(
            stack, codecConfig, frames, rows.data(), output.data(),
            splitSizes.data(), nullptr, nullptr, context.stream());
    if (status.error != dietgpu::FloatDecompressError::None ||
        cudaGetLastError() != cudaSuccess) {
      return ncclUnhandledCudaError;
    }
    return output.commitPlanned();
  }

  static coccl::Status compress(const coccl::Input& input,
                                coccl::Output& output,
                                coccl::Context& context) {
    if (!output.framed() || input.framed() || input.chunks() == 0 ||
        input.bytes() % input.chunks() != 0 ||
        output.chunks() != input.chunks()) {
      return ncclInvalidArgument;
    }
    const size_t frameBytes = input.bytes() / input.chunks();
    size_t outputBytes = 0;
    if (output.frameStrideBytes() < frameBytes ||
        !coccl::checkedMultiply(output.frameStrideBytes(), input.chunks(),
                                &outputBytes) ||
        outputBytes > output.capacityBytes()) {
      return ncclInvalidArgument;
    }
    constexpr int kThreads = 256;
    const DietGpuConfig& config = context.config<DietGpuConfig>();
    const DietGpuDtype dtype = resolveDtype(config.dtype, input.datatype());
    if (dtype != DietGpuDtype::kBytes &&
        floatShapeSupported(input.chunks(), frameBytes,
                            elementBytesFor(dtype))) {
      return compressFloat(input, output, context, config, dtype, frameBytes);
    }
    if (!ansShapeSupported(input, frameBytes) ||
        !encodedFramesAligned(output)) {
      if (cudaMemcpy2DAsync(
              output.data(), output.frameStrideBytes(), input.data(),
              frameBytes, frameBytes, input.chunks(),
              cudaMemcpyDeviceToDevice, context.stream()) != cudaSuccess) {
        return ncclUnhandledCudaError;
      }
      const unsigned int metadataBlocks = (unsigned int)(
          (input.chunks() + kThreads - 1) / kThreads);
      markRawFrames<<<metadataBlocks, kThreads, 0, context.stream()>>>(
          output.frameMetadata(), frameBytes, input.chunks());
      if (cudaGetLastError() != cudaSuccess) return ncclUnhandledCudaError;
      return output.commitFrames();
    }

    const uint32_t frames = (uint32_t)input.chunks();
    const uint32_t rawFrameBytes = (uint32_t)frameBytes;
    const uint32_t candidateStride =
        dietgpu::getMaxCompressedSize(rawFrameBytes);
    size_t candidateBytes = 0;
    size_t candidateRegion = 0;
    size_t sizeRegion = 0;
    size_t stackBytes = 0;
    size_t scratchBytes = 0;
    if (!coccl::checkedMultiply(
            (size_t)candidateStride, (size_t)frames, &candidateBytes) ||
        !alignedBytes(candidateBytes, &candidateRegion) ||
        !alignedProduct(frames, sizeof(uint32_t), &sizeRegion) ||
        !encodeStackBytes(frames, rawFrameBytes, &stackBytes) ||
        !coccl::checkedAdd(candidateRegion, sizeRegion, &scratchBytes) ||
        !coccl::checkedAdd(scratchBytes, stackBytes, &scratchBytes)) {
      return ncclInvalidArgument;
    }

    coccl::Buffer scratch;
    coccl::Status result = context.scratch(scratchBytes, &scratch);
    if (result != ncclSuccess) return result;
    char* scratchBase = static_cast<char*>(scratch.data());
    void* candidate = scratchBase;
    uint32_t* sizes = reinterpret_cast<uint32_t*>(
        scratchBase + candidateRegion);
    void* stackBase = scratchBase + candidateRegion + sizeRegion;
    dietgpu::StackDeviceMemory stack(
        context.cudaDevice(), stackBase, stackBytes);
    dietgpu::ansEncodeBatchStride(
        stack, dietgpu::ANSCodecConfig(config.probBits, false), frames,
        input.data(), rawFrameBytes, rawFrameBytes, nullptr, candidate,
        candidateStride, sizes, context.stream());
    const unsigned int copyParts = frameCopyParts(frameBytes);
    finalizeFrames<<<frameCopyGrid(input.chunks(), copyParts), kFrameCopyThreads, 0,
                     context.stream()>>>(
        static_cast<const uint8_t*>(input.data()), frameBytes,
        static_cast<const uint8_t*>(candidate), candidateStride, sizes,
        static_cast<uint8_t*>(output.data()), output.frameStrideBytes(),
        output.frameMetadata(), frameBytes, input.chunks(), true,
        copyParts);
    if (cudaGetLastError() != cudaSuccess) return ncclUnhandledCudaError;
    return output.commitFrames();
  }

  static coccl::Status decompress(const coccl::Input& input,
                                  coccl::Output& output,
                                  coccl::Context& context) {
    if (!input.framed() || output.framed() || input.chunks() == 0 ||
        input.bytes() % input.chunks() != 0 ||
        output.chunks() != input.chunks()) {
      return ncclInvalidArgument;
    }
    const size_t frameStrideBytes = input.frameStrideBytes();
    size_t outputBytes = 0;
    size_t inputBytes = 0;
    if (!coccl::checkedMultiply(
            output.elements(), coccl::dataTypeSize(output.datatype()),
            &outputBytes) ||
        !coccl::checkedMultiply(
            frameStrideBytes, input.chunks(), &inputBytes) ||
        inputBytes != input.bytes() || outputBytes > output.capacityBytes() ||
        outputBytes % output.chunks() != 0) {
      return ncclInvalidArgument;
    }
    const size_t frameBytes = outputBytes / output.chunks();
    if (frameBytes == 0 || frameBytes > frameStrideBytes) {
      return ncclInvalidArgument;
    }
    constexpr int kThreads = 256;
    const DietGpuConfig& config = context.config<DietGpuConfig>();
    const DietGpuDtype dtype = resolveDtype(config.dtype, output.datatype());
    if (dtype != DietGpuDtype::kBytes &&
        floatShapeSupported(input.chunks(), frameBytes,
                            elementBytesFor(dtype))) {
      return decompressFloat(input, output, context, config, dtype,
                             frameBytes);
    }
    if (!ansBatchShapeSupported(input.chunks(), frameBytes)) {
      if (cudaMemcpy2DAsync(
              output.data(), frameBytes, input.data(), frameStrideBytes,
              frameBytes, input.chunks(), cudaMemcpyDeviceToDevice,
              context.stream()) != cudaSuccess) {
        return ncclUnhandledCudaError;
      }
      return output.commitPlanned();
    }
    const uint32_t frames = (uint32_t)input.chunks();
    size_t activeRegion = 0;
    size_t stackBytes = 0;
    size_t scratchBytes = 0;
    if (!alignedProduct(frames, sizeof(uint8_t), &activeRegion) ||
        !decodeStackBytes(frames, config.probBits, &stackBytes) ||
        !coccl::checkedAdd(activeRegion, stackBytes, &scratchBytes)) {
      return ncclInvalidArgument;
    }
    coccl::Buffer scratch;
    coccl::Status result = context.scratch(scratchBytes, &scratch);
    if (result != ncclSuccess) return result;
    uint8_t* active = static_cast<uint8_t*>(scratch.data());
    void* stackBase = active + activeRegion;
    dietgpu::StackDeviceMemory stack(
        context.cudaDevice(), stackBase, stackBytes);

    // Decode-side copies only run for frames the encoder stored raw, which is
    // the exception. Splitting them across many blocks costs more in scheduling
    // than it saves, so keep one block per frame; the copy is still vectorized.
    constexpr unsigned int copyParts = 1;
    prepareDecodeFrames<<<frameCopyGrid(frames, copyParts), kThreads, 0,
                          context.stream()>>>(
        static_cast<const uint8_t*>(input.data()), frameStrideBytes,
        input.frameMetadata(), static_cast<uint8_t*>(output.data()),
        frameBytes, frameBytes, input.chunks(), active, false, copyParts);
    if (cudaGetLastError() != cudaSuccess) return ncclUnhandledCudaError;
    const dietgpu::ANSDecodeStatus decodeStatus =
        dietgpu::ansDecodeBatchStrideMasked(
            stack, dietgpu::ANSCodecConfig(config.probBits, false), frames,
            input.data(), (uint32_t)frameStrideBytes, active, output.data(),
            (uint32_t)frameBytes, (uint32_t)frameBytes, nullptr, nullptr,
            context.stream());
    if (decodeStatus.error != dietgpu::ANSDecodeError::None ||
        cudaGetLastError() != cudaSuccess) {
      return ncclUnhandledCudaError;
    }
    return output.commitPlanned();
  }
};

}  // namespace

COCCL_REGISTER_COMPRESSOR("dietgpu", DietGpuCompressor)
