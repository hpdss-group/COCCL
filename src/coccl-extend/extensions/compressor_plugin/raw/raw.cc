// Raw pass-through compressor (COCCL compressor ABI v8).
//
// This plugin performs no compression: every encode commits the input as a raw
// passthrough frame, and COCCL's core decompress path copies it back. It exists
// as the first porting milestone so the full COCCL scheduling pipeline (buffers,
// slicing, pack/unpack, pipeline stages, group handling) can be validated for
// bit-exact correctness before any quantisation kernel is ported.

#include "compressor_plugin/coccl_compressor_plugin.h"

namespace {

struct RawCompressor {
  static coccl::Status encodedSizeBound(
      const coccl::Shape& shape, size_t* bytes,
      const coccl::SizeContext& context) {
    if (context.operation() != cocclCompressorOperationCompress) {
      return ncclInvalidUsage;
    }
    *bytes = shape.bytes();
    return *bytes == 0 ? ncclInvalidArgument : ncclSuccess;
  }

  static coccl::Status compress(const coccl::Input& input,
                                coccl::Output& output,
                                coccl::Context& context) {
    return output.passthrough(input, context.stream());
  }

  static coccl::Status decompress(const coccl::Input& input,
                                  coccl::Output& output,
                                  coccl::Context& context) {
    if (input.bytes() > output.capacityBytes()) return ncclInvalidUsage;
    const coccl::Status copy = coccl::copyDeviceToDevice(
        output.data(), input.data(), input.bytes(), context.stream());
    if (copy != ncclSuccess) return copy;
    return output.commitBytes(input.bytes(), input.chunks());
  }
};

}  // namespace

COCCL_REGISTER_COMPRESSOR("raw", RawCompressor)
