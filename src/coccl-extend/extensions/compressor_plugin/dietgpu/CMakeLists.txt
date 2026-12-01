cmake_minimum_required(VERSION 3.21)
project(coccl_dietgpu LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# ---------------------------------------------------------------------------
# Codec source tree
#
# The DCU line builds the codec from an external HIP-ported, glog-free
# checkout (DIETGPU_SRC_ROOT); the vendor/ copy kept in this directory is the
# upstream CUDA tree and is not compiled here. Point DIETGPU_SRC_ROOT at the
# HIP port, e.g. -DDIETGPU_SRC_ROOT=/opt/dietgpu or the DIETGPU_SRC_ROOT
# environment variable.
# ---------------------------------------------------------------------------
if(DEFINED ENV{DIETGPU_SRC_ROOT} AND NOT "$ENV{DIETGPU_SRC_ROOT}" STREQUAL "")
  set(DIETGPU_SRC_ROOT "$ENV{DIETGPU_SRC_ROOT}" CACHE PATH "dietgpu source tree")
else()
  set(DIETGPU_SRC_ROOT "/root/dietgpu" CACHE PATH
      "dietgpu source tree (set DIETGPU_SRC_ROOT for a portable build)")
endif()
if(NOT EXISTS "${DIETGPU_SRC_ROOT}/dietgpu/ans/GpuANSCodec.h")
  message(FATAL_ERROR
    "DIETGPU_SRC_ROOT (${DIETGPU_SRC_ROOT}) does not look like a dietgpu tree; "
    "set -DDIETGPU_SRC_ROOT=<hip-ported dietgpu checkout>")
endif()

# ---------------------------------------------------------------------------
# HIP toolchain
#
# CMake refuses to drive the hipcc wrapper; it wants the clang that hipcc
# wraps, plus --rocm-path. Derive both from where hipcc lives.
# ---------------------------------------------------------------------------
find_program(HIPCC_EXECUTABLE NAMES hipcc)
if(NOT HIPCC_EXECUTABLE)
  message(FATAL_ERROR "hipcc not found; a ROCm/DTK install is required")
endif()

get_filename_component(_coccl_rocm_root "${HIPCC_EXECUTABLE}" DIRECTORY)
get_filename_component(_coccl_rocm_root "${_coccl_rocm_root}/.." ABSOLUTE)

find_program(COCCL_HIP_CLANG
  NAMES clang++ clang
  PATHS "${_coccl_rocm_root}/llvm/bin"
  NO_DEFAULT_PATH)
if(COCCL_HIP_CLANG)
  set(CMAKE_HIP_COMPILER "${COCCL_HIP_CLANG}" CACHE FILEPATH "")
endif()
if(NOT DEFINED CMAKE_HIP_FLAGS)
  set(CMAKE_HIP_FLAGS "--rocm-path=${_coccl_rocm_root}" CACHE STRING "")
endif()
# This DTK clang emits a spurious "void function is missing a return statement"
# for every __host__ __device__ void function (dietgpu is full of them).
if(NOT CMAKE_HIP_FLAGS MATCHES "Wno-return-type")
  set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} -Wno-return-type"
    CACHE STRING "" FORCE)
endif()
if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
  set(CMAKE_HIP_ARCHITECTURES "gfx936" CACHE STRING "HIP offload arch")
endif()
if(NOT DEFINED CMAKE_HIP_STANDARD)
  set(CMAKE_HIP_STANDARD 17)
  set(CMAKE_HIP_STANDARD_REQUIRED ON)
endif()

enable_language(HIP)
find_package(hip CONFIG REQUIRED)

# ---------------------------------------------------------------------------
# Plugin
# ---------------------------------------------------------------------------
set(DIETGPU_ANS_SOURCES
  ${DIETGPU_SRC_ROOT}/dietgpu/ans/GpuANSDecode.cu
  ${DIETGPU_SRC_ROOT}/dietgpu/ans/GpuANSEncode.cu
  ${DIETGPU_SRC_ROOT}/dietgpu/ans/GpuANSInfo.cu)
# The floating point codec: split each word into one ANS-coded byte plus raw
# mantissa bits. Linked in so the plugin can pick it for f16/bf16/f32 payloads.
set(DIETGPU_FLOAT_SOURCES
  ${DIETGPU_SRC_ROOT}/dietgpu/float/GpuFloatCompress.cu
  ${DIETGPU_SRC_ROOT}/dietgpu/float/GpuFloatDecompress.cu
  ${DIETGPU_SRC_ROOT}/dietgpu/float/GpuFloatInfo.cu)
set_source_files_properties(
  dietgpu_plugin.cu ${DIETGPU_ANS_SOURCES} ${DIETGPU_FLOAT_SOURCES}
  PROPERTIES LANGUAGE HIP)

add_library(dietgpu SHARED
  dietgpu_plugin.cu
  ${DIETGPU_ANS_SOURCES}
  ${DIETGPU_FLOAT_SOURCES}
  ${DIETGPU_SRC_ROOT}/dietgpu/utils/DeviceUtils.cpp
  ${DIETGPU_SRC_ROOT}/dietgpu/utils/StackDeviceMemory.cpp)

target_include_directories(dietgpu PRIVATE
  ${COCCL_INCLUDE_DIR}
  ${COCCL_NCCL_INCLUDE_DIR}
  ${DIETGPU_SRC_ROOT})

# hip headers refuse to be parsed unless exactly one platform is selected.
# hipcc defines this for HIP sources; plain g++ building the .cpp files needs
# it spelled out.
target_compile_definitions(dietgpu PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:__HIP_PLATFORM_AMD__>)

target_link_libraries(dietgpu PRIVATE hip::host)

target_compile_options(dietgpu PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra>)

set_target_properties(dietgpu PROPERTIES
  OUTPUT_NAME dietgpu)
