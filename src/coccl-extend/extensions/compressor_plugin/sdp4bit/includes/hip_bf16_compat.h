// ROCm port shim: the upstream SDP4Bit kernels spell bfloat16 types the CUDA
// way. Pull in HIP's bfloat16 implementation and alias the __nv_* names so the
// device sources stay unchanged.
#pragma once

#if defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_common.h>
#include <hip/amd_detail/amd_hip_bf16.h>

#ifndef COCCL_HIP_BF16_TYPEDEFS
#define COCCL_HIP_BF16_TYPEDEFS
typedef __hip_bfloat162 __nv_bfloat162;
typedef __hip_bfloat16 __nv_bfloat16;
typedef __hip_bfloat162_raw __nv_bfloat162_raw;
typedef __hip_bfloat16_raw __nv_bfloat16_raw;
#endif
#else
#include <cuda_bf16.h>
#endif

#if defined(__HIP_PLATFORM_AMD__)
// HIP's bfloat16 header lacks the integer<->bfloat16 CUDA intrinsics used by
// conversion_utils.h. Provide them in terms of the float conversions.
union nv_bfloat162_union {
  __nv_bfloat162 v;
  __nv_bfloat16 elems[2];
};

__host__ __device__ inline __nv_bfloat16 __int2bfloat16_rn(int x) {
  return __float2bfloat16(static_cast<float>(x));
}
__host__ __device__ inline __nv_bfloat16 __uint2bfloat16_rn(unsigned int x) {
  return __float2bfloat16(static_cast<float>(x));
}
__host__ __device__ inline __nv_bfloat16 __short2bfloat16_rn(short x) {
  return __float2bfloat16(static_cast<float>(x));
}
__host__ __device__ inline __nv_bfloat16 __ll2bfloat16_rn(long long x) {
  return __float2bfloat16(static_cast<float>(x));
}
__host__ __device__ inline __nv_bfloat16 __ull2bfloat16_rn(
    unsigned long long x) {
  return __float2bfloat16(static_cast<float>(x));
}
__host__ __device__ inline __nv_bfloat16 __ushort2bfloat16_rn(
    unsigned short x) {
  return __float2bfloat16(static_cast<float>(x));
}
__host__ __device__ inline __nv_bfloat162 __float2bfloat162_rn(float x) {
  nv_bfloat162_union u;
  u.elems[0] = __float2bfloat16(x);
  u.elems[1] = __float2bfloat16(x);
  return u.v;
}
__host__ __device__ inline long long __bfloat162ll_rn(__nv_bfloat16 val) {
  return static_cast<long long>(__bfloat162float(val));
}
__host__ __device__ inline unsigned long long __bfloat162ull_rn(
    __nv_bfloat16 val) {
  return static_cast<unsigned long long>(__bfloat162float(val));
}
__host__ __device__ inline int __bfloat162int_rn(__nv_bfloat16 val) {
  return static_cast<int>(__bfloat162float(val));
}
__host__ __device__ inline unsigned int __bfloat162uint_rn(
    __nv_bfloat16 val) {
  return static_cast<unsigned int>(__bfloat162float(val));
}
#endif
