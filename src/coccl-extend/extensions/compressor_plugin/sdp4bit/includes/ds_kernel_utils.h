// Copyright (c) Microsoft Corporation.
// SPDX-License-Identifier: Apache-2.0

// DeepSpeed Team

/*
Centralized header file for preprocessor macros and constants
used throughout the codebase.
*/

#pragma once

#ifdef __HIP_PLATFORM_AMD__
// ROCm port: the upstream kernel set is written against the CUDA spellings of
// the runtime types and the bfloat16 intrinsics. Map them onto HIP here so the
// device sources stay close to upstream.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

typedef hipStream_t cudaStream_t;
typedef hipError_t cudaError_t;
typedef hipMemPool_t cudaMemPool_t;

#ifdef BF16_AVAILABLE
#include <hip/hip_common.h>
#include <hip/amd_detail/amd_hip_bf16.h>
typedef __hip_bfloat162 __nv_bfloat162;
typedef __hip_bfloat16 __nv_bfloat16;
typedef __hip_bfloat162_raw __nv_bfloat162_raw;
typedef __hip_bfloat16_raw __nv_bfloat16_raw;
#endif
#else
#include <cuda.h>
#include <cuda_fp16.h>

#ifdef BF16_AVAILABLE
#include <cuda_bf16.h>
#endif
#endif  // __HIP_PLATFORM_AMD__

#define DS_HD_INLINE __host__ __device__ __forceinline__
#define DS_D_INLINE __device__ __forceinline__

#ifdef __HIP_PLATFORM_AMD__

// constexpr variant of warpSize for templating
constexpr int hw_warp_size = 64;
#define HALF_PRECISION_AVAILABLE = 1
#include <hip/hip_cooperative_groups.h>
#include <hip/hip_fp16.h>

// CUDA's cooperative_groups.h provides this alias; HIP's does not.
namespace cg = cooperative_groups;

#else  // !__HIP_PLATFORM_AMD__

// constexpr variant of warpSize for templating
constexpr int hw_warp_size = 32;

#if __CUDA_ARCH__ >= 530
#define HALF_PRECISION_AVAILABLE = 1
#define PTX_AVAILABLE
#endif  // __CUDA_ARCH__ >= 530

#if __CUDA_ARCH__ >= 800
#define ASYNC_COPY_AVAILABLE
#endif  // __CUDA_ARCH__ >= 800

#include <cooperative_groups.h>
#include <cuda_fp16.h>

#endif  //__HIP_PLATFORM_AMD__

inline int next_pow2(const int val)
{
    int rounded_val = val - 1;
    rounded_val |= rounded_val >> 1;
    rounded_val |= rounded_val >> 2;
    rounded_val |= rounded_val >> 4;
    rounded_val |= rounded_val >> 8;
    return rounded_val + 1;
}
