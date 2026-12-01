// ROCm port shim: map the handful of CUDA runtime spellings used by the
// upstream plugin host code onto their HIP equivalents.
#pragma once

#if defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime.h>

typedef hipStream_t cudaStream_t;
typedef hipError_t cudaError_t;
typedef hipEvent_t cudaEvent_t;

#define cudaSuccess hipSuccess
#define cudaGetLastError hipGetLastError
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemsetAsync hipMemsetAsync
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEventDestroy hipEventDestroy
#define cudaStreamWaitEvent hipStreamWaitEvent
#define cudaErrorNotReady hipErrorNotReady
#define cudaGetErrorString hipGetErrorString
#define cudaFuncSetAttribute hipFuncSetAttribute
#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
#define cudaEventCreate hipEventCreate
#define cudaEventElapsedTime hipEventElapsedTime
#define cudaThreadSynchronize hipDeviceSynchronize

// cuRAND -> hipRAND (stochastic-rounding paths only).
#include <hiprand_kernel.h>
typedef hiprandState curandState;
typedef hiprandStatePhilox4_32_10_t curandStatePhilox4_32_10_t;
#define curand_init     hiprand_init
#define curand_uniform  hiprand_uniform
#define curand_normal   hiprand_normal
#endif
