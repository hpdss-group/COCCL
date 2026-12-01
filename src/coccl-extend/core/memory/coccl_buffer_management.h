#ifndef COCCL_BUFFER_MANAGEMENT_H_
#define COCCL_BUFFER_MANAGEMENT_H_

#include <stddef.h>

#include "nccl.h"

// A workspace lease owned by one NCCL communicator. Primitive code consumes
// ptr/bytes and returns the opaque backend fields through cocclReleaseBuffer.
struct cocclBufferHandle {
  void* ptr = nullptr;
  size_t bytes = 0;
  ncclComm_t ownerComm = nullptr;
  void* block = nullptr;
  void* slice = nullptr;
};

// Registration strength a pipeline stage asks for. COCCL 2.27 requests
// Symmetric (ncclCommWindowRegister) for eligible single-node unframed
// AllGather/ReduceScatter stages; RCCL 2.22.3 has no window API, so the memory
// layer downgrades it to ncclCommRegister.
enum class cocclBufferRegistrationKind {
  Ordinary,
  Symmetric,
};

ncclResult_t cocclBufferCommInit(ncclComm_t comm);
ncclResult_t cocclBufferCommDestroy(ncclComm_t comm);

ncclResult_t cocclGetBuffer(ncclComm_t comm, size_t bytes,
                            cudaStream_t stream,
                            cocclBufferHandle* buffer);
ncclResult_t cocclGetBufferForComm(ncclComm_t ownerComm,
                                   ncclComm_t registeredComm, size_t bytes,
                                   cocclBufferRegistrationKind registration,
                                   cudaStream_t stream,
                                   cocclBufferHandle* buffer);
ncclResult_t cocclGetUnregisteredBuffer(ncclComm_t ownerComm, size_t bytes,
                                        cudaStream_t stream,
                                        cocclBufferHandle* buffer);
ncclResult_t cocclRegisterBufferForComm(cocclBufferHandle* buffer,
                                        ncclComm_t registeredComm,
                                        cocclBufferRegistrationKind registration);
ncclResult_t cocclReleaseBuffer(cocclBufferHandle* buffer,
                                cudaStream_t stream);
// Completion-aware VMM reclaim for one communicator's pool: unmap physical
// memory of fully free slices back to the driver. No-op for legacy pools.
ncclResult_t cocclBufferTrim(ncclComm_t comm);

#endif
