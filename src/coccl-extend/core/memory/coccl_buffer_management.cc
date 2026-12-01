#include "core/memory/coccl_buffer_management.h"

#include "checks.h"
#include "core/config/coccl_config.h"
#include "core/memory/coccl_buffer_internal.h"

#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <pthread.h>

using namespace coccl_buffer;

namespace {

pthread_mutex_t bufferLock = PTHREAD_MUTEX_INITIALIZER;
std::map<ncclComm_t, std::unique_ptr<CommBufferPool>> commPools;

CommBufferPool* findPool(ncclComm_t comm) {
  auto found = commPools.find(comm);
  return found == commPools.end() ? nullptr : found->second.get();
}

ncclResult_t legacyAcquireOp(CommBufferPool* pool, ncclComm_t registeredComm,
                             cocclBufferRegistrationKind registration,
                             size_t bytes, cudaStream_t stream,
                             cocclBufferHandle* buffer) {
  return legacyAcquire(pool, registeredComm, registration, bytes, stream,
                       buffer);
}

ncclResult_t legacyRegisterOp(cocclBufferHandle* buffer,
                              ncclComm_t registeredComm,
                              cocclBufferRegistrationKind registration) {
  return legacyRegister(buffer, registeredComm, registration);
}

ncclResult_t legacyReleaseOp(cocclBufferHandle* buffer, cudaStream_t stream) {
  return legacyRelease(buffer, stream);
}

ncclResult_t legacyDeregisterOp(CommBufferPool* pool, ncclComm_t comm) {
  return legacyDeregisterComm(pool, comm);
}

ncclResult_t legacyMaintainOp(CommBufferPool*) {
  // Legacy blocks own fixed allocations; there is nothing to reclaim.
  return ncclSuccess;
}

ncclResult_t legacyDestroyOp(CommBufferPool* pool) {
  return legacyDestroy(pool);
}

const BufferBackendOps legacyOps = {
    legacyAcquireOp, legacyRegisterOp, legacyReleaseOp,
    legacyDeregisterOp, legacyMaintainOp, legacyDestroyOp};

#if COCCL_HAVE_VMM
ncclResult_t vmmAcquireOp(CommBufferPool* pool, ncclComm_t registeredComm,
                          cocclBufferRegistrationKind registration,
                          size_t bytes, cudaStream_t stream,
                          cocclBufferHandle* buffer) {
  return vmmAcquire(&pool->vmm, registeredComm, registration, bytes, stream,
                    buffer);
}

ncclResult_t vmmRegisterOp(cocclBufferHandle* buffer,
                           ncclComm_t registeredComm,
                           cocclBufferRegistrationKind registration) {
  return vmmRegister(buffer, registeredComm, registration);
}

ncclResult_t vmmReleaseOp(cocclBufferHandle* buffer, cudaStream_t stream) {
  return vmmRelease(buffer, stream);
}

ncclResult_t vmmDeregisterOp(CommBufferPool* pool, ncclComm_t comm) {
  return vmmDeregisterComm(&pool->vmm, comm);
}

ncclResult_t vmmMaintainOp(CommBufferPool* pool) {
  return vmmMaintain(&pool->vmm);
}

ncclResult_t vmmDestroyOp(CommBufferPool* pool) {
  return vmmDestroy(&pool->vmm);
}

const BufferBackendOps vmmOps = {vmmAcquireOp, vmmRegisterOp, vmmReleaseOp,
                                 vmmDeregisterOp, vmmMaintainOp, vmmDestroyOp};
#endif

// COCCL_BUFFER_BACKEND overrides [buffer].backend. Both are read once per
// communicator at init; the backend is never switched while a pool is live.
cocclBufferBackend requestedBackend(const char** source) {
  const char* env = getenv("COCCL_BUFFER_BACKEND");
  if (env != nullptr && env[0] != '\0') {
    *source = "COCCL_BUFFER_BACKEND";
    if (strcmp(env, "legacy") == 0) return cocclBufferBackend::Legacy;
    if (strcmp(env, "vmm") == 0) return cocclBufferBackend::Vmm;
    if (strcmp(env, "auto") == 0) return cocclBufferBackend::Auto;
    if (strcmp(env, "eager") == 0) return cocclBufferBackend::Eager;
    WARN("COCCL_BUFFER_BACKEND must be legacy, vmm, auto or eager (got '%s'); "
         "using legacy", env);
    return cocclBufferBackend::Legacy;
  }
  if (cocclConfigInitialize()) {
    *source = "config";
    return cocclGetConfig().buffer.backend;
  }
  *source = "default";
  return cocclBufferBackend::Legacy;
}

ncclResult_t initPool(ncclComm_t comm, CommBufferPool* pool) {
  pool->ownerComm = comm;
  pool->cudaDev = comm->cudaDev;

  const char* source = "default";
  const cocclBufferBackend requested = requestedBackend(&source);
  BufferBackend selected = BufferBackend::Legacy;

#if COCCL_HAVE_VMM
  if (requested != cocclBufferBackend::Legacy) {
    bool available = false;
    const bool eager = requested == cocclBufferBackend::Eager;
    NCCLCHECK(vmmInit(&pool->vmm, comm, eager, &available));
    if (available) {
      selected = BufferBackend::Vmm;
    } else if (requested == cocclBufferBackend::Vmm ||
               requested == cocclBufferBackend::Eager) {
      // Per-communicator fallback: a VMM request that the local device or
      // runtime cannot satisfy must not break the communicator.
      WARN("COCCL buffer comm %p requested %s but it is unavailable; "
           "falling back to legacy", comm,
           requested == cocclBufferBackend::Eager ? "eager VMM" : "VMM");
    }
  }
#else
  if (requested != cocclBufferBackend::Legacy) {
    WARN("COCCL buffer comm %p requested %s but this build has no VMM "
         "backend; falling back to legacy", comm,
         requested == cocclBufferBackend::Vmm
             ? "VMM"
             : (requested == cocclBufferBackend::Eager ? "eager VMM" : "auto"));
  }
#endif

  pool->backend = selected;
  pool->ops = bufferBackendOps(selected);
  pool->canFallback = requested == cocclBufferBackend::Auto &&
      selected == BufferBackend::Vmm;
  const char* requestedLabel = "legacy";
  switch (requested) {
    case cocclBufferBackend::Legacy: requestedLabel = "legacy"; break;
    case cocclBufferBackend::Vmm: requestedLabel = "vmm"; break;
    case cocclBufferBackend::Auto: requestedLabel = "auto"; break;
    case cocclBufferBackend::Eager: requestedLabel = "eager"; break;
  }
  INFO(COCCL_MEMORY, "COCCL buffer comm %p backend %s (requested %s from %s)",
       comm, bufferBackendLabel(selected), requestedLabel, source);
  return ncclSuccess;
}

ncclResult_t deregisterComm(CommBufferPool* pool, ncclComm_t comm) {
  return pool->ops->deregisterComm(pool, comm);
}

ncclResult_t destroyPool(CommBufferPool* pool) {
  const size_t releasedBytes = pool->totalBytes;
  NCCLCHECK(pool->ops->destroy(pool));
  INFO(COCCL_MEMORY, "COCCL %s buffer comm %p released %zu legacy bytes",
       bufferBackendLabel(pool->backend), pool->ownerComm, releasedBytes);
  return ncclSuccess;
}

ncclResult_t acquire(ncclComm_t ownerComm, ncclComm_t registeredComm,
                     cocclBufferRegistrationKind registration, size_t bytes,
                     cudaStream_t stream, cocclBufferHandle* buffer) {
  if (ownerComm == nullptr || buffer == nullptr) return ncclInvalidArgument;
  *buffer = {};

  ncclResult_t ret = ncclSuccess;
  pthread_mutex_lock(&bufferLock);
  CommBufferPool* pool = findPool(ownerComm);
  if (pool == nullptr) {
    ret = ncclInvalidUsage;
    goto exit;
  }
  CUDACHECKGOTO(cudaSetDevice(pool->cudaDev), ret, exit);
  bytes = alignUp(bytes == 0 ? 1 : bytes);
  ret = pool->ops->acquire(pool, registeredComm, registration, bytes, stream,
                           buffer);
#if COCCL_HAVE_VMM
  // The auto probe is the first VMM acquire only. Tearing the pool down is
  // safe only while it has no blocks: after that the caller (and the COCCL
  // pipeline) still holds pointers into earlier VMM blocks, so a later failure
  // must be reported, not "fixed" by freeing memory under the pipeline.
  // `blocks.empty()` is the real invariant; `canFallback` only records that
  // this communicator asked for auto and has not fallen back yet.
  if (ret != ncclSuccess && pool->canFallback && pool->vmm.blocks.empty()) {
    WARN("COCCL buffer comm %p auto VMM probe failed (%s); falling back to "
         "legacy", ownerComm, ncclGetErrorString(ret));
    NCCLCHECKGOTO(vmmDestroy(&pool->vmm), ret, exit);
    pool->canFallback = false;
    pool->backend = BufferBackend::Legacy;
    pool->ops = bufferBackendOps(BufferBackend::Legacy);
    NCCLCHECKGOTO(legacyAcquire(pool, registeredComm, registration, bytes,
                                stream, buffer),
                  ret, exit);
  }
  if (ret != ncclSuccess && pool->canFallback) {
    WARN("COCCL buffer comm %p VMM allocation of %zu bytes failed after the "
         "auto probe succeeded; not falling back because earlier VMM buffers "
         "are still alive", ownerComm, bytes);
  }
#endif
  if (ret != ncclSuccess) goto exit;

exit:
  pthread_mutex_unlock(&bufferLock);
  return ret;
}

}  // namespace

namespace coccl_buffer {

const BufferBackendOps* bufferBackendOps(BufferBackend backend) {
#if COCCL_HAVE_VMM
  if (backend == BufferBackend::Vmm) return &vmmOps;
#endif
  return &legacyOps;
}

const char* bufferBackendLabel(BufferBackend backend) {
  return backend == BufferBackend::Vmm ? "VMM" : "legacy";
}

ncclResult_t registerBuffer(ncclComm_t comm, void* ptr, size_t bytes,
                            cocclBufferRegistrationKind requested,
                            BufferRegistration* registration) {
  *registration = {};
  registration->comm = comm;
  registration->ptr = ptr;
  registration->bytes = bytes;
  registration->kind = requested;
#if COCCL_HAVE_WINDOW
  if (requested == cocclBufferRegistrationKind::Symmetric) {
    NCCLCHECK(ncclCommWindowRegister(comm, ptr, bytes,
                                     &registration->window,
                                     NCCL_WIN_COLL_SYMMETRIC));
    if (registration->window != nullptr) return ncclSuccess;
  }
#else
  if (requested == cocclBufferRegistrationKind::Symmetric) {
    // RCCL 2.22.3 has no ncclCommWindowRegister. Record Symmetric anyway so a
    // repeated Symmetric request is considered satisfied, and use the ordinary
    // registration handle (the strongest primitive this runtime exposes).
    INFO(COCCL_MEMORY,
         "COCCL buffer comm %p Symmetric registration downgraded to "
         "ncclCommRegister (no window API on this runtime) ptr %p bytes %zu",
         comm, ptr, bytes);
  }
#endif
  NCCLCHECK(ncclCommRegister(comm, ptr, bytes, &registration->handle));
  return ncclSuccess;
}

ncclResult_t upgradeRegistration(
    BufferRegistration* registration,
    cocclBufferRegistrationKind requested) {
  if (registrationSatisfies(*registration, requested)) return ncclSuccess;
#if COCCL_HAVE_WINDOW
  NCCLCHECK(ncclCommWindowRegister(registration->comm, registration->ptr,
                                   registration->bytes,
                                   &registration->window,
                                   NCCL_WIN_COLL_SYMMETRIC));
  registration->kind = requested;
  return ncclSuccess;
#else
  // Unreachable where no window API exists: every registration records the
  // requested kind, so registrationSatisfies() is always true for an existing
  // entry and the downgrade happens once, inside registerBuffer().
  registration->kind = requested;
  return ncclSuccess;
#endif
}

ncclResult_t deregisterBuffer(BufferRegistration* registration) {
  ncclResult_t ret = ncclSuccess;
#if COCCL_HAVE_WINDOW
  if (registration->window != nullptr) {
    NCCLCHECKGOTO(ncclCommWindowDeregister(registration->comm,
                                           registration->window),
                  ret, exit);
    registration->window = nullptr;
  }
#endif
  if (registration->handle != nullptr) {
    NCCLCHECKGOTO(ncclCommDeregister(registration->comm, registration->handle),
                  ret, exit);
    registration->handle = nullptr;
  }
exit:
  return ret;
}

bool registrationSatisfies(const BufferRegistration& registration,
                           cocclBufferRegistrationKind requested) {
  return registration.kind == cocclBufferRegistrationKind::Symmetric ||
      requested == cocclBufferRegistrationKind::Ordinary;
}

}  // namespace coccl_buffer

ncclResult_t cocclBufferCommInit(ncclComm_t comm) {
  if (comm == nullptr) return ncclInvalidArgument;

  pthread_mutex_lock(&bufferLock);
  if (findPool(comm) == nullptr) {
    std::unique_ptr<CommBufferPool> pool(new CommBufferPool());
    ncclResult_t ret = initPool(comm, pool.get());
    if (ret == ncclSuccess) commPools.emplace(comm, std::move(pool));
    pthread_mutex_unlock(&bufferLock);
    return ret;
  }
  pthread_mutex_unlock(&bufferLock);
  return ncclSuccess;
}

ncclResult_t cocclBufferCommDestroy(ncclComm_t comm) {
  if (comm == nullptr) return ncclSuccess;

  ncclResult_t ret = ncclSuccess;
  pthread_mutex_lock(&bufferLock);

  // A parent-owned block may also be registered with a hierarchical child.
  for (auto& entry : commPools) {
    if (entry.first == comm) continue;
    NCCLCHECKGOTO(deregisterComm(entry.second.get(), comm), ret, exit);
  }

  {
    auto found = commPools.find(comm);
    if (found != commPools.end()) {
      NCCLCHECKGOTO(destroyPool(found->second.get()), ret, exit);
      commPools.erase(found);
    }
  }

exit:
  pthread_mutex_unlock(&bufferLock);
  return ret;
}

ncclResult_t cocclGetBufferForComm(ncclComm_t ownerComm,
                                   ncclComm_t registeredComm, size_t bytes,
                                   cocclBufferRegistrationKind registration,
                                   cudaStream_t stream,
                                   cocclBufferHandle* buffer) {
  if (registeredComm == nullptr) return ncclInvalidArgument;
  return acquire(ownerComm, registeredComm, registration, bytes, stream,
                 buffer);
}

ncclResult_t cocclGetBuffer(ncclComm_t comm, size_t bytes,
                            cudaStream_t stream,
                            cocclBufferHandle* buffer) {
  return cocclGetBufferForComm(comm, comm, bytes,
                               cocclBufferRegistrationKind::Ordinary, stream,
                               buffer);
}

ncclResult_t cocclGetUnregisteredBuffer(ncclComm_t ownerComm, size_t bytes,
                                        cudaStream_t stream,
                                        cocclBufferHandle* buffer) {
  return acquire(ownerComm, nullptr, cocclBufferRegistrationKind::Ordinary,
                 bytes, stream, buffer);
}

ncclResult_t cocclRegisterBufferForComm(cocclBufferHandle* buffer,
                                        ncclComm_t registeredComm,
                                        cocclBufferRegistrationKind registration) {
  if (buffer == nullptr || buffer->slice == nullptr ||
      registeredComm == nullptr) {
    return ncclInvalidArgument;
  }

  ncclResult_t ret = ncclSuccess;
  pthread_mutex_lock(&bufferLock);
  BufferBlock* block = static_cast<BufferBlock*>(buffer->block);
  NCCLCHECKGOTO(bufferBackendOps(block->backend)
                    ->registerBuffer(buffer, registeredComm, registration),
                ret, exit);

exit:
  pthread_mutex_unlock(&bufferLock);
  return ret;
}

ncclResult_t cocclBufferTrim(ncclComm_t comm) {
  if (comm == nullptr) return ncclInvalidArgument;

  ncclResult_t ret = ncclSuccess;
  pthread_mutex_lock(&bufferLock);
  CommBufferPool* pool = findPool(comm);
  if (pool != nullptr) {
    CUDACHECKGOTO(cudaSetDevice(pool->cudaDev), ret, exit);
    NCCLCHECKGOTO(pool->ops->maintain(pool), ret, exit);
  }
exit:
  pthread_mutex_unlock(&bufferLock);
  return ret;
}

ncclResult_t cocclReleaseBuffer(cocclBufferHandle* buffer,
                                cudaStream_t stream) {
  if (buffer == nullptr || buffer->slice == nullptr) return ncclSuccess;

  ncclResult_t ret = ncclSuccess;
  pthread_mutex_lock(&bufferLock);
  BufferBlock* block = static_cast<BufferBlock*>(buffer->block);
  NCCLCHECKGOTO(bufferBackendOps(block->backend)->release(buffer, stream),
                ret, exit);

exit:
  if (ret == ncclSuccess) *buffer = {};
  pthread_mutex_unlock(&bufferLock);
  return ret;
}
