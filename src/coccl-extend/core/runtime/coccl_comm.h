#ifndef COCCL_COMM_H_
#define COCCL_COMM_H_

#include "nccl.h"

struct cocclHierarchicalComms {
  ncclComm_t ownerComm = nullptr;
  ncclComm_t intraComm = nullptr;  // ranks sharing a host
  ncclComm_t interComm = nullptr;  // ranks sharing a local index, one per host
  int nNodes = 0;
  int ranksPerNode = 0;
  // outputChunkOwner[i] is the global rank that produced chunk i after an
  // inter-then-intra gather pair. Pinned and mapped, so device kernels may
  // read it directly. Owned by the comm cache; valid until the owning comm is
  // destroyed.
  const int* outputChunkOwner = nullptr;
  // inputChunkPosition[r] is the slot that rank r's chunk must occupy before an
  // AllToAll over either child comm, i.e. the inverse permutation of
  // outputChunkOwner. Pinned, so device kernels may read it directly.
  const int* inputChunkPosition = nullptr;
};

ncclResult_t cocclCommCreate(ncclComm_t comm);
ncclResult_t cocclCommDestroy(ncclComm_t comm);
ncclResult_t cocclCommGetHierarchicalComms(
    ncclComm_t comm, cocclHierarchicalComms* hierarchy);

#endif
