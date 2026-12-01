#include "core/runtime/coccl_comm.h"

#include "alloc.h"
#include "checks.h"
#include "comm.h"
#include "core/backend/coccl_backend_collectives.h"
#include "core/training/coccl_training_assist.h"

#include <map>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

namespace {

struct cocclHierarchicalCommState {
  ncclComm_t intraComm = nullptr;
  ncclComm_t interComm = nullptr;
  int nNodes = 0;
  int ranksPerNode = 0;
  int* outputChunkOwner = nullptr;
  int* inputChunkPosition = nullptr;  // pinned: read by the pack kernel
};

pthread_mutex_t commLock = PTHREAD_MUTEX_INITIALIZER;
std::map<ncclComm_t, cocclHierarchicalCommState> comms;

ncclResult_t destroyHierarchy(cocclHierarchicalCommState hierarchy) {
  ncclResult_t result = ncclSuccess;
  if (hierarchy.intraComm != nullptr) {
    const ncclResult_t destroyResult = ncclCommDestroy(hierarchy.intraComm);
    if (result == ncclSuccess) result = destroyResult;
  }
  if (hierarchy.interComm != nullptr) {
    const ncclResult_t destroyResult = ncclCommDestroy(hierarchy.interComm);
    if (result == ncclSuccess) result = destroyResult;
  }
  if (hierarchy.outputChunkOwner != nullptr) {
    (void)cudaFreeHost(hierarchy.outputChunkOwner);
  }
  if (hierarchy.inputChunkPosition != nullptr) {
    (void)cudaFreeHost(hierarchy.inputChunkPosition);
  }
  return result;
}

// The hierarchy decomposes the rank set into a 2D grid: intra position p is the
// rank's index among the ranks of its host (ascending global rank) and inter
// position j is its index among the ranks sharing its local index. Both split
// comms order their ranks ascending by global rank (the split key), so p and j
// are exactly the child comm ranks.
//
// position[r] = p * nNodes + j is therefore the slot that rank r's chunk must
// occupy before an AllToAll over either child comm (intra first, then inter),
// and owner[q] = r is its inverse: the rank owning the payload at slot q. This
// reduces to (r % ranksPerNode) * nNodes + r / ranksPerNode only when ranks are
// mapped node-major; with a round-robin mapping it is the identity. Using rank
// arithmetic instead silently misroutes both, so derive it from the topology.
ncclResult_t buildChunkLayout(ncclComm_t comm, int** ownersRet,
                              int** positionRet) {
  const int nRanks = comm->nRanks;
  const int nNodes = comm->nNodes;
  const int ranksPerNode = comm->localRanks;
  if (nNodes <= 0 || ranksPerNode <= 0 || nNodes * ranksPerNode != nRanks) {
    return ncclInvalidArgument;
  }
  int* owners = nullptr;
  int* position = nullptr;
  NCCLCHECK(ncclCalloc(&owners, nRanks));
  if (ncclCalloc(&position, nRanks) != ncclSuccess) {
    free(owners);
    return ncclSystemError;
  }
  for (int r = 0; r < nRanks; ++r) owners[r] = -1;
  for (int r = 0; r < nRanks; ++r) {
    int intra = 0;
    int inter = 0;
    for (int s = 0; s < r; ++s) {
      intra += comm->rankToNode[s] == comm->rankToNode[r];
      inter += comm->rankToLocalRank[s] == comm->rankToLocalRank[r];
    }
    const int slot = intra * nNodes + inter;
    if (slot < 0 || slot >= nRanks || owners[slot] >= 0) {
      free(owners);
      free(position);
      return ncclInvalidArgument;
    }
    owners[slot] = r;
    position[r] = slot;
  }
  *ownersRet = owners;
  *positionRet = position;
  return ncclSuccess;
}

}  // namespace

ncclResult_t cocclCommCreate(ncclComm_t comm) {
  pthread_mutex_lock(&commLock);
  comms.emplace(comm, cocclHierarchicalCommState{});
  pthread_mutex_unlock(&commLock);
  return ncclSuccess;
}

ncclResult_t cocclCommDestroy(ncclComm_t comm) {
  cocclHierarchicalCommState hierarchy;
  pthread_mutex_lock(&commLock);
  auto found = comms.find(comm);
  if (found != comms.end()) {
    hierarchy = found->second;
    comms.erase(found);
  }
  pthread_mutex_unlock(&commLock);
  return destroyHierarchy(hierarchy);
}

ncclResult_t cocclCommGetHierarchicalComms(
    ncclComm_t comm, cocclHierarchicalComms* hierarchy) {
  pthread_mutex_lock(&commLock);
  cocclHierarchicalCommState& state = comms.at(comm);
  if (state.intraComm != nullptr) {
    *hierarchy = {comm, state.intraComm, state.interComm, state.nNodes,
                  state.ranksPerNode, state.outputChunkOwner,
                  state.inputChunkPosition};
    pthread_mutex_unlock(&commLock);
    return ncclSuccess;
  }
  pthread_mutex_unlock(&commLock);

  cocclHierarchicalCommState created;
  // Group by the topology's own host detection, never by rank arithmetic:
  // rank / localRanks only matches a host when ranks are mapped node-major,
  // and a round-robin mapping silently turns the "intra" leg into the
  // cross-node one (measured: 4x the intended IB volume).
  const int node = comm->rankToNode[comm->rank];
  const int localRank = comm->rankToLocalRank[comm->rank];
  CUDACHECK(cudaSetDevice(comm->cudaDev));
  ncclResult_t result =
      cocclBackendCommSplit(comm, node, comm->rank, &created.intraComm);
  if (result == ncclSuccess) {
    cocclTrainingAssistUnregister(created.intraComm);
    result = cocclBackendCommSplit(comm, localRank, comm->rank,
                                   &created.interComm);
  }
  int* owners = nullptr;
  int* position = nullptr;
  if (result == ncclSuccess) {
    result = buildChunkLayout(comm, &owners, &position);
  }
  // Both tables are read by device kernels, so keep them in mapped host
  // memory rather than plain heap: one block per table, freed by
  // destroyHierarchy.
  void* pinnedOwner = nullptr;
  void* pinnedPosition = nullptr;
  if (result == ncclSuccess) {
    const cudaError_t ownerResult = cudaHostAlloc(
        &pinnedOwner, sizeof(int) * (size_t)comm->nRanks, cudaHostAllocMapped);
    const cudaError_t positionResult = cudaHostAlloc(
        &pinnedPosition, sizeof(int) * (size_t)comm->nRanks,
        cudaHostAllocMapped);
    if (ownerResult != cudaSuccess || positionResult != cudaSuccess) {
      if (pinnedOwner != nullptr) (void)cudaFreeHost(pinnedOwner);
      if (pinnedPosition != nullptr) (void)cudaFreeHost(pinnedPosition);
      result = ncclUnhandledCudaError;
    } else {
      memcpy(pinnedOwner, owners, sizeof(int) * (size_t)comm->nRanks);
      memcpy(pinnedPosition, position, sizeof(int) * (size_t)comm->nRanks);
      created.outputChunkOwner = static_cast<int*>(pinnedOwner);
      created.inputChunkPosition = static_cast<int*>(pinnedPosition);
    }
  }
  free(owners);
  free(position);
  if (result != ncclSuccess) {
    (void)destroyHierarchy(created);
    return result;
  }
  created.nNodes = comm->nNodes;
  created.ranksPerNode = comm->localRanks;
  cocclTrainingAssistUnregister(created.interComm);

  pthread_mutex_lock(&commLock);
  comms.at(comm) = created;
  pthread_mutex_unlock(&commLock);
  *hierarchy = {comm, created.intraComm, created.interComm, created.nNodes,
                created.ranksPerNode, created.outputChunkOwner,
                created.inputChunkPosition};
  return ncclSuccess;
}
