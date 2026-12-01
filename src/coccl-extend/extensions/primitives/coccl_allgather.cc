#include "core/runtime/coccl_primitive_dispatch.h"

#include "core/pipeline/coccl_pipeline.h"
#include "core/runtime/coccl_comm.h"
#include "core/runtime/coccl_prepared_call.h"
#include "comm.h"

#include <stdlib.h>
#include <string.h>

namespace {

// Leg isolation for diagnosis: "inter" or "intra" runs one gather only. The
// result is not a correct AllGather, so timing is all those modes are for.
const char* legVariant() {
  const char* value = getenv("COCCL_AG_TWOSHOT_LEGS");
  return value == nullptr ? "" : value;
}

bool uniformHierarchy(ncclComm_t comm) {
  if (comm->nNodes <= 1 || comm->localRanks <= 1 ||
      comm->nRanks != comm->nNodes * comm->localRanks) {
    return false;
  }
  for (int node = 0; node < comm->nNodes; ++node) {
    if (comm->nodeRanks[node].localRanks != comm->localRanks) return false;
  }
  return true;
}

ncclResult_t executeOneShot(const cocclPreparedCall* prepared) {
  const cocclInfo& info = prepared->info;
  const cocclCompressionScope scope = info.comm->nNodes == 1
      ? cocclCompressionScope::Intra
      : cocclCompressionScope::Default;
  cocclPipelineStage stages[4];
  const cocclPipelineSpec spec = cocclBuildAllGatherSpec(
      info, cocclAlgorithmAllGatherOneShot, prepared->compressors.get(scope),
      info.comm, nullptr, stages);
  return cocclRunPipeline(&spec);
}

// Two-shot AllGather: ship the compressed local chunk 1:1 across the node
// boundary, then distribute the (own, remote) pair inside each node. The two
// gather legs leave the chunks in child-comm order, so the trailing decompress
// reorders them to global rank order. The permutation comes from the
// topology-derived tables (see coccl_comm.h): rank arithmetic only matches a
// node-major mapping and misroutes a round-robin one.
ncclResult_t executeTwoShot(const cocclPreparedCall* prepared) {
  const cocclInfo& info = prepared->info;
  if (!uniformHierarchy(info.comm)) return ncclInvalidUsage;

  cocclHierarchicalComms hierarchy;
  NCCLCHECK(cocclCommGetHierarchicalComms(info.comm, &hierarchy));
  // Deviation from 2.27: the two-shot local chunk uses the operation's
  // default compressor, which is what the v3/training policies configure.
  void* const compressor = prepared->compressors.get(
      cocclCompressionScope::Default);
  cocclPipelineStage stages[4];
  cocclPipelineSpec spec = cocclBuildAllGatherSpec(
      info, cocclAlgorithmAllGatherTwoShot, compressor,
      hierarchy.interComm, hierarchy.intraComm, stages);
  spec.inputChunkPosition = hierarchy.inputChunkPosition;
  spec.outputChunkOwner = hierarchy.outputChunkOwner;
  if (strcmp(legVariant(), "inter") == 0) {
    spec.stageCount = 2;
  } else if (strcmp(legVariant(), "intra") == 0) {
    stages[1] = stages[2];
    spec.stageCount = 2;
  }
  return cocclRunPipeline(&spec);
}

}  // namespace

cocclPipelineSpec cocclBuildAllGatherSpec(
    const cocclInfo& info, cocclAlgorithmKind algorithm, void* compressor,
    ncclComm_t gatherComm, ncclComm_t intraComm,
    cocclPipelineStage* stages) {
  const bool twoShot = algorithm == cocclAlgorithmAllGatherTwoShot;
  const bool encoded = twoShot || compressor != nullptr;
  int stageCount = 0;
  if (encoded) stages[stageCount++] = cocclPipelineCompress(compressor);
  stages[stageCount++] = cocclPipelineAllGather(gatherComm);
  if (twoShot) stages[stageCount++] = cocclPipelineAllGather(intraComm);
  if (encoded) stages[stageCount++] = cocclPipelineDecompress();
  return {
      twoShot ? "allgather-twoshot" : encoded ? "allgather" : "allgather-native",
      info.sendbuff, info.recvbuff, info.count, 1,
      info.datatype, info.comm, info.stream, stages, stageCount,
      cocclPipelineInPlaceInputRankChunk,
      cocclPipelineInputContiguous,
      twoShot ? cocclPipelineOutputHierarchicalAllGather
              : cocclPipelineOutputContiguous};
}

ncclResult_t cocclExecuteAllGather(const cocclPreparedCall* prepared) {
  switch (prepared->algorithm) {
    case cocclAlgorithmAllGatherOneShot:
      return executeOneShot(prepared);
    case cocclAlgorithmAllGatherTwoShot:
      return executeTwoShot(prepared);
    default:
      return ncclInvalidArgument;
  }
}
