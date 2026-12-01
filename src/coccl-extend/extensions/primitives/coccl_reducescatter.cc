#include "core/runtime/coccl_primitive_dispatch.h"

#include <stdlib.h>

#include "checks.h"
#include "extensions/primitives/coccl_hierarchical_reduction.h"
#include "core/pipeline/coccl_pipeline.h"
#include "core/runtime/coccl_comm.h"
#include "core/runtime/coccl_prepared_call.h"
#include "comm.h"

namespace {

ncclResult_t runOneShot(const cocclPreparedCall* prepared) {
  const cocclInfo& info = prepared->info;
  const cocclCompressionScope scope = info.comm->nNodes == 1
      ? cocclCompressionScope::Intra
      : cocclCompressionScope::Default;
  const cocclPipelineStage stages[] = {
      cocclPipelineCompress(prepared->compressors.get(scope)),
      cocclPipelineAllToAll(info.comm),
      cocclPipelineDecompressReduce((size_t)info.comm->nRanks),
  };
  const cocclPipelineSpec spec = {
      "reducescatter-oneshot", info.sendbuff, info.recvbuff, info.count,
      (size_t)info.comm->nRanks, info.datatype, info.comm, info.stream, stages,
      (int)(sizeof(stages) / sizeof(stages[0])),
      cocclPipelineInPlaceOutputRankChunk,
      cocclPipelineInputContiguous};
  return cocclRunPipeline(&spec);
}

// Leg isolation for diagnosis: "intra" drops the cross-node exchange (stage
// index 3), "inter" drops the in-node one (stage index 1). Both keep the
// chunk ladder ending at the real output shape, so neither can write out of
// bounds; the data is not a correct ReduceScatter and only the timing is used.
const char* legVariant() {
  const char* value = getenv("COCCL_RS_TWOSHOT_LEGS");
  return value == nullptr ? "" : value;
}

ncclResult_t runTwoShot(const cocclPreparedCall* prepared) {
  const cocclInfo& info = prepared->info;
  ncclComm_t comm = info.comm;
  cocclHierarchicalComms hierarchy;
  NCCLCHECK(cocclCommGetHierarchicalComms(comm, &hierarchy));

  cocclPipelineStage full[kCocclPipelineExplicitStages];
  const int fullCount = cocclBuildHierarchicalReduction(
      prepared, hierarchy.intraComm, hierarchy.interComm, nullptr, full);

  int dropAt = -1;
  const char* legs = legVariant();
  if (strcmp(legs, "intra") == 0) {
    dropAt = 3;
  } else if (strcmp(legs, "inter") == 0) {
    dropAt = 1;
  }
  cocclPipelineStage stages[kCocclPipelineExplicitStages];
  int stageCount = 0;
  for (int i = 0; i < fullCount; ++i) {
    if (i != dropAt) stages[stageCount++] = full[i];
  }

  cocclPipelineSpec spec = {
      "reducescatter-twoshot", info.sendbuff, info.recvbuff, info.count,
      (size_t)comm->nRanks, info.datatype, comm, info.stream, stages,
      stageCount,
      cocclPipelineInPlaceOutputRankChunk,
      cocclPipelineInputHierarchicalSwizzle};
  // Topology-derived layout: the arithmetic fallback assumes a node-major rank
  // mapping and silently misroutes a round-robin one.
  spec.inputChunkPosition = hierarchy.inputChunkPosition;
  spec.outputChunkOwner = hierarchy.outputChunkOwner;
  return cocclRunPipeline(&spec);
}

}  // namespace

ncclResult_t cocclExecuteReduceScatter(const cocclPreparedCall* prepared) {
  if (prepared->algorithm == cocclAlgorithmReduceScatterOneShot) {
    return runOneShot(prepared);
  }
  ncclComm_t comm = prepared->info.comm;
  if (comm->localRanks <= 0 || comm->nRanks % comm->localRanks != 0) {
    return ncclInvalidArgument;
  }
  return runTwoShot(prepared);
}
