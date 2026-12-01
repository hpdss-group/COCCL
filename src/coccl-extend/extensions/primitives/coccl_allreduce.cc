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
  const size_t chunkCount = info.count / (size_t)info.comm->nRanks;
  const cocclCompressionScope scope = info.comm->nNodes == 1
      ? cocclCompressionScope::Intra
      : cocclCompressionScope::Default;
  const cocclPipelineStage stages[] = {
      cocclPipelineCompress(prepared->compressors.get(scope)),
      cocclPipelineAllGather(info.comm),
      cocclPipelineDecompressReduce((size_t)info.comm->nRanks),
  };
  const cocclPipelineSpec spec = {
      "allreduce-oneshot", info.sendbuff, info.recvbuff, chunkCount,
      (size_t)info.comm->nRanks, info.datatype, info.comm, info.stream, stages,
      (int)(sizeof(stages) / sizeof(stages[0])),
      cocclPipelineInPlaceSameBuffer,
      cocclPipelineInputContiguous};
  return cocclRunPipelineSerial(&spec);
}

ncclResult_t runTwoShot(const cocclPreparedCall* prepared) {
  const cocclInfo& info = prepared->info;
  const size_t chunkCount = info.count / (size_t)info.comm->nRanks;
  const cocclCompressionScope scope = info.comm->nNodes == 1
      ? cocclCompressionScope::Intra
      : cocclCompressionScope::Default;
  const cocclPipelineStage stages[] = {
      cocclPipelineCompress(prepared->compressors.get(scope)),
      cocclPipelineAllToAll(info.comm),
      cocclPipelineDecompReduceComp(
          (size_t)info.comm->nRanks, prepared->compressors.get(scope)),
      cocclPipelineAllGather(info.comm),
      cocclPipelineDecompress(),
  };
  const cocclPipelineSpec spec = {
      "allreduce-twoshot", info.sendbuff, info.recvbuff, chunkCount,
      (size_t)info.comm->nRanks, info.datatype, info.comm, info.stream, stages,
      (int)(sizeof(stages) / sizeof(stages[0])),
      cocclPipelineInPlaceSameBuffer,
      cocclPipelineInputContiguous};
  return cocclRunPipeline(&spec);
}

ncclResult_t runTripleShot(const cocclPreparedCall* prepared) {
  const cocclInfo& info = prepared->info;
  ncclComm_t comm = info.comm;
  cocclHierarchicalComms hierarchy;
  NCCLCHECK(cocclCommGetHierarchicalComms(comm, &hierarchy));

  const size_t chunkCount = info.count / (size_t)comm->nRanks;
  void* const finalCompressor =
      prepared->compressors.get(cocclCompressionScope::Default);
  cocclPipelineStage stages[kCocclPipelineExplicitStages];
  int stageCount = cocclBuildHierarchicalReduction(
      prepared, hierarchy.intraComm, hierarchy.interComm, finalCompressor,
      stages);
  // Gather phase. The hierarchical stack ships the already-reduced local chunk
  // 1:1 across the node boundary and then distributes the (own, remote) pair
  // inside each node -- the same stack that made the standalone AllGather
  // 1.44x native. The flat variant gathers over all nRanks peers at once, which
  // was 83% of this primitive's cross-node traffic. Set COCCL_AR_FLAT_AG=1 to
  // restore it for A/B.
  const char* flatAg = getenv("COCCL_AR_FLAT_AG");  // NOLINT
  const bool flatGather = finalCompressor == nullptr ||
      (flatAg != nullptr && flatAg[0] != '\0' && flatAg[0] != '0');
  if (flatGather) {
    stages[stageCount++] = cocclPipelineAllGather(comm);
  } else {
    stages[stageCount++] = cocclPipelineAllGather(hierarchy.interComm);
    stages[stageCount++] = cocclPipelineAllGather(hierarchy.intraComm);
  }
  if (finalCompressor != nullptr) {
    stages[stageCount++] = cocclPipelineDecompress();
  }
  cocclPipelineSpec spec = {
      "allreduce-tripleshot", info.sendbuff, info.recvbuff, chunkCount,
      (size_t)comm->nRanks, info.datatype, comm, info.stream, stages,
      stageCount,
      cocclPipelineInPlaceSameBuffer,
      cocclPipelineInputHierarchicalSwizzle};
  if (!flatGather) {
    spec.outputLayout = cocclPipelineOutputHierarchicalAllGather;
  }
  // Topology-derived layout: the arithmetic fallback assumes a node-major rank
  // mapping and silently misroutes a round-robin one.
  spec.inputChunkPosition = hierarchy.inputChunkPosition;
  spec.outputChunkOwner = hierarchy.outputChunkOwner;
  return cocclRunPipeline(&spec);
}

}  // namespace

ncclResult_t cocclExecuteAllReduce(const cocclPreparedCall* prepared) {
  const cocclInfo& info = prepared->info;
  if (info.count % (size_t)info.comm->nRanks != 0) {
    return ncclInvalidArgument;
  }
  if (prepared->algorithm == cocclAlgorithmAllReduceTripleShot &&
      (info.comm->localRanks <= 0 ||
       info.comm->nRanks % info.comm->localRanks != 0)) {
    return ncclInvalidArgument;
  }
  switch (prepared->algorithm) {
    case cocclAlgorithmAllReduceOneShot:
      return runOneShot(prepared);
    case cocclAlgorithmAllReduceTwoShot:
      return runTwoShot(prepared);
    case cocclAlgorithmAllReduceTripleShot:
      return runTripleShot(prepared);
    default:
      return ncclInternalError;
  }
}
