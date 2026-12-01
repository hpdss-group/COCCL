#ifndef COCCL_PIPELINE_LAYOUT_H_
#define COCCL_PIPELINE_LAYOUT_H_

#include <stddef.h>

#include "core/pipeline/coccl_pipeline.h"
#include "nccl.h"

// Packs one slice from rank-major pitched chunks into one contiguous edge.
// chunkPosition, when non-null, is a device-readable table giving the
// destination slot of each source chunk (the topology-derived layout). It
// overrides the (sourceChunk % ranksPerNode) * nNodes + sourceChunk /
// ranksPerNode arithmetic, which is only correct for a node-major rank mapping.
ncclResult_t cocclLaunchPackSlice(const void* source,
                                  size_t sourcePitchBytes, void* destination,
                                  size_t sliceBytes, size_t chunkCount,
                                  cocclPipelineInputLayout inputLayout,
                                  int nNodes, int ranksPerNode,
                                  const int* chunkPosition,
                                  cudaStream_t stream);

// Scatters one contiguous edge back into the same slice of each rank chunk.
// chunkOwner, when non-null, is a device-readable table giving, for each
// source slot, the chunk it must be scattered to (same caveat as above).
ncclResult_t cocclLaunchUnpackSlice(const void* source, void* destination,
                                    size_t destinationPitchBytes,
                                    size_t sliceBytes, size_t chunkCount,
                                    cocclPipelineOutputLayout outputLayout,
                                    int nNodes, int ranksPerNode,
                                    const int* chunkOwner,
                                    cudaStream_t stream);

#endif
