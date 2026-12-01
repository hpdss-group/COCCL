#ifndef COCCL_CONFIG_H_
#define COCCL_CONFIG_H_

#include <stddef.h>
#include <stdint.h>

#include <array>
#include <map>
#include <string>
#include <vector>

#include "runtime/coccl_operation.h"

enum class cocclRuntimeMode {
  Normal,
  Training,
};

enum class cocclDataParallelStrategy {
  Ddp,
  Sdp,
  Fsdp,
};

enum class cocclReduceScatterAlgorithmPolicy {
  Auto,
  OneShot,
  TwoShot,
};

enum class cocclAllGatherAlgorithmPolicy {
  Auto,
  OneShot,
  TwoShot,
};

enum class cocclAllReduceAlgorithmPolicy {
  Auto,
  OneShot,
  TwoShot,
  TripleShot,
};

using cocclConfigValues = std::map<std::string, std::string>;

struct cocclCompressorScopeEntry {
  bool configured = false;
  bool enabled = false;
  std::string name;
  cocclConfigValues values;
};

struct cocclPrimitivePolicy {
  std::array<cocclCompressorScopeEntry,
             static_cast<size_t>(cocclCompressionScope::Count)> scopes;
  size_t thresholdBytes = 8ULL * 1024 * 1024;
};

struct cocclEffectiveCompressorScope {
  const cocclCompressorScopeEntry* entry = nullptr;
  cocclCompressionScope source = cocclCompressionScope::Default;

  bool enabled() const { return entry != nullptr && entry->enabled; }
};

const cocclCompressorScopeEntry& cocclConfiguredCompressorScope(
    const cocclPrimitivePolicy& policy, cocclCompressionScope scope);
cocclEffectiveCompressorScope cocclEffectiveCompressorScopeFor(
    const cocclPrimitivePolicy& policy, cocclCompressionScope scope);

struct cocclCollectivePolicies {
  cocclPrimitivePolicy allGather;
  cocclPrimitivePolicy reduceScatter;
  cocclPrimitivePolicy allReduce;
};

struct cocclNormalPolicies : cocclCollectivePolicies {
  cocclPrimitivePolicy allToAll;
  // Normal mode deliberately uses one policy in both P2P directions.
  cocclPrimitivePolicy sendRecv;
};

struct cocclTrainingPolicies {
  cocclCollectivePolicies dataParallel;
  cocclCollectivePolicies tensorParallel;
  cocclPrimitivePolicy pipelineSendRecvForward;
  cocclPrimitivePolicy pipelineSendRecvBackward;
};

struct cocclRuntimeConfig {
  cocclRuntimeMode mode = cocclRuntimeMode::Normal;
  size_t compressionThresholdBytes = 8ULL * 1024 * 1024;
};

struct cocclPluginCatalog {
  std::vector<std::string> compressors;
  std::string libraryPath;
};

struct cocclPipelineConfig {
  int depth = 1;
  // `pipeline.depth = "auto"` lets the pipeline autotuner pick a slice size
  // and depth for multi-node pipelines (M4).
  bool autoDepth = false;
  // SendRecv batching: pipeline plan/metadata/payload waves shared by the
  // messages of one ncclGroup. Off by default; the legacy per-call path stays
  // the default until the A/B shows a win.
  bool batchEnabled = false;
};

enum class cocclBufferBackend {
  Legacy,
  Vmm,
  Auto,
  // VMM mappings without completion-aware reclaim: once a block is mapped it
  // stays mapped until the communicator is destroyed. This is the 2.22.3
  // behaviour and the fast path when the working set fits the VA cap; it is a
  // fourth level of the backend switch, not a separate allocator.
  Eager,
};

struct cocclBufferConfig {
  cocclBufferBackend backend = cocclBufferBackend::Legacy;
  size_t poolLimitBytes = 0;
  size_t legacyBlockBytes = 0;
  // Capacity alignment / minimum block size for the VMM backend.
  size_t physicalChunkBytes = 8ULL * 1024 * 1024;
  // Batch size of a single hipMemCreate+hipMemMap in the lazy VMM mapping
  // path. Independent of physicalChunkBytes: a 1 MiB request still only maps
  // one batch, it does not inflate the block capacity.
  size_t mapChunkBytes = 64ULL * 1024 * 1024;
  // Completion-aware reclaim watermarks (VMM only). When the pool's mapped
  // bytes exceed `retentionHighBytes`, fully free mappings are released back
  // to the driver until `retentionTargetBytes` remains. Both zero = release
  // everything that is free.
  size_t retentionHighBytes = 0;
  size_t retentionTargetBytes = 0;
};

struct cocclAutotuneConfig {
  bool enabled = true;
  size_t profileMinBytes = 256ULL * 1024;
  size_t profileMaxBytes = 8ULL * 1024 * 1024 * 1024;
  int warmup = 3;
  int iterations = 10;
  cocclAllGatherAlgorithmPolicy allGatherAlgorithm =
      cocclAllGatherAlgorithmPolicy::Auto;
  cocclReduceScatterAlgorithmPolicy reduceScatterAlgorithm =
      cocclReduceScatterAlgorithmPolicy::Auto;
  cocclAllReduceAlgorithmPolicy allReduceAlgorithm =
      cocclAllReduceAlgorithmPolicy::Auto;
};

struct cocclTrainingConfig {
  int observationIterations = 5;
  int dataParallelSize = 1;
  int tensorParallelSize = 1;
  int pipelineParallelSize = 1;
  cocclDataParallelStrategy dataParallelStrategy =
      cocclDataParallelStrategy::Sdp;
  bool sequenceParallel = false;
};

struct cocclConfig {
  cocclRuntimeConfig runtime;
  cocclPluginCatalog plugins;
  cocclPipelineConfig pipeline;
  cocclBufferConfig buffer;
  cocclAutotuneConfig autotune;
  cocclTrainingConfig training;
  cocclNormalPolicies normal;
  cocclTrainingPolicies trainingPolicies;
};

constexpr int kCocclMinPipelineDepth = 1;
constexpr int kCocclMaxPipelineDepth = 16;

enum class cocclConfigPolicyId {
  NormalAllGather,
  NormalReduceScatter,
  NormalAllReduce,
  NormalAllToAll,
  NormalSendRecv,
  TrainingDpAllGather,
  TrainingDpReduceScatter,
  TrainingDpAllReduce,
  TrainingTpAllGather,
  TrainingTpReduceScatter,
  TrainingTpAllReduce,
  TrainingPpSendRecvForward,
  TrainingPpSendRecvBackward,
  Count,
};

enum class cocclPolicyScope {
  Normal,
  DataParallel,
  TensorParallel,
  PipelineParallel,
};

constexpr size_t kCocclConfigPolicyCount =
    static_cast<size_t>(cocclConfigPolicyId::Count);

struct cocclConfigPolicyView {
  cocclConfigPolicyId id;
  const char* path;
  cocclRuntimeMode mode;
  cocclPolicyScope scope;
  cocclPolicyKey key;
  const cocclPrimitivePolicy* policy;
};

using cocclConfigPolicyList =
    std::array<cocclConfigPolicyView, kCocclConfigPolicyCount>;

// Pure configuration helpers shared by the runtime and the standalone
// checker. They do not read environment variables or emit NCCL logs.
bool cocclLoadConfigFile(const std::string& path, cocclConfig* config,
                         std::string* error);
cocclConfigPolicyList cocclEnumeratePolicies(const cocclConfig& config);

// These are the only functions allowed to read COCCL_ENABLE and
// COCCL_CONFIG_FILE. Initialization is process-local, thread-safe, and runs at
// most once. Invalid configuration permanently disables COCCL for the process.
bool cocclConfigInitialize();
// Requires a successful cocclConfigInitialize(). The returned process config
// is immutable and remains valid until process exit.
const cocclConfig& cocclGetConfig();

#endif
