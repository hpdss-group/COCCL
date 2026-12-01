# COCCL on RCCL 2.22.3 (DCU)

本分支（`coccl_dcu`）是 COCCL 的 DCU 线：把压缩集合通信层移植到
**RCCL 2.22.3 + HIP**（海光 DCU / gfx936）。基于 COCCL 上游
`origin/upgrade/nccl-2.27`（`1d674f6`），把 `src/coccl-extend/` 替换为
DCU 版；RCCL 侧的集成补丁与组装方法在 `dcu/`，见
[dcu/README.md](dcu/README.md)。

> 本仓库是 NCCL/COCCL 代码库，**不能单独编译**：它只提供 L2 压缩层 +
> L1 集成补丁，构建前需要一份 RCCL 2.22.3 源码树。若只想直接构建，用
> `custom-rccl` 仓库的 `coccl_dcu` 分支（完整树）。

## 1. 范围

| 项 | 内容 |
| --- | --- |
| 后端核心 | **RCCL 2.22.3 原样**，不移植 2.27 的 NCCL 核心 |
| 移植层 | `src/coccl-extend/`（runtime、pipeline、compression、memory、tuning、training assist） |
| 钩子 | `dcu/rccl-hooks.patch`：`src/collectives.cc`、`src/group.cc`、`src/init.cc` 等（`COCCL_IMPL_EXTEND` 门控） |
| 插件 | `raw`（直通对照）、`p2p`（framed 直通）、`sdp4bit`（无损/有损实验）、`dietgpu`（浮点无损，交付默认） |
| 构建系统 | RCCL 树内顶层 `Makefile` + `build-extend/`，见 §2 |

不要拿 COCCL `main`（2.31.2）做 diff：形态不同（NCCL 核心版本都不一样）。

## 2. 构建（在组装后的 RCCL 源码树中）

```bash
# 先在 dcu/ 组装：见 dcu/README.md
cd dcu/rccl-fork
make new        # build-extend/：librccl + coccl 运行时 + raw/p2p/sdp4bit 插件（默认）
make rccl       # 只编 librccl
make plugin     # 只重编选中模式的插件
make dietgpu    # 只编 dietgpu 插件（外部 DIETGPU_SRC_ROOT 构建）
make off        # 无 COCCL 的对照库（本分支不包含旧 Haiguang 层，无 make legacy）
```

- 默认只编本机架构（`gfx936`），`GPU_TARGETS=`/`ARCH=` 可改。
- 增量构建会刷新 `build-extend/hipify/src/` 下的改动文件，改完源码直接
  `make rccl` 即可。
- 产物：
  | 路径 | 内容 |
  | --- | --- |
  | `build-extend/librccl.so.1.0` | 带 COCCL 层的 librccl |
  | `build-extend/coccl_plugins/libraw.so`、`libp2p.so`、`libsdp4bit.so` | 树内压缩器 |
  | `build-extend/obj/coccl-extend/compressor_plugin/libcompress/libdietgpu.so` | dietgpu 压缩器 |
- 使用 dietgpu 时把它拷到 `coccl_plugins/`，或让 TOML 的
  `[compressor_plugins] library_path` 指向它的目录。
- 多节点使用时**必须把同一份 librccl 和插件部署到所有节点**并校验 md5；
  远端 rank 回落到 `/opt/dtk` 的 vendor librccl 时行为与本地不一致。

## 3. 配置与运行

TOML 配置（2n8r 参考配置见 `dcu/configs/2n8r.toml`）：

- `[pipeline]`：`depth`（默认 1）、`batch_enabled`（默认关）。
- `[normal.<op>]`：`algorithm`（`auto`/`twoshot`/`tripleshot`…）、
  `threshold_bytes`（低于此值走原生）、`compressor`（`dietgpu`/`p2p`/`raw`）。
- `[normal.<op>.intra]` / `.inter`：分层 scope 的压缩器选择。
- `[autotune]`：默认 `enabled=false`；本平台 profiler 拟合不出压缩器模型，
  开启也只会在 shot 间选择。

关键环境变量（跨节点必须一致）：

| 变量 | 值 | 说明 |
| --- | --- | --- |
| `COCCL_ENABLE` | `1`/`0` | 总开关；`0` 与原生逐位一致 |
| `COCCL_CONFIG_FILE` | 路径 | TOML 配置（`COCCL_ENABLE=1` 时必需，否则 COCCL 关闭） |
| `COCCL_BUFFER_BACKEND` | `legacy` | 交付配置用 legacy（VMM 见 §6） |
| `NCCL_NCHANNELS_PER_PEER` | 如 `8` | **两端必须相同**，否则 bootstrap 截断 |
| `NCCL_IB_HCA` / `NCCL_SOCKET_IFNAME` | `mlx5_0,mlx5_1` / `ibs88` | 本集群 2n8r 配置 |
| `NCCL_DMABUF_ENABLE` | `0` | 本平台需要 |

诊断（非探针，编译进库，默认关闭）：
`COCCL_PIPELINE_TRACE=1`、`COCCL_STAGE_GPU_TIME=1`、`COCCL_PIPELINE_PLAN=1`。

最小运行示例（假设已按 `dcu/README.md` 组装并编译）：

```bash
COCCL_ENABLE=1 \
COCCL_CONFIG_FILE=$PWD/configs/2n8r.toml \
LD_LIBRARY_PATH=$PWD/rccl-fork/build-extend:$LD_LIBRARY_PATH \
./your_mpi_app
```

插件由 TOML 的 `[compressor_plugins]` 决定：
`compressors = ["dietgpu", ...]` 是插件名列表，`library_path` 是目录，
库文件名为 `lib<name>.so`（因此 dietgpu 的 .so 要放在该目录下）。
`COCCL_ENABLE=0` 时全部走原生，逐位一致。

## 4. 与 2.27 的主要偏差

完整清单历史上在 `ALIGN-2.27-DEVIATIONS.md`（已移出本分支，存于测试仓库
`repo-docs-archive/`）。要点：

1. **Symmetric 注册**：2.22.3 无 window API，回落到 `ncclCommRegister`
   （打一条 INFO），保留 `COCCL_HAVE_WINDOW` 分支待未来打开。
2. **PAT 算法**：2.22.3 没有，autotune 候选只留 RING/NVLS/COLLNET_DIRECT。
3. **VMM**：平台限制见 §6；VMM 内存**绝不**交给 `ncclCommRegister`；
   回收按整块 all-or-nothing 实现。
4. **batch / depth / autotune 默认关**：实测无收益或倒退（batch 1.7–1.9×
   慢），只作为显式配置保留。
5. **训练迭代检测**：保留本线 classifier（判定行为与旧版一致），不引入
   2.27 的新检测器。
6. **dietgpu 插件**：不 vendor 源码，外部路径构建；本地浮点编解码
   （64-lane warp）。
7. **插件 ABI 9**：保留 HIP 别名块，pipeline 插件校验完整结构体大小。

## 5. 帧元数据槽别名缺陷（2026-12-01 修复）

**现象**：同配置下 RS 偶发 16 B 数据损坏、AR 在 ≥256 MiB 偶发
`pipeline stage 1 (AllToAll) failed result 5`，最终导致挂起。

**根因**：framed temp 的 frame-metadata 接收槽放在 arena slice 末尾
（`offset = registeredSliceBytes - alignedBytes`，顶对齐），与另一个
temp（RS 输出 / compress 输入）的最后一个 16 B 单元重叠；元数据 A2A 用
`ncclAllToAll` 写该槽时污染下一次 compress 输入。上游 COCCL 2.27 的
plan/stage 代码是同一布局，因此这是上游就存在的隐患，不是 M1–M7 移植引入。

**修复**：

- `relocateFrameMetadata()`：所有 arena framed temp 的元数据统一搬到
  temp 窗口之后的独立 slab（`frameMetadataSliceOffset`），每个 framed
  temp 每 slice 多 256 B；`stageOutput()` 从这里取指针。
- `exchangeFrameMetadataAllToAll()`：不再用 `ncclAllToAll`（RCCL 对
  同 rank 不同 buffer 的 self 对不做 in-place 特判）；改为自块本地 D2D
  memcpy + 只对真实 peer 收发。

**验证**：RS level-13 520/520 decode `diffBytes=0`；AR 2640 次 decode
干净；`p0_edge` 精确整数 oracle PASS。

> 调试期使用的 `COCCL_EXCHANGE_AUDIT` 探针代码**已全部从本分支移除**，
> 交付树中不存在该环境变量相关代码。

## 6. 性能与验收（2n8r，恢复压缩阈值后）

同窗口 native / deploy 比值（min_us，恢复后的交付配置）：

| 原语 | 尺寸（每 rank 字节，RS 为 recvcount） | 加速比 |
| --- | --- | --- |
| AllGather | 64 / 128 / 256 / 512 MiB | 1.074 / 1.222 / 1.270 / 1.298 |
| AllToAll | 256 / 512 MiB | 1.123 / 1.133 |
| ReduceScatter | 128 / 256 MiB | 1.152 / 1.175 |
| AllReduce | 256 / 512 MiB | 1.151 / 1.137 |

- 正确性：恢复配置下 RS/AR 各点 `Correct: YES`（40/40 运行）；
  2n4r/1n4r 全部走原生（无收益）。
- 结论：只在 **2n8r** 启用压缩（AG/A2A/RS 用 dietgpu，AR 用 p2p），
  2n4r / 1n4r 配置保持原生。
- 训练场景：1b TP1×DP8 上 dietgpu −3~4%；8B TP2×DP4 上 dietgpu 因梯度
  缓冲翻倍 OOM，不建议。
- 记录（外部测试仓库）：`/root/p0-tests/results/m6-20261130/RESULTS-M6.md`
  及 `final-perf/`。

## 7. 已知限制

| 项 | 限制 |
| --- | --- |
| VMM | `hipMemAddressReserve` 每进程 2 GiB；整块映射 all-or-nothing；`ncclCommRegister` 不能用于 VMM；`hipMemset` 对 VMM 报 EINVAL |
| VMM 收益 | 2026-11-30 验收：VMM 路径 34–54% 慢于 legacy，eager 模式省不了内存，两者都不满足验收 |
| autotune | profiler 拟合不出 dietgpu/p2p 成本模型，默认关闭 |
| 规模 | 只在 2n8r 验证过收益；跨节点环境变量必须两端一致 |
