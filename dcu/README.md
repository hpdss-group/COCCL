# DCU 线：COCCL 压缩层 + RCCL 2.22.3 集成补丁

本目录属于 `coccl_dcu` 分支。分支内容：

```
src/coccl-extend/         COCCL 压缩/管线/调优层（L2，DCU 版）
dcu/rccl-hooks.patch      RCCL 2.22.3 侧集成补丁（L1：钩子、构建、graph 修复）
dcu/prepare.sh            把 L1 + L2 组装进一份 RCCL 源码树
dcu/configs/2n8r.toml     验证过的 2n8r 部署配置（参考）
dcu/rccl-fork/            预留位置：把 RCCL 源码放在这里（不入库）
```

RCCL 核心本身（L0）不在本分支里：它由 AMD RCCL + 海光 DTK 补丁组成，
基线是 `custom-rccl` 仓库的 `r-coccl-2.22.3`（commit `75036cd`）。

## 准备 + 编译

```bash
# 1) 取一份 RCCL 2.22.3 源码，放到预留位置（或任意目录）
#    SourceFind 内部 Git（不在 GitHub）：OpenDAS/custom-rccl，分支 r-coccl-2.22.3
git clone http://developer.sourcefind.cn/codes/OpenDAS/custom-rccl.git \
    -b r-coccl-2.22.3 dcu/rccl-fork
#    也可以复制一份现成的 RCCL 2.22.3 源码树到 dcu/rccl-fork

# 2) 组装：打 L1 补丁 + 放入 L2 层
./dcu/prepare.sh

# 3) 编译
cd dcu/rccl-fork
make new            # build-extend/librccl.so.1.0 + coccl_plugins/
make dietgpu DIETGPU_SRC_ROOT=/path/to/hip-ported-dietgpu   # 可选
```

`prepare.sh` 也可以接受任意路径：`./dcu/prepare.sh /path/to/rccl-2.22.3`。

## 产物与使用

| 路径（相对 `dcu/rccl-fork`） | 内容 |
| --- | --- |
| `build-extend/librccl.so.1.0` | 带 COCCL 钩子的 librccl |
| `build-extend/coccl_plugins/libraw.so`、`libp2p.so`、`libsdp4bit.so` | 树内压缩器 |
| `build-extend/obj/coccl-extend/compressor_plugin/libcompress/libdietgpu.so` | dietgpu（需外部 HIP 版 codec 源码） |

```bash
COCCL_ENABLE=1 \
COCCL_CONFIG_FILE=$PWD/dcu/configs/2n8r.toml \
LD_LIBRARY_PATH=$PWD/dcu/rccl-fork/build-extend:$LD_LIBRARY_PATH \
./your_mpi_app
```

`dcu/configs/2n8r.toml` 默认按“配置目录相对路径”指向
`../rccl-fork/build-extend/coccl_plugins`；dietgpu 的 `.so` 需要先拷进该
目录。`COCCL_ENABLE=0` 时完全走原生、逐位一致。

## 注意

- 补丁只覆盖 `make new` / `make off` 需要的改动；**旧 Haiguang 层
  `src/misc/coccl` 不在本分支**，`make legacy` 不可用。
- 分支基于 COCCL `upgrade/nccl-2.27`（`1d674f6`），把 `src/coccl-extend`
  替换为 DCU 版；与 2.27 的偏差、帧元数据修复和性能数据见仓库根目录
  `COCCL-DCU.md`。
- 如果只想直接构建、不做组装，用 `custom-rccl` 仓库的 `coccl_dcu` 分支
  （完整 RCCL 树，已包含 L1+L2）。
