# submodules/ 归属说明

本目录是**外部源码的统一入口**。能用 git submodule 固定的一律走 submodule；
只有"上游不存在独立仓库"的改版（见下）继续 vendored。

首次检出（或换机器）后初始化：

```bash
git submodule update --init --recursive
```

`setup_env.sh` 会先执行同一条命令，再构建三个 CUDA 扩展。

## 清单

### git submodule

| 目录 | 上游 | 固定版本 | 用途 / 许可 |
|---|---|---|---|
| `SyncFix/` | [CherryRH/SyncFix](https://github.com/CherryRH/SyncFix)（`tobias-kirschstein/SyncFix` 的 fork） | `00a1990` | `repair` 阶段的修复图生成；`models/` 权重不入库，需本机放置 |
| `RealDenseFace/` | [LinzhouLi/RealDenseFace](https://github.com/LinzhouLi/RealDenseFace) | `7d855a2` | RDF 追踪（`rdf_dump.py` / `rdf_bridge.py` / `tracking/`）；MIT |
| `nersemble-data/` | [tobias-kirschstein/nersemble-data](https://github.com/tobias-kirschstein/nersemble-data) | `f3a2b53` | NeRSemble v2 **下载器**（不含数据）；Apache-2.0（pyproject）；数据使用受申请条款约束 |
| `nvdiffrast/` | [NVlabs/nvdiffrast](https://github.com/NVlabs/nvdiffrast) | `v0.4.0`（`253ac4f`） | UV 绑定 / 光栅化 / 面 id；NVIDIA NSCL |
| `fused-ssim/` | [rahul-goel/fused-ssim](https://github.com/rahul-goel/fused-ssim) | `a7c48d6`（`pyproject` 1.0.0） | 训练用 SSIM 扩展；MIT |

### vendored（无独立上游仓库，暂不改成 submodule）

| 目录 | 上游 | 取得途径 | 许可 | 本项目改动 |
|---|---|---|---|---|
| `diff-gaussian-rasterization/` | [graphdeco-inria/diff-gaussian-rasterization](https://github.com/graphdeco-inria/diff-gaussian-rasterization)（含 RGBAvatar 扩展） | RGBAvatar `submodules/diff-gaussian-rasterization`，commit `903653b` | 见 `LICENSE.md`（非商业研究） | `rasterizer_impl.h` 增加 `#include <cstdint>`（新编译器构建需要）；删 `build/`、`*.egg-info/`、`third_party/glm/{doc,test}/`、`manual.md` |

> 为什么它不是 submodule：RGBAvatar 的改版（`BatchGaussianRasterizer`、mesh binding、
> face TBN、线性混合等）**没有独立上游仓库**，只作为 RGBAvatar 仓库内的
> `submodules/diff-gaussian-rasterization/` 目录存在；git submodule 只能指向
> 仓库根，不能指向子目录。要标准化需要先发布一个独立的 fork 仓库。

## 构建

- `diff-gaussian-rasterization` / `nvdiffrast` / `fused-ssim` 由 `setup_env.sh`
  安装到 conda 环境（`pip install ... --no-build-isolation`）。
- `RealDenseFace` 用独立的 `realdenseface` 环境，按它自己的 `requirements.txt`
  与 CUDA 扩展说明部署；本项目只 import 它，不修改它。
- `nersemble-data` 用 `pip install -e submodules/nersemble-data` 安装下载命令，
  数据本身放在 `datasets/` 之外（见 `docs/DATA.md`）。

## 修改约定

对本目录任何文件的修改，必须在本文件的清单/差异表中登记。
未登记的修改视为违规。改 submodule 版本时，同一次提交更新本表。
