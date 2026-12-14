# 重新设计 v2：一个 avatar = 一条阶段链 + 一个自洽目录

状态：**P1 已实现**（`init` + `fit` 打通；`repair/extend/hotfix` 待接入）。
实现口径以 [`docs/AVATAR.md`](../docs/AVATAR.md) 为准；本文件是决策与取舍的存档。

相对 v1 的变化（按 2026-12-13 的决策）：

- 同名重训**自动加序号**（`avatar` → `avatar-2`），不覆盖、不询问；
- **缓存放进 avatar 目录**（接受重复，换管理自由度）；
- 取消"固定 preset"：配置 = **表单 schema + 实例值 + 阶段链**；`rgb`/`base` 不再是
  独立训练线，而是阶段链里"配置最简单/只训练到某阶段"的产物；
- 不保留 5 个 `.sh` 别名，只留一个入口；
- 汇总报告沿用现有 `report/` 目录（不新增 `reports/`）；
- `profile.yaml` 只读；
- 落地顺序：**先组装现有部分、跑通目录、定死每个文件的作用**，再谈优化。

---

## 0. 一句话

一个 avatar 目录 = **一条可配置的阶段链** + **一次训练的全部产物**：
`profile.yaml`（只读契约）说明"它是什么、怎么来的、每一步用了什么参数"，`model/`
是可执行部分，其余是证据与缓存。**目录之外不再产生任何属于它的文件。**

```text
dataset + config(instance) + code
        │
        │  avatar train --config configs/instances/avatar.yaml
        ▼
avatars/<subject>/<name>/
    profile.yaml      ← 契约（阶段链 + 每阶段 resolved 参数 + 溯源 + 摘要）
    model/            ← 可执行（拷这个就能渲染）
    stages/<NN>-<stage>/{model.ply, structure.yaml, history.json}
    data/             ← 本 avatar 的派生缓存（可删、带指纹）
    eval/<run>/       ← 评测证据
    provenance/       ← 指纹与校验和
```

---

## 1. 为什么"阶段链"而不是"preset"

现在的 5 条线是**沿时间堆出来的**：`rgb` 是最早的参照，`base` 在它上面加
spill/alpha，`avatar` 再加修复图，`unified`/`growth` 再改拓扑。它们的真实差异只有
四件事：**初始化结构、损失集、数据口径（mask/修复图）、拓扑**。

所以把"线"改成"链"：

| 阶段 | 做什么 | 等价于现在的 | 是否必需 |
|---|---|---|---|
| `init` | 建参数与绑定（UV 初始化 / 从父 avatar 的某阶段分叉） | `init_uv` + `merge_layers` | 是 |
| `fit` | 全图、各向同性、L1+SSIM，把外观先拟合出来 | `rgb` | 可选（"配置最简单时自然出现"） |
| `refine` | surface 口径 + spill/alpha + 几何正则 | `base` | 可选 |
| `repair` | 合成修复图混采 + 盘状初始化 + 低 lr | `avatar` | 可选 |
| `extend` | 拓扑扩展（静态躯干 / 自由肩壳） | `unified` / `growth` | 可选 |

四个直接收益：

1. **"只训到 base"变成配置**：`stages: [init, fit, refine]` 就是一个 base 级 avatar，
   不再需要单独的入口与模型类型。
2. **"base 与 avatar 差多少"变成可回答的问题**：同一条链的两个阶段各自留
   `stages/<NN>/model.ply` 与 `eval/`，比较是同目录内的操作。
3. **阶段可续训/可分叉**：`avatar train --from avatars/u1/base-v1 --at refine` 从
   别人（或自己）的某阶段继续，`profile.lineage` 记录来源。
4. **不再需要 preset 名单**：新增变体 = 在实例 yaml 里加一个阶段/改一组值，代码不动。

---

## 2. 配置：表单 schema + 实例值 + 阶段链

你说"按表单设计、后续做工作台前端顺理成章"，这与仓库里已有的
`app/settings.py::FIELDS`（字段表：kind/min/max/choices/group/help）是同一个东西。
新设计把它提升为**唯一配置 schema**：

```text
schema（代码，字段表）      ── 生成表单 / 校验 / 文档
   ↑
instance.yaml（值，一份）   ── 不含默认值，只写与 schema 默认不同的项
   ↑
stages: [{name, overrides}] ── 每个阶段只覆盖自己关心的字段
```

- **一份实例**描述一个 avatar 的训练：`stages` 是有序列表，每项给
  `name + overrides`（任意 schema 字段）＋ `init`（`uv` 或 `from: <avatar>:<stage>`）
  ＋ `data`（mask 口径、是否用修复图）。
- `rgb`/`base`/`avatar` 等旧概念退化为**示例实例**：`configs/instances/*.yaml`，
  一份文件就是一条链，不是代码分支。
- 解析顺序：schema 默认 → instance → stage overrides → CLI。
  **profile 只存解析后的结果**（每阶段一份），复现不重放优先级。

示例（`configs/instances/avatar.yaml`）：

```yaml
schema: instance/1
dataset: user1
structure: {tex_size: 512, num_basis_in: 129, num_basis_blend: 20}
stages:
  - name: fit
    steps: 6500
    overrides:
      init: {isotropic: true}
      mask: {kind: full}
      loss: {ssim: 0.1, spill: 0, alpha: 0, repairs: false}
  - name: refine
    steps: 6500
    overrides:
      mask: {kind: surface}
      loss: {spill: 0.05, alpha: 0.2}
      geometry: {skin_offset_mm: 12, uv_diffuse: 1.0}
  - name: repair
    steps: 5500
    init: {from: uv, disc: true}
    overrides:
      mask: {kind: surface}
      repairs: {enabled: true, per_batch: 2, schedule: ratio}
      lr: {xyz: 2.0e-4}
```

`rgb` 就是只留 `fit`；`base` 是 `[fit, refine]`；`avatar` 是 `[fit, refine, repair]`；
`unified` 再加 `extend: {topology: composite}`。

---

## 3. 目录与每个文件的作用

```text
avatars/user1/avatar-v1/
├── profile.yaml                    # 【契约】只读；身份/阶段链/resolved 参数/溯源/摘要
├── model/                          # 【可执行】只拷本目录 + profile 即可渲染
│   ├── model.ply                  #   高斯（沿用自描述 PLY）
│   ├── structure.yaml              #   结构（与 PLY 内嵌值交叉校验）
│   ├── static_mesh.npz             #   拓扑（composite/shell 才有）
│   ├── roots.npz                   #   root-follow + torso-MLP 状态（合并现有两个 sidecar）
│   └── runtime.json                #   驱动布局(D/K 切片)、输入约定、默认背景/相机
├── stages/                         # 【过程】每个阶段自己的产物与曲线
│   └── 03-repair/
│       ├── model.ply               #   该阶段输出（下一阶段的 init）
│       ├── structure.yaml          #   该阶段的结构
│       └── history.json            #   逐验证指标（替代现在 report.json 里的过程部分）
├── data/                           # 【缓存】可删、带指纹、自动重建
│   ├── surface_masks.npz
│   ├── repairs/                    #   views/refs/repairs/manifest.json
│   └── images.npy
├── eval/                           # 【证据】一次评测一个子目录，只追加
│   └── 2026-12-13T00-30_stratified200/
│       ├── report.json             #   指标 + 口径 + provenance
│       ├── images/                 #   渲染图
│       └── showcase.png / showcase_head_turn.png
└── provenance/                     # 【溯源】不可删，`avatar verify` 读它
    ├── dataset.json                #   数据集指纹（引用 datasets/<name>，不复制图像）
    ├── inputs.json                 #   修复图/初始化来源（digest、base 模型、角度）
    ├── code.json                   #   git commit/dirty + 依赖版本
    └── CHECKSUMS.sha256            #   目录清单
```

| 文件 | 作用 | 生产者 | 消费者 | 可删 |
|---|---|---|---|---|
| `profile.yaml` | 唯一契约 | train/import | 全部命令、GUI、eval | 否 |
| `model/model.ply` | 高斯参数 | 选中阶段的 train | `Avatar.load` | 否 |
| `model/structure.yaml` | 结构（tex/D/K/MLP） | init/train | `Avatar.load` | 否 |
| `model/static_mesh.npz` | 复合拓扑 | `extend` | `Avatar.load` | 否 |
| `model/roots.npz` | root-follow/torso MLP | `extend` | `Avatar.load` | 否 |
| `model/runtime.json` | 运行时约定 | train | GUI/tracking/export | 否 |
| `stages/<NN>/model.ply` | 阶段产物 | 该阶段 | 下一阶段 init／对比 | 是（`--keep-stages=final`） |
| `stages/<NN>/history.json` | 训练曲线 | 该阶段 | 人、报告 | 否（几 KB） |
| `data/*` | 派生缓存 | build/repairs | train/eval | 是（指纹校验后重建） |
| `eval/<run>/*` | 评测证据 | eval | 报告、对比 | 否（可归档） |
| `provenance/*` | 溯源与校验 | 各命令 | `verify` | 否 |

**datasets 不复制进 avatar**：`provenance/dataset.json` 只记指纹与路径，`data/`
只放派生缓存。拷到另一台机器时需要先有同指纹的数据集（或 `export --include-dataset`）。

---

## 4. 生命周期与命令

只有一个入口：`./avatar <verb>`（wrapper 负责 `conda run`，不保留 5 个 `.sh`）。

```bash
./avatar init   --dataset user1 --from-video videos/u1.mp4        # 或复用已有数据集
./avatar train  --config configs/instances/avatar.yaml --name avatar
./avatar train  --config ... --from avatars/u1/base-v1 --at refine # 从某阶段分叉
./avatar eval   --avatar avatars/u1/avatar-v1 [--stage 03-repair] [--frames 200]
./avatar ls     [--subject user1]                                 # 一行一个 avatar
./avatar verify avatars/u1/avatar-v1                              # 不变量检查
./avatar gc     avatars/u1/avatar-v1 --keep-stages final --drop-cache
./avatar export avatars/u1/avatar-v1 --out dist/u1-avatar-v1      # 最小可分发
./avatar serve  avatars/u1/avatar-v1                              # GUI/实时
./avatar report --avatars avatars/u1/* --out report/2026-12-13-matrix.md
```

命名冲突：`--name avatar` 已存在时自动 `avatar-2`、`avatar-3`…；
`profile.identity.dir` 记录最终目录名。

---

## 5. 不变量（由 `avatar verify` 检查，不靠人记）

| # | 不变量 | 现状违反点 |
|---|---|---|
| I1 | 只拷 `profile.yaml` + `model/` 就能渲染 | 现在还要 models 目录里的 config/mask |
| I2 | 目录里没有 `profile` 未登记的文件 | 现在 tmp/、output/ 到处孤儿 |
| I3 | 运行期不读 `configs/` | GUI 现在读全局配置 |
| I4 | 一条命令只写它被给定的 avatar 目录 | 现在训练写三处 |
| I5 | `data/` 可删且能自动重建 | 指纹已就绪，位置未收口 |
| I6 | 新增变体只改实例 yaml，不改代码 | 现在加变体动入口/settings/编排 |
| I7 | 评测挂在 avatar 上，汇总只引用 | 现在评测目录与模型无硬链接 |
| I8 | 同名自动加序号，不覆盖 | 现在静默覆盖 |
| I9 | `profile.yaml` 只读 | — |

---

## 6. P0：先把已有的部分组装起来（不重训）

目标：**用现有模型验证目录布局与加载契约**，这一步不训练、不改算法。

| 步骤 | 内容 | 验收 |
|---|---|---|
| P0-a | `avatar/` 包：`profile`（读写/校验）、`bundle`（布局/路径）、`Avatar.load` | 单元测试：构造→写→读→load 往返；未知 schema 报错 |
| P0-b | `./avatar import models/user1/avatar --name avatar-v1`：把现有模型目录组装成 bundle（model/ + profile + provenance + 把 report.json 转成 stages/01-*/history.json） | `avatar verify` 通过；`Avatar.load` 渲染首帧与现有 `render_test` 同帧同 PSNR |
| P0-c | `./avatar eval`：复用现有 `render_test`，输出写进 `<bundle>/eval/<run>/` | 报告与现有 `output/render_test` 逐键一致 |
| P0-d | `./avatar ls` / `verify` / `gc` | 三个命令的单元测试 + 在 user1 的 5 个历史模型上跑通 |
| P0-e | 文档：文件作用表（本文件第 3 节）+ `docs/DESIGN.md` 定稿 | 每个文件都有"作用/生产者/消费者/可删"四列 |

P0 之后才做 P1（阶段链训练直接写入 bundle）、P2（配置 schema 统一 + 表单）、
P3（GUI/tracking 改读 bundle）、P4（删除 `models/`、`output/train`、`tmp/…_init`）。

**P0 的取舍**：`import` 不重训，所以能立刻验证"目录是否自洽、加载是否只依赖
profile+model"，而且现有 5 个历史模型正好覆盖 head / composite 两种拓扑。

---

## 7. 还需要你确认的四点

1. **阶段命名**：`fit / refine / repair / extend` 这组名字可以吗？（对应现在的
   rgb / base / avatar / unified·growth；如果你更想要 `stage-1..N` 纯序号也行，
   但名字会丢语义。）
2. **跨 avatar 分叉**：允许 `--from avatars/u1/base-v1 --at refine` 吗？我建议允许
   并记进 `profile.lineage`（这正好回答"base 和 avatar 差多少"）。
3. **评测粒度**：`avatar eval` 默认评最终模型，是否也允许 `--stage 02-refine`
   单独评（用于阶段对比）？我建议允许。
4. **入口形态**：仓库根放一个 `./avatar` wrapper（conda run + 子命令）是否可接受？
   它是唯一的 shell 入口，不再有 `train_*.sh`。

---

## 10. P1 落地记录（2026-12-13）

**目录改成多模型**（一条 `model/` 单例不够用：fit/repair/hotfix 各自是一份可替换的
头层，extend 是组装件）：

```text
avatars/user1/fit-base/
├── profile.yaml          # models: [fit@01, fit@02]  selected: fit@02
├── models/fit@01|fit@02/ # 各自 model.ply/config.yaml/mask.json/runtime.json
├── stages/01-init/       # UV 绑定（不可渲染，fit 的起点）
├── stages/02-fit-01|02/  # 训练过程 + history.json
└── eval/fit@01|@02/...   # 每个模型自己的评测
```

**验收（同一批 60 帧、同 mask 口径）**：

| 变体 | 新（`avatar train --stage fit`） | 旧（`models/user1/*`） |
|---|---|---|
| base 口径（surface） | 28.96 dB / SSIM 0.9039 | 26.75 dB / 0.8768 |
| rgb 口径（full） | 23.07 dB / 0.7571 | 21.66 dB / 0.7211 |

新的更高是预期的：新口径**训练用全量帧**，而旧模型只用了前 70%。这组数字证明的是
"同一条 fit 路径 + 不同实例配置能产出两种变体"，不是"新算法更好"。

**另外验证到的**：

- `init` 产物与 `scripts/init_uv.py` 的初始化一致（同结构、同高斯数 60353）；
- `avatar eval --model fit@01` 与默认 `selected=fit@02` 分别落在 `eval/<id>/` 下，
  说明"多个可渲染模型可互换、各自有评测"成立；
- `verify` 能抓出未登记文件/缺文件/摘要不符；`fit` 结束自动删 `.staging` 并重写校验和。

---

## 11. P1.5 修订（2026-12-13，按评审意见）

| 决策 | 落地 |
|---|---|
| 取消 `assemblies/`：model + extension 的组合**本身就是一个模型** | `extend` 将产出 `models/<name>`（`kind=composite`），扩展资产放 `extensions/` |
| `config.yaml` 名字沿用 | 不改名，`docs/AVATAR.md` 记为结构文件 |
| `profile` 不存评测摘要 | `validate()` 拒绝 `eval` 键；评测只在 `eval/<stage>/<run>/`；`ls` 现读最新报告 |
| **一阶段一模型**（不再有 `fit@01`、`fit@02`） | `models/fit`、`models/repair`、`models/hotfix-N`；profile 每个阶段一份参数 |
| 模型训练完**只读** | 目录 `chmod 444`；`train` 发现阶段已存在会拒绝，并提示分叉 |
| 分叉 = 拷贝 + 重置 | `avatar copy --reset-from <stage>`（序号 +1，保留 `stages/` 供续训） |
| 重训/续训 | **取消"步数续训"**：步数由早停决定。改参数 = `copy --reset-from` 后重训（保留旧版）或 `--force` 原地重训（删旧）；两者都记 `profile.lineage` |

实测流程（user1）：`init` → `train 100 步`（`models/fit` 只读）→ 再训被拒绝（提示两种
重训方式）→ `copy --reset-from fit` 得到干净分支（`stages/01-init` 保留、`02-fit` 摘掉）
→ `train --force` 原地重训成功并写 `lineage: retrain` → 两个 bundle 都 `verify` 通过。

---

## 12. repair 层落地（2026-12-13）

- **阶段依赖**：`fit → init`、`repair → fit`，同一 avatar 内**填坑式**；CLI 不提供
  "从别的 avatar 借头层"的入口（要复用就 `copy` 整个 avatar）。
- **修复图归属**：从 `datasets/<对象>/repair/` 移到 `<avatar>/data/repairs/`（单例）。
  旧路径不再写入；旧数据留着不删（迁移期）。
- **repair 的起点**：`models/fit`（warm start），结构沿用 fit 的 `config.yaml`，
  修复图 `--repair-dir <avatar>/data/repairs/repairs`，实例默认 `configs/train_avatar.yaml`。
- **实测**（user1/fit-demo，fit 200 步 + repair 100 步）：
  `models/{fit,repair}` 均只读、`selected=repair`、`stages=[init,fit,repair]`、
  两阶段各存 75 项 `resolved` 参数、`verify` 通过；`data/repairs/` 里 5 张（fit 只训
  200 步，渲染质量差导致大量角度被"幻觉像素"过滤，正式 fit 后应更多）。

---

## 13. extend 的既定方向（暂不实现，2026-12-13）

用户明确：**extend 不依赖某一个具体头层**，目标是

1. 扩展（躯干/肩壳）与头层**并行训练**，各自独立产出；
2. 组装阶段把"某个头层模型 + 某个扩展"**动态**合成一个复合模型（`kind=composite`）；
3. 因此 `extensions/` 里的资产按自己的生命周期演进，`models/` 里的复合模型是组装产物
   （可重建、可换头）。

阶段依赖表里 `extend` 目前**不加边**，等实现时再决定它是否要求 `repair` 存在；
按上面的方向，它大概率只依赖"某个可用的头层"而不是固定阶段。
