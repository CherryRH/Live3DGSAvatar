# avatar 包

一个 **avatar 目录 = 一次训练的全部产物**。设计动机与取舍见
[`report/2026-12-13-avatar-redesign.md`](../report/2026-12-13-avatar-redesign.md)；
本文件只描述**当前实现**（`fit`/`sample`/`repair` 已通，首次 `fit` 自动初始化；`extend`/`hotfix` 未接入）。

## 1. 目录

```text
avatars/<subject>/<name>-<N>/
├── profile.yaml              # 唯一契约（只读，schema avatar/2）
├── models/model_<stage>.ply  # 一个阶段 = 一个**可渲染**模型（只读；结构在 profile）
├── extensions/<id>/          # 与头层解耦的扩展资产（躯干/肩壳），P2 接入
├── stages/<NN>-<stage>/      # 阶段过程：fit/repair 的 checkpoints、history.json；sample 的分析结果
├── data/                     # 派生缓存（repairs/masks/images.npy），可删
│   └── repairs/              # repair 阶段的修复图（**avatar 内单例**）
├── eval/<stage>/<run>/       # 每个阶段模型自己的评测证据
└── provenance/               # dataset/inputs 指纹 + legacy + CHECKSUMS.sha256
```

**为什么一阶段一个模型**：`fit`、`sample`、`repair`、`hotfix-N` 是同一头层的不同版本，
但各自是完整的可渲染模型；同一阶段留多份会把产物与实验过程混在一起。
**模型训练完即只读**；要重训/续训就 `copy` 出一个新 avatar（序号 +1）再训练，
"分叉"因此自然成立。`extend`（躯干/肩壳）是扩展资产 + 组装出的复合模型
（`models/<name>`，`kind=composite`），**不改写头层**。

模型目录名就是阶段名：`models/fit`、`models/sample`、`models/repair`、`models/hotfix-1`。
`profile.selected` 指向当前头层（默认加载的那一个）。

`<N>`：同名重训自动加序号（`avatar` → `avatar-2`），不覆盖。

## 2. 文件作用

| 文件 | 作用 | 生产者 | 消费者 | 可删 |
|---|---|---|---|---|
| `profile.yaml` | 唯一契约：**structure / masks / runtime** + models / selected / 数据集指纹 / 阶段参数 / 溯源（不含评测摘要） | 首次 fit 自动建包/train/copy/import | 全部命令、GUI | 否 |
| `models/model_<stage>.ply` | 高斯参数（**只读**；PLY 自描述结构） | 该阶段训练/采样 | `Avatar.load` | 否 |
| `profile.structure` | 形状（tex/D/K/MLP/SH），第一次 fit 初始化时从 `fit_template.yaml` 写入并固定 | 首次 `fit` | 训练、`Avatar.load` | 否 |
| `profile.masks.fit/sample/repair` | 阶段 mask 口径（**评测记录**；训练输入来自模板/--config；sample 用 fit 的 mask） | 训练/采样成功后回写 | `avatar eval` | 否 |
| `profile.runtime` | 驱动维度/切片、默认背景 | 首次 fit/import | GUI、实时驱动 | 否 |
| `stages/00-init/` | fit 的内部 UV 初始化起点（**不可渲染**，不登记为 profile 阶段） | 首次 `fit` | `fit` | 否（重训才用） |
| `stages/<NN>-fit/` | 训练过程：checkpoints、`history.json`、日志 | `fit` | 人、复现 | 是（`gc --keep-checkpoints`） |
| `stages/<NN>-sample/` | 先验分析：`analysis.json`、`sample.npz` | `sample` | 人、复现 | 否（分析证据） |
| `extensions/` | 扩展资产（P2） | `extend` | 组装复合模型 | 是（可重建） |
| `data/*` | 数据集派生缓存 | build/repairs | 训练、评测 | 是（重建） |
| `eval/<model>/<run>/*` | 评测证据 | `avatar eval` | 报告、对比 | 否 |
| `provenance/*` | 溯源与校验和 | 各命令 | `verify` | 否 |

## 3. 命令

```bash
# fit：第一个阶段；avatar 目录/包不存在时自动初始化 profile 和 UV 起点。
# 不给 --config 就用 configs/fit_template.yaml 的默认值。
./avatar.sh train avatars/user1/avatar --stage fit
# 用户复制模板后修改，再通过 --config 覆盖（mask/结构/所有训练参数都在内）：
cp configs/fit_template.yaml /tmp/my_fit.yaml
./avatar.sh train avatars/user1/avatar --stage fit --config /tmp/my_fit.yaml
# 可显式 --dataset <名>（缺省 = avatar 路径里的 subject）；或省略 --stage，
# 使用 configs/system.yaml 的 avatar.default_stage（当前 fit）。
# rgb 变体 = 实例覆盖（不是新模板）
./avatar.sh train avatars/user1/avatar-rgb --stage fit --config configs/instances/fit_rgb.yaml

# sample：fit→repair 之间的非训练阶段；分析观测分布并采样未观测头部高斯
./avatar.sh sample avatars/user1/avatar [--config /tmp/my_sample.yaml]

# repair：在 sample 之上补大角度（若没有 sample 则退回 fit；修复图自动生成到 data/repairs/）
./avatar.sh train avatars/user1/avatar --stage repair
./avatar.sh repair avatars/user1/avatar [--force]   # 只生成修复图，不训练

# train 成功后默认自动跑一次 eval（stratified 200 帧）：
#   --no-eval 关闭；--eval-frames N 改帧数（-1=全部）
# 评测失败只警告，不回滚已登记的模型。
./avatar.sh train avatars/user1/avatar --stage fit --no-eval

# 改参数 = 重新训练（没有"步数续训"：步数由早停决定）
# 方式 1：分叉（保留旧版本）——拷贝后从该阶段重置，再训练
./avatar.sh copy avatars/user1/avatar --reset-from fit     # → avatars/user1/avatar-2
./avatar.sh train avatars/user1/avatar-2 --stage fit --config configs/instances/fit_rgb.yaml
# 方式 2：原地重训（不要旧版本）——删掉该阶段模型/评测/过程后重训
./avatar.sh train avatars/user1/avatar --stage fit --config configs/instances/fit_rgb.yaml --force
# 方式 3：从头训一个新 avatar（换数据集/结构/全新实验）
./avatar.sh train avatars/user2/avatar --stage fit --config ...

# 评测（写进 eval/<stage>/<run>/，并登记校验和；默认 profile 的 head mask 内 + 全图两项）
./avatar.sh eval avatars/user1/avatar --stage fit --frames 200 [--no-lpips]

# 查看 / 校验 / 回收
./avatar.sh ls [--subject user1] [--json]
./avatar.sh inspect avatars/user1/avatar
./avatar.sh verify avatars/user1/avatar
./avatar.sh gc avatars/user1/avatar --keep-checkpoints 1 --drop-cache

# 旧模型迁入（不重训）
./avatar.sh import models/user1/avatar --name avatar
```

- **形状/初始化分离**：`fit_template.yaml` 的 `structure` 只有形状（tex/D/K/MLP/SH），
  第一次 fit 时写进 `profile.structure` 后固定；球/盘状初始化
  （`init_scaling` / `init_scale_tangent|normal`）也是 fit 模板参数。
- 参数模板：`configs/fit_template.yaml`、`configs/sample_template.yaml`、`configs/repair_template.yaml` 是该阶段
  **唯一默认来源**；用户复制后通过 `--config` 覆盖（包括 mask.kind/dilate 与首次
  fit 的 structure）。mask 训练时来自模板/实例，训练成功后回写
  `profile.masks[stage]` 作为评测口径；profile 不再是训练输入源。
- `fit` / `repair` 复用现有训练器（`pipeline/train_head.run`），但产物落在 bundle：
  checkpoints/history 进 `stages/<NN>-<stage>/`，可渲染模型进 `models/<stage>/`（只读）。
  `sample` 不调用训练器，只读 fit 模型、写 `analysis.json`/`sample.npz` 与新的只读模型。
- **阶段是填坑式的**：`fit` 是第一个阶段（自动建包/初始化）；`sample` 是非训练阶段，依赖同 avatar 的 `fit`；`repair` 依赖 `fit`，若已有 `sample` 则自动从 `sample` 起步（没有则沿用 `fit`，兼容旧包）。不提供"从其他 avatar 借头层"的入口（要复用就先 `copy` 整个 avatar）。
  只有第一次 fit 可以初始化；`sample`/`repair` 对不存在的 avatar 不能自行初始化。
- `repair` 的修复图落在 `<avatar>/data/repairs/`（`manifest.json` + `repairs/`），
  **不再写 `datasets/<对象>/repair/`**；失效判定复用 `data/repair_cache`，由
  `make_repairs --ensure` 决定是否重建。
- 评测的 mask 口径取 `profile.masks[<stage>]`（训练成功后由实际配置回写），
  报告同时给 `psnr_masked` 与 `psnr_full`；`--stage` 可评任一阶段。
- **一个阶段只训一次**：步数由早停决定，训练产物立即只读。改参数就是重新训练，
  没有"步数续训"——那会让"这个 avatar 到底是哪次训练的"变得含糊。
- `copy` 复制整个目录并按序号命名（`avatar-2`）；`--reset-from <stage>` 把该阶段
  及之后的**模型/评测/过程/参数**全部摘掉，得到"从该阶段重新开始"的干净分支。
- `train --stage X` 在该阶段已存在时**拒绝执行**；要重训必须显式 `--force`
  （原地，删旧）或先 `copy --reset-from`（保留旧版本）。
- 分叉与重训都写进 `profile.lineage`（`{kind: copy|retrain, source/stage, at}`），
  历史由元数据表达，不靠目录里堆旧文件。

## 4. 不变量（当前强制程度）

| # | 不变量 | 由什么保证 |
|---|---|---|
| I1 | `profile.yaml` + `models/<selected>/` 即可渲染 | `Avatar.load` 只读这两处 |
| I2 | 目录里没有未登记文件 | `verify` 对比 `CHECKSUMS.sha256`（少/多都报） |
| I3 | 运行期不读 `configs/` | `Avatar.load` 不读配置 |
| I4 | 命令只写它被给定的目录 | `train/eval/gc` 只写 bundle（训练暂存目录在收尾时删除） |
| I5 | `data/` 可删 | 指纹校验后重建（P2 在训练入口强制） |
| I8 | 同名自动加序号 | `next_bundle_name` |
| I9 | `profile.yaml` 只读 | 写后 `chmod 444` + 校验和 |
| I10 | 每个阶段模型可独立评测 | `eval/<stage>/` 按阶段分目录 |
| I14 | 阶段依赖同 avatar 的上一阶段 | `check_stage_ready`：fit 自动初始化；sample→fit；repair→fit（有 sample 时从 sample 起步） |
| I15 | 修复图只存 avatar 内一份 | `data/repairs/`；数据集目录不再写入 |
| I16 | 形状/口径/驱动只在 profile 里 | `Avatar.load` 只读 `profile.structure/masks[stage]/runtime` + `model_<stage>.ply` |
| I11 | 一阶段一模型；训练完只读 | profile 校验 + 目录 `chmod 444` |
| I12 | 一阶段只训一次；改参数必须显式重训 | `train` 拒绝已有阶段；`--force` 或 `copy --reset-from` 才继续 |
| I13 | profile 只存参数，不存评测 | `validate()` 拒绝 `eval` 键 |

尚未强制：I6（新增变体只改配置）与 I7（评测只挂在 avatar 上）——随 `repair/extend`
接入（P2）落地。

## 5. 阶段

| 阶段 | 状态 | 产物 |
|---|---|---|
| `fit` | 已实现（自动初始化） | `models/model_fit.ply`（只读）+ `stages/01-fit/` |
| 旧 `init` | 仅兼容旧包加载 | `stages/01-init/`；新包不再生成 |
| `sample` | 已实现（非训练） | `models/model_sample.ply` + `stages/<NN>-sample/{analysis.json,sample.npz}` |
| `repair` | 已实现 | `models/model_repair.ply`（独立新头层）+ `stages/02-repair/` + `data/repairs/` |
| `extend` | 待接入 | `extensions/<id>/` + 组装出的复合模型（`kind=composite`） |
| `hotfix` | 预留 | `models/hotfix-N/`（可多份，都可渲染） |

## 6. 与旧目录的关系（过渡期）

P1 期间 `models/`、`output/` 仍是旧入口（`train_*.sh`、`render_test.py`）的写入点；
`avatars/` 是新入口（`./avatar.sh`）的写入点。两套并存，逐步迁移：

| 旧路径 | 新位置 | 迁移阶段 |
|---|---|---|
| `models/<subject>/<work>/` | `avatars/…/models/<id>/` | P1 已提供 `import` |
| `output/train/…` | `avatars/…/stages/<NN>/` | `fit` 已接入 |
| `output/render_test/…` | `avatars/…/eval/<model>/<run>/` | `eval` 已接入 |
| `tmp/<subject>_<work>_init/` | `avatars/…/stages/00-init/` | fit 自动初始化内部使用 |

## 7. 实现分层与调用链

```text
./avatar.sh                       # 唯一 shell 入口（conda run + 参数透传）
└─ scripts/avatar.py              # 薄转发：sys.path + main()
   └─ commands/avatar.py          # argparse 子命令、load_config、分发
      ├─ avatar/bundle.py         # 目录布局、创建（序号）、拷贝/重置、校验和、导入
      ├─ avatar/profile.py        # profile 读写与结构校验
      ├─ avatar/init.py           # 首次 fit 自动建包/内部 UV 起点
      ├─ avatar/repair.py         # 修复图生成（调 src/live3dgsavatar/repair/generate.py）
      ├─ avatar/train.py          # 阶段编排：依赖检查 → 训练 → 搬运 → 登记
      └─ avatar/load.py           # Avatar.load：只读 profile + models/
```

`avatar` 层是**新加的产品层**，它不重写训练/渲染，只做三件事：
决定产物落点、维护 `profile` 契约、把旧管线当库调用。

### 7.1 `avatar train` 如何进入内核

```text
commands/avatar.py::_do_train
  1. 读用户 --config（可省略；默认用 configs/<stage>_template.yaml）
  2. cfg = load_config()；apply_stage(cfg, stage, instance)  # 阶段模板 + 实例
  3. 依赖检查 check_stage_ready（fit 自动初始化；sample→fit；repair→fit，有 sample 时从 sample 起步）
  4. 构造 TrainJob（结构/起点/修复图/输出目录；mask 由模板/--config 解析）
  5. pipeline/job.py::run_job(job)
       ├─ job_args(job)：解析器默认值 + job 字段 + 覆盖（**不解析 argv**）
       └─ train_head.run_settings(settings, args, cfg)：与旧入口同一份编排本体
          （旧入口另走 run() → _prepare_settings() 的配方/门禁）
  6. 搬运：.staging/.../model.ply|config.yaml → models/<stage>/
            report.json → stages/<NN>-<stage>/history.json
  7. 写 profile.models / profile.stages（resolved 参数）+ 校验和 + 模型只读
```

`TrainOverrides` 是内核的参数入口（实例 yaml / CLI / 测试都转成它），
`pipeline/job.py` 是"一次训练 = 一个对象"的边界；`train_head.run` 的 821 行
仍是过渡实现（B2 会拆成 job 原生编排）。

要点：
- 训练循环、损失、参数计划、早停**全部复用** `pipeline/train_head.py`，没有第二份实现；
- 唯一的改动是 `train_head.run(args, cfg=None)` 允许注入 `cfg`（否则它会自己
  `load_config()`，把阶段实例丢掉）；
- `paths.models_dir` 指向 bundle 内暂存目录，训练完搬运，跑完删 `.staging`。

旧路径（迁移期并存）：

```text
（已删除）train_*.sh / scripts/train.py / commands/train.py               # 旧入口已移除
./avatar.sh train …  → commands/avatar.py → TrainJob → train_head.run_settings(...)  # 产物写 avatars/…/models/
```

### 7.2 `avatar eval` 如何复用旧 CLI

```text
commands/avatar.py::_do_eval
  1. 取 models/<stage>/ 下的 ply，以及 profile.masks[<stage>]（或 --mask 显式覆盖）
  2. 合成 argv：--subject/--work-name/--ply/--output-dir/--mask/--mask-dilate …
  3. commands.render_test.main(argv)     # ★ in-process 复用旧评测入口
  4. 结果写 <bundle>/eval/<stage>/<run>/，再重写校验和（profile 不变）
```

bundle 不再有每模型 `mask.json`：`avatar eval` 显式把阶段 mask 传给
`render_test.py`，指标、showcase、`by_yaw` 分桶全部沿用 `evaluation/render_report.py`。

### 7.3 `avatar repair` 为什么是子进程

修复图生成依赖 SyncFix 自己的 conda 环境与 5 GB checkpoint（`src/live3dgsavatar/repair/generate.py`
内部再起 `syncfix` 子进程）。所以 `avatar/repair.py` 以 subprocess 调脚本，
只负责把输出钉在 `<bundle>/data/repairs/`。后续可把"选角度/渲染/验收/抠图"
下沉到 `data/repairs/`，这条 subprocess 自然消失。

### 7.4 关键接口

```python
# 阶段编排
run_stage(bundle, *, stage, dataset_dir, cfg, instance, model_config,
          iterations, device, force) -> Path
check_stage_ready(bundle, stage) -> None          # fit 自动初始化；sample→fit；repair→fit

# 修复图
repair_base_stage(bundle) -> str                  # sample / fit
ensure_repairs(bundle, *, cfg, dataset_dir, base_stage, force=False) -> Path

# 包与契约
Bundle.create(root, subject=…, name=…); Bundle.open(dir)
Bundle.copy(dest_root, name=…, reset_from=…); Bundle.reset_from(stage)
Bundle.drop_stage(stage, keep_lineage=True); Bundle.verify(); Bundle.gc(…)
read_profile(path) / write_profile(path, profile)

# 加载
Avatar.load(path, *, stage=None, device="cpu")   # stage=None → profile.selected
```

### 7.5 过渡形态（已知，待收敛）

| 现状 | 理想形态 |
|---|---|
| `commands/avatar.py` 把 `commands.train.parse_args` 当 API 用 | `train_head` 拆出"纯编排 + settings"，parser 只留在边缘 |
| `avatar/repair.py` subprocess 调 `src/live3dgsavatar/repair/generate.py` | 选角度/渲染/验收/抠图下沉 `data/repairs/`，脚本只转发 |
| 旧 `train_*.sh` 仍写 `models/`、`output/` | 阶段链验收稳定后删除，只保留 `./avatar.sh` |
