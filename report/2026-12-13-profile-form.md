# 内核化 II：形状入 profile、砍掉 family/stage、参数入口与 job

状态：**B2/B3 已完成**（profile v2 + `models/model_<stage>.ply`；初始化参数进 fit 阶段）。承 [`2026-12-13-kernel-refactor-plan.md`](2026-12-13-kernel-refactor-plan.md)（B1a 已完成）。

---

## 0. 先把三个概念说清（它们现在分别是什么）

| 概念 | 现在的作用 | 判断 |
|---|---|---|
| `models/<stage>/config.yaml` | 锚定一个 PLY 的**形状**（tex/D/K/MLP/初始化尺度）；`load_ply` 也会读 PLY 内嵌的同名字段做交叉校验 | **多余**：PLY 已自描述，形状该在 avatar 级"表单"里定一次 |
| `family`（`configs/models.yaml`） | 三件事：①拓扑 kind（head/unified）②默认 mask（full/surface）③`head_only` 门禁；`rgb/base/avatar/growth` 这些"家族"其实是历史配方名 | 头层路径**砍掉**；unified/growth 暂留 |
| `stage: base` | 训练**相**标签：`base` 与 `hard_surface`（几何初始化相）。影响渲染项（`render.py`）、早停指标（`checkpoints.py`）、xyz lr（`settings.py`） | 头层里恒为 `base`，应是**内部常量**，不是表单字段 |

`family` 的真实消费点只有 4 处（`settings.py` 3 处 + `train_head.py` 1 处），
`stage` 的 3 处消费点也都在内核里——所以砍它们动的是**内核边界**，不是散落各处的业务。

---

## 1. 新形状：profile 是唯一"表单"

```text
avatars/<subject>/<name>/
├── profile.yaml            # ★ 表单：structure / mask / runtime / stages(参数) / models(索引)
├── models/
│   ├── model_fit.ply       # 只有 PLY；结构、mask、runtime 都在 profile
│   └── model_repair.ply
├── stages/01-init/         # UV 绑定（不可渲染，形状的第一次落地）
├── stages/02-fit/          # checkpoints + history.json + structure.yaml（派生）
├── stages/03-repair/
├── data/repairs/           # 修复图（avatar 内单例）
├── eval/<stage>/<run>/
└── provenance/
```

`profile.yaml`（`schema: avatar/2`）：

```yaml
schema: avatar/2
identity: {subject: user1, name: avatar, requested: avatar, created: ...}
dataset:  {name: user1, fingerprint: {...}}
structure:                 # 表单：init 时写定，之后只读
  tex_size: 256
  num_basis_in: 129
  num_basis_blend: 20
  mlp_hidden: [128, 128]
  use_weight_proj: true
  init_opacity: 0.5
  init_scaling: 0.0008
  sh_degree: 0
mask:    {kind: surface, dilate: 16}      # 该 avatar 所有模型的评测口径
runtime: {schema: avatar-runtime/1, drive: {...}, structure: {...}, render: {...}}
selected: repair
models:
  - {stage: fit,    file: models/model_fit.ply,    gaussians: 60353, sha256: ...}
  - {stage: repair, file: models/model_repair.ply, gaussians: 60353, sha256: ...}
stages:
  - {name: init}
  - {name: fit,    steps: 6500, resolved: {...}}
  - {name: repair, steps: 6500, resolved: {...}}
lineage: [{kind: copy, source: ..., at: ...}]
```

**为什么结构能"定一次"**：`fit` 与 `repair` 是同拓扑的同一颗头（repair 只是 warm start），
所以 tex/D/K 在 init 时定死、后面不改；换结构 = 新 avatar（`init --config`）。

**初始化参数不进结构**（2026-12-13 追加）：`init_scaling` / 球状 vs 盘状这类**初始化**
属于"这次训练怎么起步"，不是模型的形状，放 **fit/repair 的阶段参数**里：

| 参数 | 位置 | 说明 |
|---|---|---|
| `init_mode` / `init_scaling` / `init_opacity` | `configs/stages/fit.yaml`、`repair.yaml` | fit 负责从头起步；repair 继承 fit 的模型时忽略 |
| `tex_size` / D / K / MLP / `sh_degree` | `profile.structure` | 真正的形状，init 时定死 |

因此 B3 改动：`configs/model*.yaml` 只保留形状（去掉 `init_*`），
`init_*` 落到阶段模板；`avatar init` 只建**结构 + UV 绑定**，初始化方式由 fit 决定。
`train_head` 需要一份结构文件时，由 kernel 从 `profile.structure` **派生**到
`stages/<NN>/structure.yaml`（派生文件，不是契约）。

---

## 2. 砍 family / stage 的边界

| 位置 | 现在 | 改法 |
|---|---|---|
| `configs/stages/{fit,repair}.yaml` | 含 `family:` / `stage:` | **删除这两个键**；mask 由 profile 决定 |
| `settings.py::build_settings` | `family = get_family(cfg.train.family)`，据此给 mask 默认、unified 门禁 | 头层用 `mask` 入参（来自 profile）；`family` 参数保留但**头层不传** |
| `train_head.py` | `get_family(settings.family).head_only` 门禁 | 内核 head-only，门禁删除；unified/growth 走自己的 entry |
| `_resolve_xyz_lr` | `stage == "hard_surface"` 分支 | 删掉分支；`xyz_lr` 完全由模板/覆盖给出 |
| `settings.stage` / `pipeline/render.py` / `checkpoints.py` | 用 `stage` 区分 base/hard_surface 渲染项 | 头层 job 传内部常量 `stage="base"`；`hard_surface` 只保留给旧入口 |
| `configs/models.yaml` / `pipeline/family.py` | 头部路径也读 | **仅 unified/growth 使用**（标注 legacy） |

`TrainSettings` 里 `family`/`stage` 字段**暂时保留**（unified/growth 的 settings 依赖它们），
但头层 job 不再从表单读取它们；等 unified/growth 迁成外挂后一起删。

---

## 3. 参数入口：`TrainOverrides`

```python
@dataclass(frozen=True)
class TrainOverrides:
    """显式覆盖集合（None/缺省 = 未指定）。来源：实例 yaml、CLI、测试。"""
    values: Mapping[str, Any]
    def get(self, name, default=None) -> Any: ...

def build_settings(overrides: TrainOverrides | Mapping | Namespace, cfg) -> TrainSettings
```

- `_pick(overrides, name, cfg, key, default, cast)`：只读 `overrides.get(name)`。
- 旧入口传 `Namespace` 时自动包一层（`_NamespaceOverrides`），行为不变；
- 优先级：**代码兜底 < `configs/stages/<stage>.yaml` < `TrainOverrides` < 命令行开关**
  （命令行开关如 `--no-lpips`/`--random-bg` 仍由 `TrainJob` 转成字段）。

## 4. Job：一次训练 = 一个对象

```python
@dataclass(frozen=True)
class TrainJob:
    subject: str
    dataset_dir: Path
    structure: dict | Path          # dict = profile 表单；Path = 旧入口
    overrides: TrainOverrides
    cfg: Config
    start_ply: Path | None          # None → 从 UV 绑定初始化
    repairs_dir: Path | None
    device: str = "cuda"
    sink: ArtifactSink = LegacySink()

def run_job(job: TrainJob) -> TrainSummary
```

`ArtifactSink` 决定落点（`LegacySink` → `models/` + `output/`；`BundleSink` → `models/model_<stage>.ply`
+ `stages/<NN>/`）。`TrainSummary` 给 `history.json` / `profile.stages[].resolved`。

**实施顺序**（每步可验收）：
1. `TrainOverrides` + `build_settings` 兼容层（旧入口零改动）；
2. `TrainJob` 骨架 + `run_job` 转调现有编排（内部仍拼 Namespace，标注）；
3. B2：把 `train_head.run()` 的 821 行拆成 `_prepare/_sources/_plan/_objective/_hooks/_finish`，
   `run_job` 直接吃 job（不再拼 Namespace）；
4. B3：`BundleSink` + `profile.structure`（本文 §1 的目录），删除每模型 `config.yaml`/`mask.json`/`runtime.json`；
5. B4：avatar CLI 只构造 job；B5：旧 `.sh` 收敛。

---

## 4.1 B2 实施记录（2026-12-13）

`train_head.run` 已拆成三层：

```text
run(args, cfg)            # 旧 CLI：配方 / 总开关 / family 门禁
  └─ _prepare_settings()  #   只剩这三件事
run_settings(settings, args, cfg)   # 编排本体（原 821 行主体）
  └─ run_job(job)         # 内核：settings 直接由 job 解析，不经过旧入口胶水
```

- `run_job` 不再调 `train_head.run`，而是 `build_settings(job_args(job), cfg)` +
  `run_settings(...)`；等价的 `TrainSettings` 已对照验证（除 identity/输出路径外逐字段相同）。
- 阶段模板已删掉 `family:` / `stage:` 两个键；头层表单里不再出现它们
  （`build_settings` 内部仍用 family 默认值给 mask 兜底，属 B3 清除项）。
- **训练不可逐位复现**（GPU 原子操作/预取顺序），golden 对比以"等价 Settings + 损失量级"
  为准，不追 PLY 逐位相同。

## 4.2 B3 实施记录（2026-12-13）

- `profile` 升到 **`avatar/2`**：`structure` / `mask` / `runtime` 三块是 avatar 级契约，
  `models[]` 只有 `{stage, kind, file, gaussians, sha256}`；
- `models/` 只有 `model_<stage>.ply`（+ sidecar），**不再有**每模型 `config.yaml/mask.json/runtime.json`；
- `Avatar.load` = `AvatarConfig.from_dict(profile.structure)` + `load_ply(model_<stage>.ply)`；
- 初始化参数落 `configs/stages/fit.yaml::init:`（`init_scaling` / `init_opacity`，
  盘状用 `init_scale_tangent|normal`），`init` 阶段按它生成起点模型；
  `profile.structure` 只剩形状（`STRUCTURE_KEYS`）；
- `avatar eval` 在临时目录派生 `config.yaml` + 软链模型给 `render_test`（迁移期做法）。

## 5. 兼容矩阵（迁移期）

| 入口 | 结构来源 | mask 来源 | 落点 |
|---|---|---|---|
| 旧 `scripts/train.py`（head） | `--model-config` / `models/…/config.yaml` / 模板 | family + cfg | `models/` + `output/` |
| 旧 unified/growth | 各自 recipe + `configs/models.yaml` | family | `models/` + `output/` |
| 新 `avatar train`（B4 后） | `profile.structure` | `profile.mask` | `models/model_<stage>.ply` |
| `avatar import`（旧模型迁入） | 读旧 `config.yaml` → 写 profile | 读旧 `mask.json` → 写 profile | 同上 |

`render_test` 仍按 `<ply 同目录>/config.yaml` 找结构；`avatar eval` 在
`eval/<stage>/<run>/` 里派生一份临时 `config.yaml` 传给 `--model-config`（派生文件，
迁移期做法；B3 之后改成直接吃 profile）。

---

## 6. 验收

- `TrainOverrides`：旧入口 652 tests 全绿；`--dry-run` 输出逐行相同。
- `profile` 驱动：`Avatar.load` 只读 `profile.yaml` + `model_<stage>.ply`（无 config.yaml）。
- `family`/`stage`：`grep -rn "get_family\|train.family" src/live3dgsavatar/{pipeline/train_head.py,avatar/}`
  不得命中；头层 dry-run 不打印 family。
- 兼容：`--recipe base|rgb|avatar --dry-run` 与 unified/growth dry-run 仍可跑。

---

## 7. 全流程验收（2026-12-13）

`./avatar.sh init → train fit → repair → train repair → eval`，user1，全量帧、早停。
同 60 帧、同 mask（surface +16px）对比旧模型：

| 模型 | PSNR(mask) | SSIM | 说明 |
|---|---|---|---|
| 旧 `models/user1/base` | 22.57 | 0.8602 | 旧口径：留出 30% |
| 旧 `models/user1/avatar` | 23.67 | 0.8817 | 旧口径：留出 30% |
| 新 `fit` | **30.10** | 0.9177 | 全量帧训练（9500 步早停） |
| 新 `repair` | **29.17** | 0.9041 | 2000 步早停（修复图 8 张） |

新的更高是预期的：新口径**训练用全量帧**（`split.mode: all`），而旧模型留出 30%，
评测帧里相当一部分现在参与了训练。因此这组数字证明的是"流程能产出同级/更好的模型"，
不是"算法更好"。

**repair 的观察（待调参，不是结构问题）**：
- 早停在 999 步最佳（score 32.01），2000 步退出；fit 是 8499 步（32.51）。
- 分角度看：0-15° 与 fit 持平（32.13 vs 32.31），15-60° 低 0.5–1.6 dB，
  ≥60° 反而更高（29.90 vs 29.65）——符合"修复图补大角度"的定位。
- 本次修复图只有 **8 张**（校验阈值 `max_invented_px` 等过滤掉大量角度），
  修复混采的监督量偏少，是 repair 早期收敛后回落的主因。

---

## 8. 清理与隔离（2026-12-13，同轮完成）

| 动作 | 内容 |
|---|---|
| repair 进内核 | `scripts/make_repairs.py` → `src/live3dgsavatar/repair/generate.py`；`avatar/repair.py` 改为**进程内调用**，不再起子进程 |
| extend 隔离 | `src/live3dgsavatar/{unified,growth}` → `experiments/{unified,growth}`；对应 scripts/configs/docs/tests 一并搬到 `experiments/`；内核不再 import 它们 |
| 删除旧入口 | `train_*.sh`（base/rgb/avatar/unified/growth）、`scripts/train.py`、`commands/train.py`、`pipeline/args.py` |
| 删除旧配置 | `configs/train.yaml`、`configs/train_<family>.yaml`、`configs/models.yaml` |
| 删除 family | `pipeline/family.py` 删除；`TrainSettings.family` 移除；mask 默认改为 `profile.mask` / 阶段模板 |
| stage 常量化 | `stage` 不再是表单字段（头层恒 `base`）；`hard_surface` 随 unified/growth 隔离 |
| 参数入口 | 新增 `pipeline/context.py::TrainContext`（82 个字段，无 argparse）；`job_context` 装配，`build_settings(ctx, cfg)` 读取 |
| 测试 | 577 passed（移走 unified/growth 与旧入口测试；新增 job/overrides/stage 模板测试） |
| repair 缓存 | 基座模型改用稳定路径软链（`data/repairs/model/`），manifest 才能命中"已是最新"，否则每次都重建 |

---

## 9. 工作区净化（2026-12-13，第二轮）

| 动作 | 内容 |
|---|---|
| torso 隔离 | `data/torso_{build,fit,align,rig,asset}.py` + `data/static_layer.py` → `experiments/torso/`；`build_torso` 入口、`configs/torso*`、躯干测试一并搬走；内核 `scene.load_scene`/GUI/评测 不再挂躯干（显式报错指向 experiments） |
| 配置净化 | `configs/local.example.yaml` 删除，字段并入 `system.yaml`；`configs/model_rgb.yaml` 删除，只留形状模板 `model.yaml`（初始化移到 `stages/fit.yaml::init`）；`torso*` 配置移入 `experiments/configs/` |
| 参数瘦身 | 删除 `unified/growth/free_static_geometry/init_suffix/torso_*` 的配方映射；这些键仍被 `_RECIPE_META` 接受（旧 extend 配方兼容） |
| 文档重写 | `ARCHITECTURE`/`TRAINING`/`MODELS`/`CONFIG` 按新实现重写；`EVALUATION`/`DATA`/`APP`/`CORE` 修正路径与口径；新增 `docs/ISSUES.md`（新规范），旧 issue 归档到 `experiments/docs/ISSUES_ARCHIVE.md` |
| 验证 | 552 tests 全绿；`init/fit --iterations 30/verify` 冒烟通过 |

---

## 10. 渲染迁移到 avatar（2026-12-13）

- 新增 `avatar/discover.py`：扫描 `avatars/<subject>/<name>/profile.yaml`，
  提供 `AvatarRef`（stages/selected/dataset/model_file）与 `list_avatars`/`resolve_avatar`。
- `app/session.py`：`load_model(subject, name, stage)` 从 avatar 包加载；
  形状取 `profile.structure`，数据按 `profile.dataset` 解析；`/api/state` 增加
  `name`/`stage`；状态栏显示 `subject/name:stage`。
- `app/server.py`：`/api/models` 返回 `avatars[]`；`POST /api/model` 接收
  `{subject, name, stage}`；启动选择逻辑改为"第一个 avatar 的 selected 阶段"。
- 前端：模型面板改为 **对象 → 名字 → 阶段** 三级下拉；`/api/models` 兼容旧 `models` 字段。
- **网格视图保留**：`mesh_view_png` 仍用 `load_scene` 的 FLAME 网格渲染（截图验证 35 KB PNG）。
- 验证：`node web/tests/all.mjs` 全过；552 python tests；真实后端 `/api/models`、
  `POST /api/model`（user1/full:repair）加载成功。

### crh 完整训练（2026-12-13）

`./avatar.sh init --dataset crh --name crh` → `fit` → `repair` → `train repair` → eval：

| 阶段 | 步数（早停） | 最佳验证 score | PSNR(mask, 60 帧) |
|---|---|---|---|
| fit | 7000（最佳 5999） | 31.68 | **30.03 dB** |
| repair | 3000（最佳 1999） | 32.01 | **29.88 dB** |

修复图 24 张（crh 数据更多大角度帧）；`verify` 通过。
repair 与 fit 基本持平（-0.15 dB），大角度补全的效果要看 `by_yaw` 分桶。


### 前端报错修复（2026-12-13）

打开前端 `NameError: name 'cfg' is not defined`：`ws_endpoint` 里 Origin 校验引用了
不存在的 `cfg`。改为 `_ws_origin_allowed(ws, session)` 并加单测；真实 WS 验证
收到 `config` + 多帧 512×512 RGBA（约 17.5 KB/帧）。


### GUI 对比 PSNR 修复（2026-12-13）

- 原因：用「前景 alpha」当 mask（含躯干/衣服），而模型只负责 FLAME 支撑面。
- 修复：`_compare_target` 固定用 `profile.mask` 的 surface mask
  （`surface_masks.npz` 外扩）∩ 前景，**不**回退全图。
- 结果：crh/fit 从 **7.13 dB → 31.09 dB**，与 `avatar eval`（30.03）一致。
