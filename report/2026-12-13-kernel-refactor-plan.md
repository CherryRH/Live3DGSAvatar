# 内核化方案：让 init / fit / repair 成为 src 的一等公民

状态：**B1a/B1b 完成；B2 入口拆分完成（job 原生），`run_settings` 内部六段拆分待做**。回答三个问题：哪条路线更好、还差什么、重构成本多大。

---

## 0. 结论（先给判断）

**推荐路线 B：内核原生（`TrainJob` + `run_job` + 阶段函数），CLI 退化为适配器。**

不推荐继续当前路线 A（avatar 层复用旧 CLI）。理由是**耦合点不在"能不能跑"，而在三处结构债**，
而它们都会随 extend / 并行训练 / 批量数据集测试继续放大：

| 结构债 | 现状证据 |
|---|---|
| 参数解析与 argparse 绑定 | `pipeline/settings.py` 里 42 处 `_pick(args, …)`、6 处 `getattr(args, …)`；avatar 层为了复用只能"造 argv 再解析" |
| 编排逻辑是一个 821 行的函数 | `train_head.py::run()` 共 821 行（全文 833），入口胶水（配方/family 检查/promote）和训练编排混在一起，无法单测 |
| 产物落点写死在训练器里 | `promote_run` 固定写 `models_dir`；avatar 层只能把 `paths.models_dir` 指到 `.staging` 再搬运 |

反过来，**好消息是耦合面比看上去小**：`train_head` 里只有 17 处 `args.`，训练循环、损失、
形变、mask、render 全部已经由 `TrainSettings`/`RenderSetup` 驱动。所以这次重构**不是重写训练**，
而是"把参数入口与产物出口从 CLI 里摘出来"。

---

## 1. 两条路线的对比

### 路线 A（当前）：avatar 层复用旧 CLI

```text
avatar/train.py → 造 argv → commands.train.parse_args → train_head.run(args, cfg)
                                            ↑ 解析器当 API 用
```

- ✅ 零风险改造，训练行为完全没动（已验证：fit/repair 跑通，645 tests）。
- ❌ `Namespace` 成了事实上的内核接口，加参数要同时在 parser 与 settings 里出现。
- ❌ 产物落点靠"改全局 `paths.models_dir` + 训练后搬运"，`.staging` 是不得已。
- ❌ `run()` 仍不可单测；改一个阶段要在 821 行里找位置。
- ❌ extend 想并行训练时，没有"一次训练 = 一个 job"的对象可调度。

### 路线 B（推荐）：内核原生

```text
commands/*（argparse，边缘）        avatar/commands（argparse，边缘）
        │                                    │
        └────────► TrainJob ◄────────────────┘
                      │
                 run_job(job)                    # 唯一训练编排（从 run() 拆出来）
                      │
      ┌───────────────┼────────────────┐
      ▼               ▼                ▼
  ArtifactSink    TrainSettings    TrainSummary
 （legacy/bundle）  （已解析）      （给 report/history/profile）
```

- ✅ 参数一条路：config/instance → `TrainOverrides` → `TrainSettings`。
- ✅ 产物由 sink 决定：`LegacySink`（models/ + output/）与 `BundleSink`（stages/ + models/）。
- ✅ `run()` 拆成 6 个可单测的函数（sources/plan/objective/hooks/finish）。
- ✅ 内核提供 `init_avatar / fit / repair` 三个阶段函数，依赖与只读语义在核心里校验。
- ⚠️ 有行为漂移风险 → 用"同 seed 100 步 loss 逐位一致 + 6500 步最终指标"验收（本机 6500 步约 4 分钟，成本可接受）。

---

## 2. 目标接口（草案）

```python
# pipeline/job.py
@dataclass(frozen=True)
class TrainJob:
    dataset_dir: Path
    structure: Path                 # AvatarConfig YAML
    start_model: Path | None        # None → 从 UV 绑定开始
    repairs_dir: Path | None        # 修复图标签目录
    settings: TrainSettings         # 已合并 instance/override
    device: str = "cuda"
    sink: "ArtifactSink" = field(default_factory=LegacySink)

def run_job(job: TrainJob) -> TrainSummary: ...

@dataclass(frozen=True)
class TrainSummary:
    steps: int
    seconds: float
    best_iteration: int | None
    best_metric: float | None
    best_values: dict[str, float]
    checkpoints: list[dict]
    model: Path | None              # 最终可加载模型（sink 决定位置）
    structure: Path | None
    mask: dict
```

```python
# pipeline/stages.py（内核的三阶段，语义在这里，不在 CLI）
def init_avatar(*, dataset_dir, structure, output, device) -> InitResult: ...
def fit(*, dataset_dir, settings, output, device) -> TrainSummary: ...
def repair(*, dataset_dir, settings_fit, output, device) -> TrainSummary: ...
```

`ArtifactSink` 两个实现：

| sink | 训练过程 | 最终模型 | 训练摘要 |
|---|---|---|---|
| `LegacySink(out_dir, models_dir)` | `out_dir/` | `models_dir/<subject>/<work>/` | `report.json` |
| `BundleSink(bundle, stage)` | `<bundle>/stages/<NN>-<stage>/` | `<bundle>/models/<stage>/` | `<stage>/history.json` + profile |

旧 `scripts/train.py` → `run_job(job_from_args(args, cfg))`，行为不变。

---

## 3. 还差哪些（缺口清单）

| # | 缺口 | 影响 | 工作量 |
|---|---|---|---|
| G1 | `build_settings(args, cfg)` 是 argparse 形状 | 内核无法不经 CLI 调用 | 0.5–1 天 |
| G2 | `train_head.run()` 821 行单函数 | 不可单测、阶段无法复用 | 2–3 天 |
| G3 | 没有 sink；`promote_run` 写死 `models_dir` | 只能暂存+搬运 | 1 天 |
| G4 | `report.json` 混了摘要与 provenance | bundle 的 `history.json`/profile 只是"挑字段" | 0.5 天 |
| G5 | 内核没有 `init/fit/repair` 函数（只有 avatar 包用 argv 编排） | 阶段语义散在 CLI | 0.5 天 |
| G6 | 修复图生成在 subprocess（`make_repairs.py`） | 内核只能"等外部产物" | 0（保留，后续下沉） |
| G7 | 没有并行/调度能力 | extend 并行训练无从接入 | 未来（extend 时做） |

---

## 4. 分步实施（每步可停、可验收）

| 步 | 内容 | 验收 | 风险 |
|---|---|---|---|
| B1 | `TrainOverrides`（dataclass，`from_namespace`/`from_instance`）+ `build_settings(cfg, overrides)` | 现有 652 tests 全绿；`--dry-run` 打印逐行相同 | 低 |
| B1a ✅ | **配置按阶段重建**：`configs/stages/{init,fit,repair}.yaml` 完整默认 + `configs/instances/rgb.yaml`；`pipeline/stages.py`；`apply_recipe` 整块合并 + 新映射键 | `test_stage_templates.py` 6 项：模板自足（清空 `train.pipeline` 后设置不变）/ 覆盖旧默认 / 实例只覆盖指定键 | 完成 |
| B1b ✅ | `TrainOverrides` + `TrainJob`/`run_job`（`pipeline/job.py`）；avatar 不再拼 argv | `test_job.py` 3 项；`avatar train` 走 job 后 `verify` 通过 | 完成 |
| B2a ✅ | 拆成 `run`（旧入口胶水）/ `run_settings`（编排本体）/ `run_job`（内核）| 旧入口与 job 路径的 `TrainSettings` 逐字段相同；job e2e `verify` 通过 | 完成 |
| B2b | `run_settings` 内部拆成 `_prepare/_sources/_plan/_objective/_hooks/_finish` |
| B3 ✅ | profile v2（structure/mask/runtime）+ `models/model_<stage>.ply`；初始化参数进 fit 阶段 | 655 tests；init/fit/eval/verify/load 全通 | 完成 | 同 seed 100 步 loss 分项**逐位一致**；6500 步最终 PSNR 一致（±0.05 dB） | 中 |
| B3 | `ArtifactSink`（legacy/bundle）+ `TrainSummary`；删掉 avatar 层的 `.staging` 搬运 | bundle 训练的产物与现在**逐字节相同** | 中 |
| B4 | 内核 `init_avatar/fit/repair`；`avatar` CLI 改为直接构造 job | `verify`/`ls`/`eval` 行为不变；`--dry-run` 不再出现 argv | 低 |
| B5 | 旧 CLI 适配器收敛（`scripts/train.py` 一行转发到 job），`.sh` 可选保留 | 旧入口可跑；AGENTS 状态表更新 | 低 |

总量级：**约 5–6 个工作日**，其中 B2 占一半以上。B1–B3 是"动内核"，必须逐步跑 golden
对比；B4–B5 是机械替换。

---

## 5. 兼容与边界

- **不动**：`core/`（形变/渲染/PLY）、`training/`（Trainer/损失/计划）、`data/` 数据集格式。
- **不动**：`unified/`、`growth/`——按你的意见作为 **extend 外挂实验脚本**独立存在，
  只 import 内核的 `Trainer/RenderSetup/TrainJob`，不反向依赖 `avatar/`。
- **迁移期并存**：`train_*.sh → scripts/train.py → run_job(LegacySink)` 与新
  `./avatar.sh → run_job(BundleSink)` 共用同一份内核；旧入口在 B5 之后可按需删除。
- **不做**：并行调度（G7）、extend 的组装逻辑——等内核稳定、extend 开工时再加。

---

## 6. 为什么现在做（而不是继续复用 CLI）

1. 现在只有**两个**消费者（旧 CLI + avatar），重构窗口小；extend 并行训练会成为第三个，
   届时 `Namespace` 会从"临时接口"变成"事实标准"。
2. 本机 GPU 跑 100 步约 4 秒、6500 步约 4 分钟，**golden 对比成本极低**，这是重构最难得的条件。
3. 821 行单函数是"越晚越贵"的债：现在拆是搬代码，等 extend/批量评测进来再拆就是重写。
