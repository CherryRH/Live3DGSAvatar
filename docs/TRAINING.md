# 训练

## 1. 三个阶段

| 阶段 | 输入 | 产物 | 说明 |
|---|---|---|---|
| `init` | `profile.structure` + `stages/fit.yaml::init` | `stages/01-init/model.ply` | UV 绑定 + 初始化，不训练 |
| `fit` | init 模型 + 数据 | `models/model_fit.ply` | 稳定头层（surface mask + 新视角监督） |
| `repair` | fit 模型 + 修复图 | `models/model_repair.ply` | 大角度补全（低 lr + 修复图混采） |

依赖是**填坑式**：`fit → init`、`repair → fit`，都在同一个 avatar 里；
不接受从别的 avatar 借头层（要复用就 `copy` 整个 avatar）。

## 2. 命令

```bash
./avatar.sh init  --dataset user1 --name avatar [--fit-mask full] [--repair-mask full]
./avatar.sh train avatars/user1/avatar --stage fit [--config configs/instances/rgb.yaml]
./avatar.sh repair avatars/user1/avatar [--force]
./avatar.sh train avatars/user1/avatar --stage repair [--iterations N]
```

`train` 成功后默认自动评测该阶段一次（`stratified` 200 帧，产物进
`eval/<stage>/<run>/`）；`--no-eval` 关闭，`--eval-frames N` 覆盖帧数。
评测失败只打印警告、不回滚已登记的模型。

- 阶段已训练时 `train` 会拒绝；重训用 `--force`（删旧）或先
  `copy --reset-from <stage>`（保留旧版本）。**没有步数续训**：步数由早停决定。
- `--config` 只接受**实例覆盖**（键同阶段模板），不是新模板。

## 3. 参数

- 阶段模板：`configs/stages/{init,fit,repair}.yaml`，是**完整默认值**。
- 初始化方式（球/盘、尺度、opacity）是 fit 的阶段参数：`fit.yaml::init`。
- 形状（tex/D/K/MLP/SH）在 `configs/model.yaml`，`init` 时写进 `profile.structure`。
- 完整取值顺序见 [`CONFIG.md`](CONFIG.md)。

## 4. 训练内部

`pipeline/train_head.py::run_settings(settings, ctx, cfg)`：

1. 场景/相机/拓扑（`data.scene.load_scene`）
2. 模型起点：`init_ply`（fit）或 fit 模型（repair）
3. 样本源（全量帧 + 可选修复帧混采）、预取
4. 参数计划（冻结/学习率）、目标函数（L1/SSIM/LPIPS/alpha/spill/几何）
5. hooks（验证、早停、存档、日志、可选加密）
6. `Trainer.run()` → 最终模型 + `history.json`

评测是独立命令（`avatar eval`），不参与训练循环；这样训练可复现、评测可换口径。
