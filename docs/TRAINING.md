# 训练

## 1. 两个阶段

| 阶段 | 输入 | 产物 | 说明 |
|---|---|---|---|
| `fit`（含自动初始化） | fit 模板结构/`init:` + 数据 | `stages/00-init/` 起点 + `models/model_fit.ply` | 自动建包、UV 绑定初始化，再训练稳定头层 |
| `repair` | fit 模型 + 修复图 | `models/model_repair.ply` | 大角度补全（低 lr + 修复图混采） |

依赖是**填坑式**：`fit` 是第一个阶段（自动初始化），`repair → fit`，都在同一个
avatar 里；不接受从别的 avatar 借头层（要复用就 `copy` 整个 avatar）。
`repair` 对不存在的 avatar 不能自行初始化。

## 2. 命令

```bash
./avatar.sh train avatars/user1/avatar --stage fit [--config /tmp/my_fit.yaml]
./avatar.sh repair avatars/user1/avatar [--force]
./avatar.sh train avatars/user1/avatar --stage repair [--config /tmp/my_repair.yaml]
# 省略 --stage 时使用 configs/system.yaml 的 avatar.default_stage（当前 fit）
./avatar.sh train avatars/user1/avatar
```

`train` 成功后默认自动评测该阶段一次（`stratified` 200 帧，产物进
`eval/<stage>/<run>/`）；`--no-eval` 关闭，`--eval-frames N` 覆盖帧数。
评测失败只打印警告、不回滚已登记的模型。

- 阶段已训练时 `train` 会拒绝；重训用 `--force`（删旧）或先
  `copy --reset-from <stage>`（保留旧版本）。**没有步数续训**：步数由早停决定。
- `--config` 是用户复制模板后修改的完整参数文件；训练参数只走模板 + 该文件。
- `fit` 的目标目录不存在时会自动创建 avatar、写入 profile（含 structure/masks）
  并生成内部起点；`--dataset` 可覆盖默认的数据集名（默认取路径里的 subject）。

## 3. 参数

- 阶段模板：`configs/{fit,repair}_template.yaml`，是**完整默认值**。
- 初始化方式（球/盘、尺度、opacity）是 fit 参数：`fit_template.yaml::init`。
- 形状（tex/D/K/MLP/SH）显式在 `fit_template.yaml::structure`，首次 fit 写进
  `profile.structure`；repair 继承，不自行初始化。
- 模板按 `training` / `supervision` / `regularization` 分域；正则里再按参数域
  组织，并区分 `loss`（有梯度）、`constraint`（硬投影）与 `post_step`（原地更新）。
  字段与默认值见 [`CONFIG.md`](CONFIG.md)。
- 完整取值顺序见 [`CONFIG.md`](CONFIG.md)。

## 4. 训练内部

`pipeline/train_head.py::run_settings(settings, ctx, cfg)`：

1. 场景/相机/拓扑（`data.scene.load_scene`）
2. 模型起点：`init_ply`（fit）或 fit 模型（repair）
3. 样本源（全量帧 + 可选修复帧混采）、预取
4. 参数计划（冻结/学习率）、目标函数（L1/SSIM/LPIPS/alpha/几何；实验性 spill 代码保留但默认关闭）
5. hooks（验证、早停、存档、日志、可选加密）
6. `Trainer.run()` → 最终模型 + `history.json`

评测是独立命令（`avatar eval`），不参与训练循环；这样训练可复现、评测可换口径。
