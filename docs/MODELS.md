# 模型

## 1. 纯头 avatar（内核唯一模型）

- 拓扑：FLAME 头，UV 绑定到 texel 网格；每个 texel 一个高斯。
- 形状（`profile.structure`）：`tex_size`、`num_basis_in`（D）、
  `num_basis_blend`（K）、`mlp_hidden`、`use_weight_proj`、`sh_degree`。
  形状在第一次 `fit` 自动初始化时从 `configs/fit_template.yaml::structure` 写入并定死，
  之后该 avatar 的所有模型自动按它训练/加载。
- 初始化（`configs/fit_template.yaml::init`）：球状（`init_scaling`）或盘状
  （`init_scale_tangent/init_scale_normal`）、`init_opacity`。
- 每个阶段一个模型文件：`models/model_<stage>.ply`（只读）。PLY 自描述结构，
  外部只信 `profile.yaml`。

## 2. 加载

```python
from live3dgsavatar.avatar import Avatar
avatar = Avatar.load("avatars/user1/avatar")            # profile.selected
avatar = Avatar.load("avatars/user1/avatar", stage="fit")
avatar.mask_spec                                        # profile.masks[stage]
```

`Avatar.load` 只读 `profile.yaml` + `models/model_<stage>.ply`，不读 `configs/`。

## 3. 已隔离的扩展路线

`unified`（静态躯干）与 `growth`（自由肩壳）在 `experiments/`，**不是内核机制**。
它们需要复合拓扑（头 + 躯干）与躯干资产（`experiments/torso/`），与当前
单拓扑模型不兼容。重新整合前不要在内核里恢复 `family`/`layer`/`torso` 分支。
