# 生长模型（growth）

> 当前主线、已验证配置与最新结果见 [`GROWTH_STATUS.md`](GROWTH_STATUS.md)。

`growth` 从已收敛的纯头模型出发，头部冻结，肩/衣领用独立 seed 表达。

> **当前主线（E18–E24）**不是早期的 `binding_detached` 自由世界行，而是：
> 少量颈根/自适应 seed → detached 世界 rest → 每帧全局 `T_root` 基础跟随 →
> 独立 torso MLP（pose-only 9D）+ 独立基 → 一次渲染。
> 旧自由高斯路线仍保留为 `--head-residual` 之外的分支；不要把它和当前主线混读。

## 1. 与 unified 的差别

| 环节 | unified | growth |
|---|---|---|
| 头层 | `avatar` | 纯头模型（默认 `avatar`） |
| 躯干 | 静态子网格 + UV 绑定 | 颈根环铺出的自由高斯 |
| 躯干归属 | `face_id >= n_flame` | `binding_detached` |
| 头部训练 | 可继续训 | 默认整块冻结 |
| 几何 | 静态段可冻结/可动 | 自由高斯，有漂移锚 |
| 容量 | 配额腾挪 | 出生时定数 |

## 2. 出生

`growth/ring.py` 从 FLAME 网格的真实边界环（颈根）向下逐环采样：

- 截面是椭圆，前后厚度由颈根环推出；
- 宽度由该行 GT 前景的左右极值换算；
- 只在画面内、有前景的行出生；
- 每个采样点是一个切向/竖向面片，颜色取参考帧中位。

早期的自由高斯不占 UV texel，`face_id=-1`；`Binding.detached` 把 `xyz` 当世界坐标，
不参与形变（躯干不跟头）。当前主线的 root-follow 行同样是 detached，但通过
`follow_root` + `T_root` 获得基础跟随，再叠加独立 torso MLP 的局部变形。

## 3. 训练

```bash
bash train_growth.sh --subject <对象> --init-work avatar
```

区域掩码缺失时训练会自动补全（`data/build/ensure.py`）。

- 头部整块钉死（`ParamSnapshot`，不是只清梯度）；
- 自由行每步拉回出生点半径内；
- 形变基列清零；
- 区域 L1 读 `datasets/<对象>/region_masks.npz`；
- 新视角监督关闭（spill 的判据是 FLAME 表面，会把躯干判成溢出）；
- 视角按整体旋转。


### E6：头绑定残差行

`growth.head_residual.enabled=true` 时不追加 detached 自由行，而是在原
`avatar` 头层里选父行做 append-only split：

- 原头行用 `ParamSnapshot` 冻结 base + 基列，weight MLP 冻结；
- 新行继承父行的 FLAME 面/重心，因此跟头姿/表情；
- 新行只追加在末尾，不改变原行索引，不 prune 原行；
- 父行选择为颈根带 + 后脑/发区（`neck_mm/top_quantile/back_quantile`）；
- 新行共享冻结 MLP，先学颜色/不透明度/基；
- `--residual-basis-gain` 控制出生时继承父行基的比例（0=切断父行残差）；
- `--residual-energy/--residual-energy-start` 对残差基做不透明度加权能量；
- 可选 `--geo-*` 复用 `GeometrySpec`，但 `rows` 只含残差行；
- 可选 `--residual-scale-cap-mm/--residual-normal-cap-mm` 对残差行做硬尺度上限；
- 可选 `--residual-novel-view` + `--nv-*` 开启相机绕转的 spill 观测；
- E13 可选 `--residual-shoulder`：独立肩部表面，肩部行是 **detached 世界 rest**，
  逐帧共享一个由颈根环 Kabsch 得到的全局 `T_root`（基础跟随），不绑定任何
  FLAME 面，也不继承父行局部 TBN/残差基；位置/尺度/颜色独立出生；
  `--residual-max-abs-x-mm` 可把颈根残差限制在内侧，避免与肩部组重叠；
  `--residual-rows 0` 可完全关闭 neck residual，只保留独立/自适应 root 组。
  `T_root` 元数据写在 `model.ply.follow.npz` sidecar，随 promote 复制。
- E16 可选 `--residual-shoulder-adaptive`：从参考帧躯干前景/轮廓补独立
  root-follow 种子（边缘优先 + 网格补齐，`--residual-shoulder-stride` 控制密度）。
- E18 可选 `--residual-torso-mlp`：给 root-follow 躯干加独立小 MLP
  （`D → hidden → K`），与冻结 head MLP 分开；躯干基可训，几何仍冻结。
  torso MLP 状态写在 `model.ply.torso.npz` sidecar；`--residual-torso-pose`
  让输入额外吃 6D root rotation + translation（不混入表情量）。

这一模式没有 body rig，仍然只做头绑定；它是 2D 优先的折中，不解决
肩部应当跟随身体运动的问题。参数见 `configs/train_growth.yaml` 的
`growth.head_residual`，入口加 `--head-residual`。

## 4. 限制

- 当前 root 组仍是**单参考帧、单层前表面**，侧视/厚度仍是主要限制；
- 纹理高频受 seed 密度和固定 2.5mm 尺度限制；均匀加行已饱和；
- root rest 的 z std≈2.9cm、range≈19cm，空间凝实度不足；
- neck seam 暂缓；head 31.83，比有 neck 低约 0.1；
- `scaling/color_b` 裸开会导致变糊/异色，当前关闭；`rotation_b` 保留。
