# 生长模型（growth）

> 路线计划与当前进度见 [GROWTH_PLAN.md](GROWTH_PLAN.md)。

`growth` 从已收敛的纯头模型出发，用颈根环按图像向下铺出肩/衣领自由高斯；
一次渲染，头部保持冻结。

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
- `ring_arc_deg` 控制铺面弧段：默认 220° 只铺前向布面，360° 为旧整圈；
- 宽度由该行 GT 前景的左右极值换算；
- 只在画面内、有前景的行出生；
- 每个采样点是一个切向/竖向面片，颜色取参考帧中位。

自由高斯不占 UV texel，`face_id=-1`；`Binding.detached` 把 `xyz` 当世界坐标，
不参与形变。躯干因此不跟头、不跟表情。

### Step 1：固定初始曲面

`train_growth.yaml` 的 `growth.surface_fixed=true` 时，出生后的
`xyz/scaling/rotation` 用 `ParamSnapshot` 每步写回，只训练颜色/透明度。
这样躯干就是一张**固定的初始曲面**：颈根环边界 + 逐环下垂的肩部形状，
用来先验证视觉闭环和侧视轮廓；Step 2 再把这张曲面参数化为可学习形态。

## 3. 训练

```bash
bash train_growth.sh --subject <对象> --init-work avatar
```

区域掩码缺失时训练会自动补全（`data/build/ensure.py`）。

- 头部整块钉死（`ParamSnapshot`，不是只清梯度）；
- Step 1 固定曲面时，自由行几何也整块钉死，只训颜色/透明度；
- 其余情况自由行每步拉回出生点半径内；
- 形变基列清零；
- 区域 L1 读 `datasets/<对象>/region_masks.npz`；
- 新视角监督关闭（spill 的判据是 FLAME 表面，会把躯干判成溢出）；
- 视角按整体旋转。

## 4. 限制

- 一层前表面，侧视会露馅（没有厚度/背面）；
- 只按参考帧一次性出生，没有按残差继续出生；
- 躯干深度是椭圆外推，不是观测；
- 接缝按参考姿态对齐，极端头姿仍有缝。

当前实现只做 2.5D 前表面，不追求躯干 3D。
