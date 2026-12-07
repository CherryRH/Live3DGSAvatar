# 模型家族与任务边界

本文件定义“训练什么”，不记录实验数值与路线。参数见 [`CONFIG.md`](CONFIG.md)，
入口见 [`TRAINING.md`](TRAINING.md)。

## 1. 家族

| 家族 | 拓扑 | mask | 初始权重 | 扩展 | 入口 |
|---|---|---|---|---|---|
| `rgb` | 纯 FLAME 头 | full | UV 从零 | 无 | `train_rgb.sh` |
| `base` | 纯 FLAME 头 | surface | UV 从零 | 无 | `train_base.sh` |
| `avatar` | 纯 FLAME 头 | surface | UV 从零 + 修复图 | 无 | `train_avatar.sh` |
| `unified` | FLAME 头 + 静态躯干 | full | `avatar` 头 + 躯干初始化 | torso；hair 预留 | `train_unified.sh` |
| `growth` | 纯 FLAME 头 + 自由肩壳 | full | 纯头模型 + 颈根环出生 | torso（free） | `train_growth.sh` |

家族定义在 `configs/models.yaml`，是拓扑、默认 mask 与扩展能力的唯一来源。
`rgb` 是最简全图对照，不参与躯干扩展。

## 2. 三个语义类

| 部分 | 跟头姿 | 跟表情 | 当前承载 |
|---|---|---|---|
| 头/脸皮肤 | 是 | 是 | FLAME 绑定 + 约简 blendshape |
| 大体积头发 | 是（刚性） | 否 | 尚未实现；需要 head-rigid 绑定 |
| 躯干/肩/衣服 | 否 | 否 | `growth` 自由肩壳；`unified` 静态段 |

“跟头姿但不跟表情”是头发与皮肤的关键区别。现有绑定只有两种：

- FLAME 绑定：跟头姿，也被表情基驱动；
- `detached`：世界坐标，完全不动，不跟头。

因此不能用现有两种绑定冒充头发。`unified` 的 `hair` 块目前只是接口声明，
`enabled=true` 会被拒绝，直到 head-rigid 绑定实现。

## 3. 统一模型

`unified` 是**一个高斯集、一套复合拓扑、一次渲染**：

- 头段绑 FLAME，由 `avatar` 的权重初始化；
- 躯干段绑静态子网格，形变基清零，默认几何精确冻结（每步写回快照）；
- 归属按绑定段划分（头 / 静态段），只影响损失归一化与配额，不限制高斯绘制位置；
- 视角语义是整体旋转；躯干不随头姿变化。

它不是：

- 不是“头 + 大头发 + 躯干”的完整模型；大头发仍是下一阶段；
- 不是“把 surface 头模型直接放大到全图”；躯干必须来自单独的初始化；
- 不是语义分割模型；领口归属仍需要 garment/region 信息，不能只靠 FLAME 面表。

## 4. 领口归属

`surface` 是几何范围，不是“皮肤/衣服”的语义边界。`avatar` 的 surface 头层里
会包含少量领口/上胸；`growth` 的自由肩壳也会覆盖领口。原样叠加时，头一转，
头层领口会跟着走，自由肩壳领口不动，表现为分层/白边。

处理原则：**领口优先归肩壳**。需要时用 garment/region 信息裁掉头层里的布料
高斯，或重新训练只含皮肤/颈的头层；颈部皮肤的裂缝单独处理，不与领口漂移混为
一谈。
