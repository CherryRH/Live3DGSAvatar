# 074 full-mask fit 白色尖刺：实际是背面高斯 + 渲染模式不一致

## 先纠正之前的判断

用户指出白色高斯在正面渲染里明显可见，并没有被头发挡住。这个纠正是对的；
之前“白高斯被头发遮挡、只在 novel view 露出”的判断不成立。

074 的 images 来自原图与 fg_mask 的干净组合；问题不在 fg_mask，也不需要把
alpha 硬化或裁剪头/颈来作为首要修复。

## 直接证据

- 当前 `fit` 模板：`training.optimization.update_front_only: true`
  （`configs/fit_template.yaml`；profile 的 fit resolved 也是 true）。
- 训练/验证的 `ForwardBundle.from_setup` 把 `frontface=True` 传给
  `ForwardOptions`；训练/验证时 `frontface_gaussians` 会**剔除背面高斯**，
  `update_front_only` 还会把背面行 opacity 置 0、detach 梯度。
- 但 evaluation/showcase/GUI 默认没有启用这个 frontface：
  - `render_core` 只有显式 `--frontface` 才走 `frontface_gaussians`；
  - `render_showcase` 也只有 `--frontface` 才这样做；
  - `app/session.py` 的 `_frontface` 初始是 `False`。
- 当前 074 模型（2026-12-19 17:14，frame 108）：
  - 36 个高 opacity、浅色 scalp 高斯（base 30 个）；
  - 其中 20 个在 camera 8 是**背面高斯**，16 个是正面；
  - 同一帧、同一 camera 的对比：
    - 全高斯渲染（showcase/GUI 当前默认）：白色尖刺明显；
    - `frontface_gaussians` 后：白色尖刺基本消失。
  - 两张图已保存：
    - `tmp/inspect/current_cam8_00108_all.png`
    - `tmp/inspect/current_cam8_00108_front.png`

需要注意：frontface 只去掉“绑定面背向相机”的高斯。它在 camera 8 正面
（head yaw 0）能清掉白刺；但在 head yaw ±30° 等 novel pose，侧后方高斯
会变成正面高斯，frontface 不会隐藏它们，仍会看到残留白刺
（`tmp/inspect/frontface_yaw+30.png`）。这第二层是 074 训练 yaw 只有
±17°、长发背面/侧面未观测造成的，不是 fg_mask 问题。

白色尖刺就是这些**在训练前向中被 `update_front_only` 剔除的背面高斯**：
训练没有给它们梯度，模型当然不会学会用干净图片把它们压掉；展示/eval
却默认把它们渲染出来，所以看起来像“数据集里有离群白色高斯”。

## 为什么其他数据集干净

其他数据集也用 `update_front_only=true`。差异不在 fg_mask，而在于 074 的
背面/侧后 scalp 高斯更浅、更显眼；这和 074 的长发、训练 yaw 窄（camera 8
±17°、无后脑视角）有关。其他数据集的背面高斯更暗或不可见，所以同样的
渲染模式看不出问题。这不是数据标注损坏，而是“模型只训练正面，展示却渲染
所有面”的不一致。

## 修复方向

1. **先对齐渲染口径，不重训（解决正面 GT 视角的白刺）：**
   - eval 显式加 `--frontface`；
   - 更好的做法是让 eval/showcase/GUI 自动读取模型训练时的
     `update_front_only`，并用相同的 `frontface`。这样展示和训练/选模一致。
2. **如果要求全视角模型本身没有背面白高斯：**
   - 把 `training.optimization.update_front_only` 设为 false 重训，让背面
     高斯进入前向和损失；同时/或者增加训练 yaw 覆盖（074 只有 ±17°，
     且没有后脑相机）。这会改变训练契约，需要重新看指标和 360° 质量。
3. **不要在 074 数据上先做 hard-alpha / head-crop 修复**：这些不是当前白刺的
   直接原因；之前的软 alpha/白底判断应撤回。

## 当前模板/模型

用户当前 fit 模板已关闭 color smooth、post-step color diffuse，并限制 scale；
白刺仍在。这和“背面高斯不参与训练”完全一致。本次只记录诊断和渲染口径，
不改用户模板、数据集或模型。
