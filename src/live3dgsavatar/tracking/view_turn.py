"""观察视角的旋转语义：**转头** 还是 **整体旋转**。

同一组 yaw/pitch 在两套拓扑上含义不同，混用就会"看不到模型侧面"：

- **纯头模型**（拓扑只有 FLAME + 牙齿）：yaw/pitch 是**头转** —— 相机不动，
  顶点绕颈关节转（`PoseDriver.turn`），与数据集 GT 的语义一致。
- **复合拓扑模型**（FLAME + 静态躯干，即合并模型）：旧版是**整体旋转**
  —— 相机绕模型中心转。现在躯干顶部有蒙皮带（`StaticLayer.skin_weights`）：
  yaw/pitch 改为**骨骼旋转/头转** —— 头绕颈关节转、躯干不转、颈段按 FLAME
  权重变形，焊带跟着颈环走。没有蒙皮带的旧复合模型仍退回整体旋转。
- 判据：`scene.static is not None` 且 `static.skin_weights is not None`
  ⇒ `HEAD`（骨骼旋转）；否则有静态段 ⇒ `BODY`。GUI
（`app/session.py`）、渲染测试（`scripts/render_test.py`）、新视角监督
（`pipeline/render.py`）都从这里取语义，不允许各自再写一份 `if`。
"""

from __future__ import annotations

from live3dgsavatar.core.camera import orbit_w2c
from live3dgsavatar.core.types import Camera

__all__ = ["BODY", "HEAD", "head_turn_enabled", "is_body_rotation",
           "mark_body", "orbit_camera", "rotation_scope", "skinned_torso"]

HEAD = "head"
BODY = "body"


def rotation_scope(scene) -> str:
    """`"body"`（整体旋转）或 `"head"`（绕颈转头）。

    判据有两种来源，都表示"这个模型有身体"：

    - `scene.static is not None`：复合拓扑（合并模型，躯干是静态子网格）；
    - `scene.body_rotation`：生长模型（没有静态子网格，躯干是自由高斯）。
    """
    static = getattr(scene, "static", None)
    if static is not None:
        # 有蒙皮带：头/颈按骨骼转，躯干保持；没有蒙皮带：整体旋转。
        return HEAD if getattr(static, "skin_weights", None) is not None \
            else BODY
    return BODY if bool(getattr(scene, "body_rotation", False)) else HEAD


def mark_body(scene, avatar) -> None:
    """载入模型后补一次"有身体"标记（生长模型没有静态子网格可判）。"""
    if scene is None or avatar is None:
        return
    if int(getattr(avatar, "num_detached", 0)) > 0:
        scene.body_rotation = True


def skinned_torso(scene) -> bool:
    """静态段顶部是否带蒙皮带（决定 turn 是否做颈部蒙皮）。"""
    static = getattr(scene, "static", None)
    return static is not None and getattr(static, "skin_weights", None) is not None


def is_body_rotation(scene) -> bool:
    return rotation_scope(scene) == BODY


def head_turn_enabled(scene, driver) -> bool:
    """这次视角变化该不该用 `PoseDriver.turn`（头转）。

    复合拓扑一律不用：躯干是静态段，转头只会把它留在原地。
    """
    return driver is not None and not is_body_rotation(scene)


def orbit_camera(scene, verts, base_w2c, yaw_deg: float = 0.0,
                 pitch_deg: float = 0.0, *, device="cuda") -> Camera:
    """整体旋转：相机绕 `verts` 的质心转，返回该视角的相机。

    `verts` 应是**当前帧的完整网格**（复合拓扑已经是 FLAME + 静态段），
    这样转轴是整模型中心而不是头心 —— 只有头心转，躯干会慢慢移出画面。

    Args:
        scene: 取内参/分辨率
        verts: `[V,3]` 或 `[1,V,3]`，当前帧顶点（世界坐标）
        base_w2c: `[4,4]` 数据集相机
        yaw_deg / pitch_deg: 视角偏移（度）
        device: 输出设备的字符串
    """
    v = verts.reshape(-1, 3)
    center = v.mean(dim=0).detach().cpu()
    w2c = orbit_w2c(base_w2c, center, float(yaw_deg), float(pitch_deg))
    return Camera(K=scene.K, w2c=w2c.unsqueeze(0).to(device),
                  width=scene.width, height=scene.height).to(device)
