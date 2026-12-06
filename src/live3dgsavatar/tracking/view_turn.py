"""观察视角的旋转语义：**转头** 还是 **整体旋转**。

同一组 yaw/pitch 在两套拓扑上含义不同，混用就会"看不到模型侧面"：

- **纯头模型**（拓扑只有 FLAME + 牙齿）：yaw/pitch 是**头转** —— 相机不动，
  顶点绕颈关节转（`PoseDriver.turn`），与数据集 GT 的语义一致。
- **复合拓扑模型**（FLAME + 静态躯干，即合并模型）：**整体旋转**（相机绕模型
  中心转），这是看 3D 质量用的视角；躯干保持不动。**渲染管线**（训练 novel
  view / 评测的“头相对躯干”渲染）另外用 `head_turn_enabled` 走骨骼头转
  （`PoseDriver` 的 neck LBS），实现头和躯干的相对运动而保持颈不断裂。
- 纯头模型：`HEAD`（RDF 一致的整头刚性转，`neck_skin=False`）；自由躯干/生长
  模型：`BODY`。GUI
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
    if getattr(scene, "static", None) is not None:
        # 复合拓扑：GUI/showcase 用相机绕模型（看 3D 质量）
        return BODY
    return BODY if bool(getattr(scene, "body_rotation", False)) else HEAD


def mark_body(scene, avatar) -> None:
    """载入模型后补一次"有身体"标记（生长模型没有静态子网格可判）。"""
    if scene is None or avatar is None:
        return
    if int(getattr(avatar, "num_detached", 0)) > 0:
        scene.body_rotation = True


def skinned_torso(scene) -> bool:
    """兼容旧调用：复合拓扑一律用 neck LBS（不再依赖蒙皮字段）。"""
    return getattr(scene, "static", None) is not None


def is_body_rotation(scene) -> bool:
    return rotation_scope(scene) == BODY


def head_turn_enabled(scene, driver) -> bool:
    """**渲染管线**（训练 novel view / 头相对躯干的渲染）是否用头转。

    - 纯头：用 RDF 一致的整头刚性转；
    - 复合拓扑（静态躯干）：用骨骼 neck LBS（`PoseDriver(neck_skin=True)`），
      实现头/颈相对躯干的运动且颈不断裂；
    - 自由躯干/生长模型：整体旋转，不用头转。
    """
    if driver is None:
        return False
    if getattr(scene, "static", None) is not None:
        return True
    return not is_body_rotation(scene)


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
