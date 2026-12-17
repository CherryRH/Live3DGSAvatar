"""从参照仓库取出模板几何与相机参数，适配成本项目的 `Mesh` / `Camera`。

**用途**：数据集（INSTA 格式）里的网格顶点是 tracker 已经算好的世界空间顶点，
本项目需要的只是「拓扑 + UV + 顶点 + 相机」。这里把参照仓库的加载逻辑薄封装一次，
避免在多个脚本里重复。

**层次**：这是**数据层**（`data/`）。`core/` 不允许依赖参照仓库，
也不允许 import 本模块 —— 它只接受显式传入的 `Mesh` / `Camera` / 张量。

**为什么经由参照仓库**：INSTA 数据集的读取（3DMM 参数、相机、mesh 顶点）
目前复用参照实现的 `FLAMEDataset` 与 FLAME 模板，避免重复实现。
将来若自研数据层，只需替换本模块，上层（脚本 / GUI 后端）不用改。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from live3dgsavatar.config import (Config, load_config, repo_root,
                                   resolve_data_dir)

from . import flame_topology



@dataclass
class Scene:
    """渲染一帧所需的全部输入。

    **设备契约**：所有张量（`frames` 里的、拓扑、相机）都在 `load_scene(device=...)`
    指定的同一设备上。调用方直接把它们组成 `Mesh`/`Camera` 即可，
    **不需要也不应该**再逐个 `.to(device)` —— 漏掉任何一个都会触发
    「indices should be either on cpu or on the same device」这类错误。
    """

    frames: list                      # list[dict]，每个含 mesh / blend_weight
    faces: torch.Tensor               # [F,3] int32
    uvs: torch.Tensor                 # [Vuv,2]
    uv_faces: torch.Tensor            # [F,3] int32
    K: torch.Tensor                   # [3,3] float32
    R: torch.Tensor                   # [3,3]
    T: torch.Tensor                   # [3]
    width: int
    height: int
    #: 数据集**总共**多少帧（可能大于已载入的 `len(frames)`）
    dataset_frames: int = 0
    #: 逐帧内参（可选）。"每帧裁剪框不同"的数据源需要它；
    #: 数据集是固定相机，保持 ``None`` 即可。
    K_list: list | None = None
    #: 逐帧 world→camera（可选）。多相机拼成一个训练序列时，每帧用自己
    #: 的相机；固定相机数据保持 ``None``。
    w2c_list: list | None = None
    #: 复合拓扑里的**静态段**（合并模型才有）：`StaticLayer` 或 None。
    #: 头转类渲染（showcase / GUI 视角）只拿到 FLAME 顶点，要把它接回去。
    static: object | None = None
    #: 这个模型有没有**身体**（视角要整体旋转）。复合拓扑靠 `static` 判断；
    #: 生长模型没有静态子网格，但躯干是"自由高斯"（`detached`），同样要整体转。
    #: 由载入模型的一侧显式置位（见 `tracking.view_turn.mark_body`）。
    body_rotation: bool = False

    @property
    def num_frames(self) -> int:
        """已载入的帧数。"""
        return len(self.frames)

    @property
    def total_frames(self) -> int:
        """数据集总帧数；未载入的帧无法访问。"""
        return self.dataset_frames or len(self.frames)

    def append_static(self, verts, index=None):
        """把静态段接在顶点末尾 `[B,V,3]`；普通模型原样返回。

        `PoseDriver.turn()` 只返回 FLAME 顶点，而合并模型的 `faces` 是复合的
        （FLAME + 躯干）。不接回去，面表就会索引到越界顶点（CUDA 断言）。

        `index` 是当前**数据集帧号**：静态层若有 `torso_pose.npz`/`poses`，
        必须按该帧取躯干的体态（否则前端/评测会用参考帧躯干，头动了、躯干
        没跟）。训练侧 `ManifestSource` 本来就走 `vertices_for(i)`，这里补上。
        """
        if self.static is None:
            return verts
        layer = self.static
        n_static = int(layer.num_verts)
        # `frames[0]["mesh"]` 是 [V,3]，V 在 dim0；它是**已接静态段的复合帧**
        # （load_scene 里 append_to 过），所以 FLAME 段 = V - n_static。
        v_all = int(self.frames[0]["mesh"].shape[0]) if self.frames else 0
        v_flame = v_all - n_static if v_all > n_static else 5023
        if verts.shape[1] >= v_all > 0:
            return verts          # 已经是复合网格，别重复接
        head = (verts[:, :v_flame].detach().cpu().numpy()
                if verts.shape[1] >= v_flame else None)
        if getattr(layer, "skin_weights", None) is not None:
            base = torch.from_numpy(layer.verts).to(verts.device, verts.dtype)
            w = torch.from_numpy(layer.skin_weights).to(
                verts.device, verts.dtype)
            idx = torch.from_numpy(layer.skin_head_indices).to(verts.device)
            ref = torch.from_numpy(layer.skin_ref).to(verts.device, verts.dtype)
            delta = verts[:, idx, :] - ref.unsqueeze(0)
            cols = (torch.arange(layer.num_verts, device=verts.device)
                    % int(idx.numel()))
            sv = base.unsqueeze(0) + w.unsqueeze(0).unsqueeze(-1) * delta[
                :, cols, :]
            return torch.cat([verts, sv], dim=1)
        w = int(getattr(layer, "weld_count", 0))
        sv = torch.from_numpy(
            layer.vertices_for(index, head=head)[w:]).to(
            verts.device, verts.dtype)
        if sv.ndim == 2:
            sv = sv.unsqueeze(0).expand(verts.shape[0], -1, -1)
        return torch.cat([verts, sv], dim=1)

    def frames_tensor(self, idx: list[int], device: str | None = None):
        """按索引取网格顶点，堆成 `[B, V, 3]`。

        `device=None` 表示**跟随 Scene 自身**（帧数据已在目标设备上）。
        显式传 `device` 仍支持，用于 `render_test` 这类需要强制指定的场景。
        """
        out = torch.stack([self.frames[i]["mesh"] for i in idx])
        return out if device is None else out.to(device)

    def intrinsics(self, idx: list[int], device: str | None = None):
        """按索引取内参，堆成 `[B,3,3]`（无逐帧内参时广播同一份）。"""
        if self.K_list is None:
            out = self.K.unsqueeze(0).expand(len(idx), 3, 3).clone()
        else:
            out = torch.stack([self.K_list[i] for i in idx])
        return out if device is None else out.to(device)

    def weights_tensor(self, idx: list[int], device: str | None = None):
        """按索引取驱动参数，堆成 `[B, D]`（`device=None` 跟随 Scene）。"""
        out = torch.stack([self.frames[i]["blend_weight"] for i in idx])
        return out if device is None else out.to(device)


def load_scene(
    config: Config | None = None,
    frames: int | None = None,
    subject: str | None = None,
    device: str | None = None,
    data_dir: Path | None = None,
    frame_offset: int = 0,
    static_mesh: Path | None = None,
) -> Scene:
    """加载模板几何、相机与若干帧的网格顶点。

    所有路径与切分来自配置（`configs/system.yaml`），**本模块不含任何硬编码路径**。

    Args:
        config: 配置对象；``None`` 时用 `load_config()` 读仓库根的 configs/
        frames: 取前多少帧；``None`` 用 `render.frames`；``-1`` 表示全部
        subject: 覆盖 `subject`（人物名，同时是模型的一级目录名）
        device: 目标设备；``None`` 用 `runtime.device`（``cpu`` 便于无 GPU 自检）
        data_dir: 直接指定数据集目录。**用任意数据集驱动**时走这里 ——
            此时 `subject` 只决定模型路径，数据路径与它解耦
        static_mesh: 可选，`StaticLayer` 的 npz（`static_mesh.npz`）。
            给了就把这段**逐帧不变**的子网格接在 FLAME 顶点后面，返回的
            `Scene` 是"复合拓扑"（`faces`/`uv_faces` 已偏移）。分层模型合并成
            一个 work 后靠它一次渲染两层（见 `data/static_layer.py`）。
    """
    cfg = config or load_config()
    if subject is not None:
        cfg.set("subject", subject)
    if device is None:
        device = str(cfg.get("runtime.device", "cuda"))

    data_dir = Path(data_dir) if data_dir is not None else resolve_data_dir(cfg)
    if not data_dir.exists():
        raise FileNotFoundError(
            f"数据集目录不存在：{data_dir}\n"
            f"（由 paths.data_dir 显式给出，或 "
            f"paths.data_root={cfg.get('paths.data_root')} + subject={cfg.subject} 推出）")

    manifest = data_dir / MANIFEST_NAME
    if manifest.exists():
        scene = _load_from_manifest(cfg, data_dir, manifest, frames, device,
                                    frame_offset)
    elif (data_dir / "checkpoint").is_dir():
        scene = _load_from_checkpoint(cfg, data_dir, frames, device,
                                      frame_offset)
    else:
        raise FileNotFoundError(
            f"数据集格式无法识别：{data_dir}\n"
            f"需要 {MANIFEST_NAME}（自包含清单），或 checkpoint/（每帧 3DMM 参数）。\n"
            "数据集格式见 configs/ 与 scripts/build_dataset.py。")
    if static_mesh is None:
        # 配置指向的模型 work 若带静态子网格（合并模型），默认就用它 ——
        # 这样"载入合并模型"在任何入口（渲染测试 / GUI / 评测）都自动拿到
        # 复合拓扑，不需要每个脚本各自传一遍。
        static_mesh = static_mesh_from_config(cfg)
    if static_mesh is not None:
        raise SystemExit(
            "[error] 复合拓扑（static_mesh / 躯干）已隔离到 experiments/torso；"
            "内核只支持纯头 avatar")
    _warn_if_images_missing(data_dir, cfg)
    return scene


def static_mesh_from_config(cfg: Config) -> Path | None:
    """复合拓扑已隔离（`experiments/torso`）；内核不再自动挂躯干。"""
    return None


def _append_static_layer(scene: Scene, path: Path) -> Scene:  # pragma: no cover
    raise SystemExit(
        "[error] 复合拓扑（static_mesh / 躯干）已隔离到 experiments/torso；"
        "内核只支持纯头 avatar")


# ------------------------------------------------------- checkpoint 格式 --


def _load_from_checkpoint(
    cfg: Config,
    data_dir: Path,
    frames: int | None,
    device: str,
    frame_offset: int = 0,
) -> Scene:
    """参照格式：`<subject>/{images,checkpoint}/`，每帧一个 `.frame`。

    需要跑 FLAME 前向把 3DMM 参数变成网格顶点 —— 由本项目自己的
    `flame_model.FlameModel` 完成（不依赖任何外部仓库）。
    """
    from .checkpoint_loader import CheckpointDataset

    topo = _flame_topology(cfg, device)
    ds = CheckpointDataset(data_dir)
    total = len(ds)
    start = max(0, int(frame_offset))
    n = total - start if frames is None or frames < 0 else min(int(frames),
                                                              total - start)
    if n <= 0:
        raise ValueError(f"frame_offset={frame_offset} 越界（总帧数 {total}）")

    flame = _flame_model(cfg)
    out = []
    for i in range(start, start + n):
        mesh, weight = ds.mesh_and_weight(i, flame)
        out.append({"mesh": mesh.to(device), "blend_weight": weight.to(device),
                    "index": int(i)})

    if not out:
        raise ValueError(f"{data_dir.name} 里没有可用帧（frames={frames}）")

    _check_manifest_contract(cfg, out, topo)
    return Scene(
        frames=out,
        faces=topo["faces"],
        uvs=topo["uvs"],
        uv_faces=topo["uv_faces"],
        K=ds.camera_K.to(device),
        R=ds.camera_R.to(device),
        T=ds.camera_T.to(device),
        width=int(ds.img_size[0]),
        height=int(ds.img_size[1]),
        dataset_frames=total,
    )


#: FLAME 前向模型（进程内缓存：加载 50 MB pickle 不便宜）
_FLAME_MODEL: dict | None = None


def _flame_model(cfg: Config):
    """取（并缓存）`FlameModel`。只在 checkpoint 格式下才需要。"""
    global _FLAME_MODEL
    if _FLAME_MODEL is None or _FLAME_MODEL.get("dir") != _flame_dir(cfg):
        from .flame_model import FlameModel  # noqa: PLC0415

        _FLAME_MODEL = {"dir": _flame_dir(cfg),
                        "model": FlameModel(_flame_dir(cfg))}
    return _FLAME_MODEL["model"]


# --------------------------------------------------------- manifest 格式 --

#: 自包含清单的文件名。存在它时走 manifest 分支，不需要 FLAME 文件。
MANIFEST_NAME = "render_inputs.npz"

#: FLAME 资产目录（本项目自带）
_FLAME_DIR_REL = "data/FLAME2020"


def _flame_dir(cfg: Config) -> Path:
    """FLAME 资产目录：`<repo>/data/FLAME2020`（可用 `paths.flame_dir` 覆盖）。"""
    explicit = cfg.get("paths.flame_dir")
    if explicit:
        p = Path(str(explicit))
        return p if p.is_absolute() else (repo_root() / p)
    return repo_root() / _FLAME_DIR_REL


def _cache_dir(cfg: Config) -> Path:
    """拓扑缓存目录：`<output_dir>/cache`（已 gitignore）。"""
    out = cfg.get("paths.output_dir") or (repo_root() / "output")
    return Path(str(out)) / "cache"


def _flame_topology(cfg: Config, device: str) -> dict:
    """取 FLAME 拓扑（`faces`/`uvs`/`uv_faces`），放到 `device`。

    缓存以 CPU 为准、每次调用再搬设备（否则"先 cuda 后 cpu"会拿到错设备）。
    """
    return flame_topology.load(_flame_dir(cfg), _cache_dir(cfg), device)


def _load_from_manifest(
    cfg: Config,
    data_dir: Path,
    manifest: Path,
    frames: int | None,
    device: str,
    frame_offset: int = 0,
) -> Scene:
    """manifest 格式：`render_inputs.npz` 已算好逐帧 `mesh` / `blend_weight`。

    字段约定（见数据集 README）::

        mesh          [N, V, 3]   世界空间网格顶点
        blend_weight  [N, D]      驱动参数
        K [3,3], w2v [4,4], width, height
        names         [N]         帧名，与 images/ 对应

    好处：**不需要 3DMM 参数、不需要 FLAME 前向、不需要 chumpy**。
    拓扑（面表/UV）仍从 FLAME 资产取，但只取一次、与帧无关。
    """
    import numpy as np  # noqa: PLC0415

    topo = _flame_topology(cfg, device)

    with np.load(manifest, allow_pickle=False) as d:
        missing = [k for k in ("mesh", "blend_weight", "K", "w2v", "width", "height")
                   if k not in d.files]
        if missing:
            raise ValueError(
                f"{manifest.name} 缺少字段 {missing}；"
                f"实际含 {(list(d.files))}")

        meshes = d["mesh"]
        weights = d["blend_weight"]
        total = int(meshes.shape[0])
        if weights.shape[0] != total:
            raise ValueError(
                f"mesh 帧数 {total} 与 blend_weight 帧数 {weights.shape[0]} 不一致")

        start = max(0, int(frame_offset))
        n = total - start if frames is None or frames < 0 else min(int(frames),
                                                                  total - start)
        if n <= 0:
            raise ValueError(
                f"frame_offset={frame_offset} 越界（总帧数 {total}）")
        out = [
            {"mesh": torch.from_numpy(meshes[i].astype(np.float32, copy=True)).to(device),
             "blend_weight": torch.from_numpy(weights[i].astype(np.float32, copy=True)).to(device),
             "index": int(i)}
            for i in range(start, start + n)
        ]

        K = torch.from_numpy(np.asarray(d["K"], dtype=np.float32).copy()).to(device)
        w2v = np.asarray(d["w2v"], dtype=np.float32)
        R = torch.from_numpy(w2v[:3, :3].copy()).to(device)
        T = torch.from_numpy(w2v[:3, 3].copy()).to(device)
        # 可选逐帧相机：`K_frames [N,3,3]` 与 `w2c_frames [N,4,4]`。
        # 现有单相机数据没有这两项；特殊多相机单目数据集用它们把每帧的
        # 真实相机带进来，不能把不同相机都当 camera8 用。
        K_frames = d["K_frames"] if "K_frames" in d.files else None
        w2c_frames = d["w2c_frames"] if "w2c_frames" in d.files else None
        if (K_frames is None) != (w2c_frames is None):
            raise ValueError(
                f"{manifest.name} 必须同时给出 K_frames 和 w2c_frames")
        K_list = w2c_list = None
        if K_frames is not None:
            K_frames = np.asarray(K_frames, dtype=np.float32)
            w2c_frames = np.asarray(w2c_frames, dtype=np.float32)
            if K_frames.shape != (total, 3, 3) or w2c_frames.shape != (total, 4, 4):
                raise ValueError(
                    f"{manifest.name} 的逐帧相机形状错误："
                    f"K_frames={K_frames.shape} w2c_frames={w2c_frames.shape}，"
                    f"应为 ({total},3,3) / ({total},4,4)")
            K_list = [torch.from_numpy(K_frames[i].copy()).to(device)
                      for i in range(start, start + n)]
            w2c_list = [torch.from_numpy(w2c_frames[i].copy()).to(device)
                        for i in range(start, start + n)]
        width = int(d["width"])
        height = int(d["height"])

    if not out:
        raise ValueError(f"{manifest.name} 里没有可用的帧（frames={frames}）")

    f0 = out[0]

    _check_manifest_contract(cfg, out, topo)

    return Scene(
        frames=out,
        faces=topo["faces"],
        uvs=topo["uvs"],
        uv_faces=topo["uv_faces"],
        K=K,
        R=R,
        T=T,
        width=width,
        height=height,
        dataset_frames=total,
        K_list=K_list,
        w2c_list=w2c_list,
    )


def _check_manifest_contract(cfg: Config, frames: list[dict], topo: dict) -> None:
    """加载后的契约自检（两种格式共用）。

    这些错误如果留到下游才暴露，报错会离根因很远：
    维度错在 MLP 的 `Linear` 里才炸；顶点数错会让 `face_id` 指向错误的面，
    表现为"模型错乱"，极难与其它问题区分。
    """
    f0 = frames[0]
    if f0["mesh"].dtype != torch.float32 or f0["blend_weight"].dtype != torch.float32:
        raise ValueError("mesh / blend_weight 应为 float32")

    d_expect = int(cfg.get("model.network.num_basis_in", 129))
    if int(f0["blend_weight"].numel()) != d_expect:
        raise ValueError(
            f"blend_weight 维度 {f0['blend_weight'].numel()} 与配置 "
            f"num_basis_in={d_expect} 不一致")

    v_actual = int(f0["mesh"].shape[0])
    v_index_max = int(topo["faces"].max())
    if v_index_max >= v_actual:
        raise ValueError(
            f"网格顶点数 {v_actual} 不足：FLAME 面表引用了顶点 {v_index_max}；"
            "通常是用了不同版本的 FLAME 资产，或数据集与模型不是同一套网格")


def _warn_if_images_missing(data_dir: Path, cfg: Config) -> None:
    """数据集原图用于 PSNR 的 GT；缺失时只在需要 GT 的场景下才会失败。

    这里只做**轻量提示**，不抛错 —— GUI 只渲染、不需要 GT。
    """
    sub = str(cfg.get("paths.image_subdir", "images"))
    img_dir = data_dir / sub
    if not img_dir.is_dir():
        import logging  # noqa: PLC0415

        logging.getLogger(__name__).info(
            "数据集原图目录不存在（%s）——只影响 PSNR 对比，不影响渲染", img_dir)
