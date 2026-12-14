"""`Avatar.load(dir)`：只读 `profile.yaml` + `model/` 就能渲染。

这是"可执行产物"的入口：调用方不需要知道 `configs/`、不需要拼 `models/<s>/<w>`、
不需要猜 mask 口径——所有约定都在目录里。

```python
from live3dgsavatar.avatar import Avatar
av = Avatar.load("avatars/user1/avatar-v1")
av.gaussians          # GaussianAvatar（切空间参数）
av.render(weight)     # 与 core.render.render_frame 同样的形状约定
av.profile            # 只读契约
```
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from ..core.avatar import AvatarConfig
from ..core.io import load_ply
from ..core.render import SimpleRasterizer, render_frame
from ..core.types import Camera, Mesh
from .bundle import Bundle

__all__ = ["Avatar"]


@dataclass
class Avatar:
    """一个加载好的 avatar。"""

    bundle: Bundle
    config: AvatarConfig
    gaussians: object
    runtime: dict
    device: str = "cpu"
    #: 这次加载的是哪个模型（`profile.selected` 或显式 `model=`）。
    stage: str = ""

    @classmethod
    def load(cls, path: str | Path, *, stage: str | None = None,
             device: str | torch.device = "cpu") -> "Avatar":
        bundle = Bundle.open(Path(path))
        entry = bundle.model_entry(stage)
        ply = bundle.root / str(entry.get("file", ""))
        if not ply.is_file():
            raise FileNotFoundError(
                f"{bundle.root} 不完整：缺 {ply.relative_to(bundle.root)}")
        config = AvatarConfig.from_dict(bundle.profile.structure)
        gaussians = load_ply(ply, config=config, device=device)
        runtime = dict(bundle.profile.runtime or {})
        return cls(bundle=bundle, config=config, gaussians=gaussians,
                   runtime=runtime, device=str(device),
                   stage=str(entry["stage"]))

    # ------------------------------------------------------------ 便捷 --

    @property
    def profile(self) -> dict:
        return (self.bundle.profile.to_dict()
                if self.bundle.profile is not None else {})

    @property
    def mask_spec(self) -> dict:
        """该模型所属阶段的 mask 口径。"""
        spec = (self.bundle.profile.mask_for(self.stage)
                if self.bundle.profile is not None else {})
        return dict(spec or {"kind": "surface", "dilate": 16})

    def render(self, weight: torch.Tensor, mesh: Mesh,
               camera: Camera, *, background: float = 0.0,
               rasterizer: SimpleRasterizer | None = None):
        """渲染一帧（单/多 batch 由 `mesh`/`weight` 的 batch 维决定）。"""
        bg = torch.full((1, 3, 1, 1), float(background),
                        dtype=torch.float32, device=self.device)
        return render_frame(self.gaussians, rasterizer or SimpleRasterizer(),
                            mesh, weight, camera, bg)
