"""列出 / 解析 `avatars/` 下的可渲染模型（GUI 与脚本共用）。

一个 avatar 包 = `<avatars_dir>/<subject>/<name>/profile.yaml` + `models/`。
GUI 的三级选择就是 `subject → name → stage`；`stage` 缺省用 `profile.selected`
（即该 avatar 当前头层）。

这里只做**发现与解析**，不加载 GPU 模型；加载在 `load` 模块 / app 会话里。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from .profile import PROFILE_NAME, read_profile

__all__ = ["AvatarRef", "avatars_root", "default_stage", "list_avatars",
           "resolve_avatar"]

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class AvatarRef:
    """一个可渲染的 avatar 包（不加载模型）。"""

    subject: str
    name: str
    root: Path
    profile: dict

    # ------------------------------------------------------------ 派生 --

    @property
    def dataset(self) -> str:
        """驱动用数据集名（默认与 subject 同名）。"""
        return str((self.profile.get("dataset") or {}).get("name")
                   or self.subject)

    @property
    def stages(self) -> tuple[str, ...]:
        return tuple(str(m.get("stage")) for m in (self.profile.get("models") or []))

    @property
    def selected(self) -> str:
        return str(self.profile.get("selected") or "")

    @property
    def structure(self) -> dict:
        return dict(self.profile.get("structure") or {})

    @property
    def mask(self) -> dict:
        """所选阶段的 mask；旧包回退到全局 mask。"""
        masks = self.profile.get("masks") or {}
        spec = masks.get(self.selected)
        if not spec:
            spec = self.profile.get("mask")
        return dict(spec or {})

    def entry(self, stage: str | None = None) -> dict:
        target = stage or self.selected
        for item in (self.profile.get("models") or []):
            if str(item.get("stage")) == str(target):
                return dict(item)
        raise KeyError(
            f"{self.root} 没有阶段 {target!r} 的模型；可用：{list(self.stages)}")

    def model_file(self, stage: str | None = None) -> Path:
        return self.root / str(self.entry(stage).get("file", ""))

    def to_dict(self) -> dict:
        return {"subject": self.subject, "name": self.name,
                "stages": list(self.stages), "selected": self.selected,
                "dataset": self.dataset}


def avatars_root(cfg) -> Path:
    from ..config import repo_root

    raw = str(cfg.get("paths.avatars_dir") or "avatars")
    path = Path(raw)
    return path if path.is_absolute() else repo_root() / path


def default_stage(ref: AvatarRef, stage: str | None = None) -> str:
    """`stage` 缺省 = `profile.selected`；再缺省 = 最后一个阶段。"""
    if stage:
        if stage not in ref.stages:
            raise ValueError(
                f"{ref.subject}/{ref.name} 没有阶段 {stage!r}；可用：{list(ref.stages)}")
        return stage
    if ref.selected:
        return ref.selected
    if ref.stages:
        return ref.stages[-1]
    raise ValueError(f"{ref.root} 还没有任何模型（models 为空）")


def list_avatars(cfg) -> list[AvatarRef]:
    """扫描 `avatars/<subject>/<name>/profile.yaml`，跳过坏包（记 warning）。"""
    root = avatars_root(cfg)
    if not root.is_dir():
        return []
    out: list[AvatarRef] = []
    for subject_dir in sorted(root.iterdir(), key=lambda p: p.name):
        if not subject_dir.is_dir() or subject_dir.name.startswith("."):
            continue
        for name_dir in sorted(subject_dir.iterdir(), key=lambda p: p.name):
            if not name_dir.is_dir() or name_dir.name.startswith("."):
                continue
            profile_path = name_dir / PROFILE_NAME
            if not profile_path.is_file():
                continue
            try:
                profile = read_profile(profile_path).payload
            except (OSError, ValueError) as exc:
                log.warning("跳过坏 avatar 包 %s：%s", name_dir, exc)
                continue
            out.append(AvatarRef(subject=subject_dir.name, name=name_dir.name,
                                 root=name_dir, profile=profile))
    return out


def resolve_avatar(cfg, subject: str, name: str) -> AvatarRef:
    """按 subject/name 找包；找不到时把可用列表带进错误信息。"""
    root = avatars_root(cfg)
    path = root / str(subject) / str(name)
    profile_path = path / PROFILE_NAME
    if not profile_path.is_file():
        available = ", ".join(f"{r.subject}/{r.name}" for r in list_avatars(cfg)) or "（空）"
        raise FileNotFoundError(
            f"找不到 avatar：{path}\n        可用：{available}")
    return AvatarRef(subject=str(subject), name=str(name), root=path,
                     profile=read_profile(profile_path).payload)
