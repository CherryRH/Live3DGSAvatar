"""`profile.yaml`：一个 avatar 的唯一契约（只读）。

它回答四个问题，且是**唯一**回答它们的地方：

1. 这是什么（subject/name/创建时间/代码版本）；
2. 从哪来的（数据集指纹、初始化来源、修复图来源、stage 链）；
3. 训练用了什么参数（`stages[].resolved`，存**解析后**的结果，不重放优先级）；
4. 形状/口径/驱动约定（`structure` / `masks`（fit/repair 各一份）/ `runtime`）；
5. 产物在哪（`models[]` 指向 `models/model_<stage>.ply` 与摘要）。

为什么要有 schema 校验：`profile` 是运行期唯一入口，格式漂移的代价是"模型能加载
但行为悄悄变了"。这里只校验**结构**与**引用是否存在**，不校验业务语义。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

__all__ = ["PROFILE_NAME", "RESERVED_STAGES", "SCHEMA", "STAGES", "Profile",
           "read_profile", "write_profile"]

SCHEMA = "avatar/2"
PROFILE_NAME = "profile.yaml"

#: 阶段。`init` 只建包不产模型；其余每个阶段都有产物与评测。
#: `sample` 是 fit→repair 之间的非训练先验采样阶段。
STAGES: tuple[str, ...] = ("init", "fit", "sample", "repair", "extend")
#: 预留：热更新阶段（讨论中，接口先留）。
RESERVED_STAGES: tuple[str, ...] = ("hotfix",)

#: 允许出现在 `identity.name` 里的字符（目录名 = name）。
_NAME_OK = set("abcdefghijklmnopqrstuvwxyz"
               "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


@dataclass
class Profile:
    """一个 avatar 的自描述。`payload` 是落盘的字典，字段演进不影响旧包读取。"""

    payload: dict = field(default_factory=dict)

    # ------------------------------------------------------------ 基本信息 --

    @property
    def subject(self) -> str:
        return str(self.payload.get("identity", {}).get("subject", ""))

    @property
    def name(self) -> str:
        return str(self.payload.get("identity", {}).get("name", ""))

    @property
    def stages(self) -> list[dict]:
        return list(self.payload.get("stages") or [])

    @property
    def models(self) -> list[dict]:
        return list(self.payload.get("models") or [])

    def model(self, stage: str) -> dict | None:
        for item in self.models:
            if str(item.get("stage")) == str(stage):
                return item
        return None

    @property
    def selected(self) -> str:
        return str(self.payload.get("selected") or "")

    @property
    def model_file(self) -> str:
        """`selected`（当前头层阶段）模型的 PLY 相对路径（空 = 没有模型）。"""
        item = self.model(self.selected)
        return str(item.get("file", "")) if item else ""

    @property
    def structure(self) -> dict:
        """形状（tex/D/K/MLP/SH）；初始化参数不在这里（属阶段参数）。"""
        return dict(self.payload.get("structure") or {})

    @property
    def masks(self) -> dict:
        """阶段 mask 表：fit/repair（可选 sample）（kind=surface/head/full）。"""
        return {str(k): dict(v or {})
                for k, v in (self.payload.get("masks") or {}).items()}

    @property
    def mask(self) -> dict:
        """旧包（schema avatar/2 早期）的全局 mask；新包不再写这个键。"""
        return dict(self.payload.get("mask") or {})

    def mask_for(self, stage: str, default: dict | None = None) -> dict:
        """某个阶段的 mask 口径。

        优先级：`masks[stage]`（阶段契约）> 旧全局 `mask`（兼容）
        > 该阶段 resolved 的 mask > `default`。
        没有阶段专属记录时返回 `default`（没有则为空）。
        """
        spec = (self.payload.get("masks") or {}).get(str(stage))
        if isinstance(spec, dict) and spec:
            return dict(spec)
        # 旧包的全局 mask 是契约；resolved 只作最后兜底，避免旧包被
        # 历史上“训练用了模板 surface”的记录反向覆盖。
        legacy = self.payload.get("mask")
        if isinstance(legacy, dict) and legacy:
            return dict(legacy)
        entry = self.stage(stage) or {}
        resolved = entry.get("resolved") or {}
        spec = resolved.get("mask")
        if isinstance(spec, dict) and spec:
            return dict(spec)
        return dict(default or {})

    @property
    def runtime(self) -> dict:
        return dict(self.payload.get("runtime") or {})

    def stage(self, name: str) -> dict | None:
        for item in self.stages:
            if str(item.get("name")) == name:
                return item
        return None

    # ------------------------------------------------------------ 校验 --

    def validate(self) -> None:
        """结构校验；失败抛 `ValueError`（消息直接可执行）。"""
        _require(isinstance(self.payload, dict), "profile 顶层必须是 mapping")
        _require(str(self.payload.get("schema")) == SCHEMA,
                 f"schema 应为 {SCHEMA!r}，实际 {self.payload.get('schema')!r}"
                 "（旧包请用 git 里的历史版本加载）")
        ident = self.payload.get("identity") or {}
        _require(bool(ident.get("subject")), "identity.subject 不能为空")
        subject = str(ident.get("subject"))
        _require("/" not in subject and "\\" not in subject
                 and subject not in (".", "..") and not subject.startswith("."),
                 f"identity.subject 必须是普通目录名：{subject!r}")
        name = str(ident.get("name") or "")
        _require(bool(name), "identity.name 不能为空")
        bad = sorted(set(name) - _NAME_OK)
        _require(not bad, f"identity.name 含非法字符 {bad!r}（只允许字母数字._-）")
        _require(isinstance(self.payload.get("stages", []), list),
                 "stages 必须是列表")
        for item in self.payload.get("stages") or []:
            stage = str(item.get("name") or "")
            _require(stage in STAGES or stage in RESERVED_STAGES,
                     f"未知阶段 {stage!r}；允许 {STAGES}（预留 {RESERVED_STAGES}）")
            rel = str(item.get("dir") or "")
            if rel:                       # 旧/测试 payload 可以没有 dir
                _require(not Path(rel).is_absolute()
                         and ".." not in Path(rel).parts,
                         f"{stage}: stages[].dir 必须是 stages/ 下的相对路径，"
                         f"实际 {rel!r}")
        # 形状 / 口径 / 驱动约定：init 时写定，之后只读。
        structure = self.payload.get("structure")
        _require(isinstance(structure, dict) and bool(structure),
                 "structure 不能为空（形状在第一次 fit 自动初始化时写进 profile）")
        _require(int(structure.get("tex_size", 0) or 0) > 0,
                 "structure.tex_size 必须为正")
        masks = self.payload.get("masks")
        legacy_mask = self.payload.get("mask")
        _require(isinstance(masks, dict) and bool(masks)
                 or isinstance(legacy_mask, dict) and bool(legacy_mask),
                 "mask 不能为空：需要 masks（fit/repair）或旧全局 mask")
        if isinstance(masks, dict) and masks:
            for stage in masks:
                _require(str(stage) in ("fit", "sample", "repair"),
                         f"masks 只允许 fit/sample/repair，实际 {stage!r}")
            _require({"fit", "repair"} <= set(masks),
                     f"masks 必须同时给出 fit/repair，实际 {sorted(masks)}")
            for stage, spec in masks.items():
                _require(isinstance(spec, dict) and bool(spec),
                         f"masks.{stage} 不能为空")
                _require(str(spec.get("kind")) in ("surface", "head", "full"),
                         f"masks.{stage}.kind 只能是 surface/head/full，"
                         f"实际 {spec.get('kind')!r}")
                _require(int(spec.get("dilate", -1)) >= 0,
                         f"masks.{stage}.dilate 不能为负")
        if isinstance(legacy_mask, dict) and legacy_mask:
            _require(str(legacy_mask.get("kind")) in ("surface", "head", "full"),
                     "mask.kind 只能是 surface/head/full，实际 %r"
                     % (legacy_mask.get("kind"),))
            _require(int(legacy_mask.get("dilate", -1)) >= 0,
                     "mask.dilate 不能为负")
        runtime = self.payload.get("runtime")
        _require(isinstance(runtime, dict) and bool(runtime), "runtime 不能为空")
        models = self.payload.get("models")
        # `models` 可以为空：刚 init 的包、以及 `copy --reset-from` 出来的
        # 待训分支都属于这种状态；此时 `selected` 必须为空。
        _require(isinstance(models, list), "models 必须是列表")
        seen: set[str] = set()
        for item in models:
            stage = str(item.get("stage") or "")
            # 一阶段一模型：`fit`/`repair` 各一份；`hotfix-N` 可以有若干份
            _require(bool(stage), "models[].stage 不能为空")
            _require(stage not in seen, f"重复的阶段模型：{stage!r}")
            seen.add(stage)
            _require(stage in STAGES or stage in RESERVED_STAGES
                     or stage.startswith("hotfix-"),
                     f"{stage}: 未知阶段；允许 {STAGES}、hotfix-N"
                     f"（预留 {RESERVED_STAGES}）")
            kind = str(item.get("kind") or "head")
            _require(kind in ("head", "composite"),
                     f"{stage}: kind 只能是 head/composite，实际 {kind!r}")
            rel = str(item.get("file") or "")
            _require(bool(rel), f"{stage}: file 不能为空")
            _require(rel.startswith("models/"),
                     f"{stage}: file 必须在 models/ 下，实际 {rel!r}")
            _require(not Path(rel).is_absolute() and ".." not in Path(rel).parts,
                     f"{stage}: file 不能含 `..`，实际 {rel!r}")
        selected = str(self.payload.get("selected") or "")
        if models:
            _require(selected in seen, f"selected={selected!r} 不在 models 里")
        else:
            _require(not selected, "没有模型时 selected 必须为空")
        # profile 只存**参数**，不存评测摘要（评测结果在 eval/ 里）
        _require("eval" not in self.payload,
                 "profile 不再存评测摘要：评测只写 eval/<stage>/<run>/")
        dataset = self.payload.get("dataset") or {}
        _require(bool(dataset.get("name")) or bool(dataset.get("fingerprint")),
                 "dataset 至少要给出 name 或 fingerprint")

    # ------------------------------------------------------------ 序列化 --

    def to_dict(self) -> dict:
        return json.loads(json.dumps(self.payload, ensure_ascii=False))

    @classmethod
    def from_dict(cls, payload: dict) -> "Profile":
        profile = cls(payload=dict(payload or {}))
        profile.validate()
        return profile

    def digest(self) -> str:
        """内容摘要（不含创建时间）：同一份 profile 得到同一个值。"""
        body = self.to_dict()
        (body.get("identity") or {}).pop("created", None)
        text = json.dumps(body, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def read_profile(path: Path) -> Profile:
    path = Path(path)
    if path.is_dir():
        path = path / PROFILE_NAME
    if not path.is_file():
        raise FileNotFoundError(f"找不到 {path}")
    import yaml

    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return Profile.from_dict(payload)


def write_profile(path: Path, profile: Profile) -> Path:
    """原子写（先 `.tmp` 再替换），并标记只读。

    `profile.yaml` 是契约：允许工具写，不允许手改（文件权限 0o444 是最低成本的
    "只读"提醒；真正的保护是 `verify` 的校验和）。
    """
    import os

    import yaml

    path = Path(path)
    profile.validate()
    profile.payload.setdefault("identity", {}).setdefault("created", _now())
    path.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(profile.to_dict(), allow_unicode=True, sort_keys=False)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    try:
        path.chmod(0o444)
    except OSError:                                   # pragma: no cover - 权限系统
        pass
    return path
