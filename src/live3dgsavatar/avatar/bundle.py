"""avatar 目录：布局、创建（自动加序号）、拷贝/分叉、校验和、`verify`/`gc`、旧模型导入。

## 目录（一阶段一模型；模型只读）

```text
avatars/<subject>/<name>-<N>/
├── profile.yaml            # 只读契约：selected / stages(参数) / models(产物)
├── models/<stage>/         # 一个阶段 = 一个可渲染模型（fit、repair、hotfix-1…）
│   ├── model_fit.ply       #   fit 阶段的模型（结构/mask/runtime 都在 profile）
│   └── model_repair.ply    #   repair 阶段的模型（独立、可替换）
├── extensions/<id>/        # 与头层解耦的扩展资产（躯干/肩壳），P2
├── stages/<NN>-<stage>/    # 阶段过程：init 产物、checkpoints、history.json
├── data/                   # 派生缓存（masks/repairs/images.npy），可删
├── eval/<stage>/<run>/     # 评测证据（只在目录里，不进 profile）
└── provenance/             # dataset/inputs 指纹 + legacy + CHECKSUMS.sha256
```

**为什么一阶段一个模型**：`fit`、`repair`、`hotfix-N` 是同一个头层的不同版本，但
它们各自是可替换的完整模型；同一阶段留多份会把"产物"和"实验过程"混在一起。
要重训/续训就在**拷贝出来的 avatar** 上做（目录序号 +1），于是"分叉"自然成立。

`CHECKSUMS.sha256` 登记**除它自己以外**的所有文件：`verify` 既报"少了"也报"多了"。
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from .profile import PROFILE_NAME, STAGES, Profile, read_profile, write_profile

__all__ = ["AVATARS_ROOT", "Bundle", "import_legacy", "next_bundle_name",
           "ply_vertex_count", "sha256_file", "stage_rank"]

AVATARS_ROOT = "avatars"
MODELS_DIR = "models"
EXTENSIONS_DIR = "extensions"
STAGES_DIR = "stages"
DATA_DIR = "data"
EVAL_DIR = "eval"
PROVENANCE_DIR = "provenance"
CHECKSUMS = "CHECKSUMS.sha256"
#: 校验和的增量缓存（`rel → {sha256,size,mtime_ns}`）。它不是契约：
#: 丢了就下次全量重算；`verify` 不读它（仍按 CHECKSUMS 全量校验）。
CHECKSUMS_INDEX = "CHECKSUMS.index.json"

#: 模型文件名 = `models/model_<stage>.ply`；结构与口径在 `profile` 里。
MODEL_PREFIX = "model_"


def model_name(stage: str) -> str:
    return f"{MODEL_PREFIX}{stage}.ply"

#: 阶段执行顺序（`hotfix` 用前缀匹配，可有多份）。
_STAGE_ORDER = ("init", "fit", "sample", "repair", "hotfix", "extend")


def stage_rank(stage: str) -> int:
    """阶段在生命周期里的位置（用于"从某阶段起重置"）。`hotfix-N` 在 repair 之后。"""
    stage = str(stage)
    if stage.startswith("hotfix"):
        return _STAGE_ORDER.index("hotfix")
    if stage in _STAGE_ORDER:
        return _STAGE_ORDER.index(stage)
    return len(_STAGE_ORDER)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def ply_vertex_count(path: Path) -> int | None:
    """从 PLY 头读顶点数（不解码数据）。"""
    try:
        with Path(path).open("rb") as handle:
            for _ in range(64):
                line = handle.readline()
                if not line:
                    break
                text = line.decode("ascii", "ignore").strip()
                if text.startswith("element vertex"):
                    return int(text.split()[-1])
                if text == "end_header":
                    break
    except (OSError, ValueError):
        pass
    return None


def _read_yaml(path: Path) -> dict:
    import yaml

    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def _write_json(path: Path, payload: dict) -> Path:
    import os

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False,
                              sort_keys=False), encoding="utf-8")
    os.replace(tmp, path)
    return path


def resolve_inside(root: Path, rel: str) -> Path:
    """把 profile 里的相对路径解析到 `root` 内；越界直接报错。

    profile 是手改/迁移的对象，`stages[].dir`、`models[].file` 一旦包含
    `..` 或绝对路径，`rmtree` 就会删到 bundle 外面（评审 2.1 的真实复现）。
    这里拒绝：绝对路径、`..`、以及解析后逃逸 root（含符号链接）。
    """
    if not rel:
        raise ValueError("路径不能为空")
    p = Path(str(rel))
    if p.is_absolute():
        raise ValueError(f"不允许绝对路径：{rel!r}")
    if any(part in ("..", "") for part in p.parts):
        raise ValueError(f"不允许 `..`：{rel!r}")
    root_res = Path(root).resolve()
    target = (root_res / p).resolve()
    if target != root_res and root_res not in target.parents:
        raise ValueError(f"路径逃出 avatar 目录：{rel!r}")
    return target


def _check_name(kind: str, value: str) -> str:
    """subject/name 只能是单层目录名（不允许分隔符、`..`）。"""
    value = str(value)
    if not value or value in (".", ".."):
        raise ValueError(f"{kind} 不能为空或 . / ..")
    if "/" in value or "\\" in value or value.startswith("."):
        raise ValueError(f"{kind} 只能是普通目录名：{value!r}")
    return value


def next_bundle_name(root: Path, name: str) -> str:
    """同名已存在时自动加序号：`avatar` → `avatar-2`、`avatar-3`…"""
    root = Path(root)
    if not (root / name).exists():
        return name
    index = 2
    while (root / f"{name}-{index}").exists():
        index += 1
    return f"{name}-{index}"


def _chmod_read_only(path: Path) -> None:
    """模型文件设只读（最低成本的"训练完就是快照"提醒）。"""
    for item in Path(path).rglob("*"):
        if item.is_file():
            try:
                item.chmod(0o444)
            except OSError:                          # pragma: no cover - 权限系统
                pass


def _chmod_writable(path: Path) -> None:
    for item in Path(path).rglob("*"):
        if item.is_file():
            try:
                item.chmod(0o644)
            except OSError:                          # pragma: no cover
                pass


@dataclass
class Bundle:
    """一个 avatar 目录的句柄。"""

    root: Path
    profile: Profile | None = None

    # ------------------------------------------------------------ 路径 --

    @property
    def profile_path(self) -> Path:
        return self.root / PROFILE_NAME

    @property
    def models_dir(self) -> Path:
        return self.root / MODELS_DIR

    def model_path(self, stage: str) -> Path:
        """`models/model_<stage>.ply`。"""
        return self.models_dir / model_name(str(stage))

    @property
    def extensions_dir(self) -> Path:
        return self.root / EXTENSIONS_DIR

    @property
    def stages_dir(self) -> Path:
        return self.root / STAGES_DIR

    @property
    def data_dir(self) -> Path:
        return self.root / DATA_DIR

    @property
    def eval_dir(self) -> Path:
        return self.root / EVAL_DIR

    @property
    def provenance_dir(self) -> Path:
        return self.root / PROVENANCE_DIR

    # ------------------------------------------------------------ 模型清单 --

    @property
    def models(self) -> list[dict]:
        return list((self.profile.payload.get("models") if self.profile else []) or [])

    def model_entry(self, stage: str | None = None) -> dict:
        """取模型条目；`None` = `profile.selected`（当前头层）。"""
        target = stage or (self.profile.payload.get("selected")
                           if self.profile else None)
        for item in self.models:
            if str(item.get("stage")) == str(target):
                return item
        raise ValueError(
            f"{self.root} 里没有阶段 {target!r} 的模型；现有："
            + ", ".join(str(item.get("stage")) for item in self.models))

    def has_model(self, stage: str) -> bool:
        return any(str(item.get("stage")) == str(stage) for item in self.models)

    def add_model(self, entry: dict, *, select: bool = True) -> None:
        if self.profile is None:
            raise ValueError("还没有 profile")
        stage = str(entry.get("stage"))
        models = [item for item in self.models if str(item.get("stage")) != stage]
        models.append(entry)
        self.profile.payload["models"] = models
        if select:
            self.profile.payload["selected"] = stage

    def drop_stage(self, stage: str, *, keep_lineage: bool = False,
                   trash: bool = False):
        """删掉某阶段的模型/评测/过程与 profile 条目（原地重训前调用）。

        `trash=True` 时先移到 `trash/<stage>-<ts>/`（含原 profile.yaml），
        返回回收站目录；训练失败时用 `restore_trash()` 回滚。
        """
        import shutil as _shutil

        from datetime import datetime

        known = ({str(e.get("name")) for e in (self.profile.payload.get("stages") or [])}
                 | {str(m.get("stage")) for m in self.models})
        if stage not in known:
            raise ValueError(f"未知阶段 {stage!r}；现有：{sorted(known)}")

        backup = None
        if trash:
            stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
            backup = self.root / "trash" / f"{stage}-{stamp}"
            backup.mkdir(parents=True, exist_ok=True)
            if self.profile_path.is_file():
                _shutil.copyfile(self.profile_path, backup / "profile.yaml")

        target = self.model_path(stage)
        if backup is not None and target.is_file():
            (backup / "model").mkdir(exist_ok=True)
            _shutil.move(str(target), backup / "model" / target.name)
        else:
            for item in (target, *self.models_dir.glob(target.name + ".*")):
                if item.is_file():
                    item.unlink()
        eval_dir = self.eval_dir / stage
        if eval_dir.is_dir():
            if backup is not None:
                (backup / "eval").mkdir(exist_ok=True)
                _shutil.move(str(eval_dir), backup / "eval" / stage)
            else:
                _shutil.rmtree(eval_dir, ignore_errors=True)
        for entry in (self.profile.payload.get("stages") or []):
            if str(entry.get("name")) == stage:
                stage_dir = resolve_inside(self.root, str(entry.get("dir", "")))
                if stage_dir.is_dir():
                    _chmod_writable(stage_dir)
                    if backup is not None:
                        (backup / "stage").mkdir(exist_ok=True)
                        _shutil.move(str(stage_dir),
                                     backup / "stage" / stage_dir.name)
                    else:
                        _shutil.rmtree(stage_dir, ignore_errors=True)
        self.profile.payload["models"] = [
            item for item in self.models if str(item.get("stage")) != stage]
        self.profile.payload["stages"] = [
            item for item in (self.profile.payload.get("stages") or [])
            if str(item.get("name")) != stage]
        if str(self.profile.payload.get("selected")) == stage:
            models = self.profile.payload["models"]
            self.profile.payload["selected"] = models[-1]["stage"] if models else ""
        if keep_lineage:
            self.profile.payload.setdefault("lineage", []).append({
                "kind": "retrain", "stage": stage,
                "at": datetime.now().astimezone().isoformat(timespec="seconds")})
        self.save_profile()
        self.write_checksums()
        return backup

    def restore_trash(self, backup: Path) -> None:
        """训练失败时把 `drop_stage(trash=True)` 的内容放回去。"""
        import shutil as _shutil

        backup = Path(backup)
        if not (backup / "profile.yaml").is_file():
            raise FileNotFoundError(f"{backup} 不是 drop_stage 的回收站")
        if self.profile_path.exists():
            self.profile_path.chmod(0o644)     # profile 是只读的，先放开再覆盖
        _shutil.copyfile(backup / "profile.yaml", self.profile_path)
        self.profile = read_profile(self.profile_path)
        for item in (backup / "model").glob("*"):
            _shutil.move(str(item), self.models_dir / item.name)
        for item in (backup / "eval").glob("*"):
            _shutil.move(str(item), self.eval_dir / item.name)
        for item in (backup / "stage").glob("*"):
            _shutil.move(str(item), self.stages_dir / item.name)
        _shutil.rmtree(backup, ignore_errors=True)
        self.write_checksums()

    def add_stage(self, entry: dict) -> None:
        if self.profile is None:
            raise ValueError("还没有 profile")
        stages = [item for item in (self.profile.payload.get("stages") or [])
                  if str(item.get("name")) != str(entry.get("name"))]
        stages.append(entry)
        self.profile.payload["stages"] = stages

    # ------------------------------------------------------------ 生命周期 --

    @classmethod
    def create(cls, root: Path, *, subject: str, name: str) -> "Bundle":
        subject = _check_name("subject", subject)
        name = _check_name("name", name)
        subject_dir = Path(root) / subject
        final = next_bundle_name(subject_dir, name)
        bundle = cls(root=subject_dir / final)
        for sub in (MODELS_DIR, EXTENSIONS_DIR, STAGES_DIR, DATA_DIR, EVAL_DIR,
                    PROVENANCE_DIR):
            (bundle.root / sub).mkdir(parents=True, exist_ok=True)
        return bundle

    @classmethod
    def open(cls, path: Path) -> "Bundle":
        path = Path(path)
        if path.name == PROFILE_NAME:
            path = path.parent
        if not path.is_dir():
            raise FileNotFoundError(f"不是 avatar 目录：{path}")
        return cls(root=path, profile=read_profile(path / PROFILE_NAME))

    def save_profile(self) -> Path:
        if self.profile is None:
            raise ValueError("还没有 profile")
        self.profile.payload.setdefault("identity", {})["name"] = self.root.name
        return write_profile(self.profile_path, self.profile)

    def freeze_model(self, stage: str) -> None:
        """把某阶段的模型文件设为只读（训练完成后调用）。"""
        path = self.model_path(stage)
        for item in (path, *self.models_dir.glob(path.name + ".*")):
            if item.is_file():
                try:
                    item.chmod(0o444)
                except OSError:                      # pragma: no cover
                    pass

    # ------------------------------------------------------------ 拷贝/分叉 --

    def copy(self, dest_root: Path, *, name: str | None = None,
             reset_from: str | None = None) -> "Bundle":
        """拷贝整个 avatar（新目录自动加序号），可选"从某阶段起重置"。

        `reset_from="fit"` 会删掉 `fit` 及之后阶段的模型、评测与阶段过程记录——
        这是**重训/分叉**的标准做法：先拷贝，再在新包上训练该阶段。
        """
        source = self.root
        new_name = next_bundle_name(Path(dest_root) / self.profile.subject,
                                    name or self.root.name)
        target = Path(dest_root) / self.profile.subject / new_name
        if target.exists():
            raise FileExistsError(f"目标已存在：{target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, target)
        bundle = Bundle.open(target)
        bundle.profile.payload["identity"]["requested"] = name or self.root.name
        if reset_from:
            bundle.reset_from(reset_from, save=False)
        bundle.save_profile()
        bundle.write_checksums()
        return bundle

    def reset_from(self, stage: str, *, save: bool = True) -> list[str]:
        """删除 `stage` 及其后阶段的模型/评测/过程记录（分叉后重训用）。

        不留旧阶段的 checkpoint：这个 avatar 就是"从该阶段重新开始"的分支，
        旧状态要保留就留在父 avatar 里（`profile.lineage` 记录了来源）。
        """
        known = ({str(e.get("name")) for e in (self.profile.payload.get("stages") or [])}
                 | {str(m.get("stage")) for m in self.models})
        if stage not in known:
            raise ValueError(f"未知阶段 {stage!r}；现有：{sorted(known)}")
        rank = stage_rank(stage)
        dropped: list[str] = []
        keep_stages: list[dict] = []
        dropped_stages: list[dict] = []
        keep_models: list[dict] = []
        for entry in self.models:
            if stage_rank(str(entry.get("stage"))) < rank:
                keep_models.append(entry)
                continue
            target = self.model_path(str(entry["stage"]))
            for item in (target, *self.models_dir.glob(target.name + ".*")):
                if item.is_file():
                    item.unlink()
            dropped.append(str(entry.get("stage")))
            eval_dir = self.eval_dir / str(entry.get("stage"))
            if eval_dir.is_dir():
                shutil.rmtree(eval_dir, ignore_errors=True)
        for entry in (self.profile.payload.get("stages") or []):
            if stage_rank(str(entry.get("name"))) < rank:
                keep_stages.append(entry)
            else:
                stage_dir = resolve_inside(self.root, str(entry.get("dir", "")))
                if stage_dir.is_dir() and str(entry.get("name")) != "init":
                    _chmod_writable(stage_dir)
                    shutil.rmtree(stage_dir, ignore_errors=True)
                dropped_stages.append(entry)
        self.profile.payload["models"] = keep_models
        self.profile.payload["stages"] = keep_stages
        if dropped_stages:
            self.profile.payload["dropped_stages"] = (
                (self.profile.payload.get("dropped_stages") or []) + dropped_stages)
        self.profile.payload["selected"] = (keep_models[-1]["stage"]
                                            if keep_models else "")
        if save:
            self.save_profile()
            self.write_checksums()
        return dropped

    # ------------------------------------------------------------ 校验和 --

    def _checksum_index(self) -> dict[str, dict]:
        path = self.provenance_dir / CHECKSUMS_INDEX
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def write_checksums(self) -> Path:
        """写 `CHECKSUMS.sha256`；未变（size+mtime）的文件复用旧摘要。

        评审：每次写命令都要把整棵树（400 MiB 起）重哈希一遍，eval 产物越
        多、写命令越慢。现在只哈希新增/变动文件；摘要缓存单独放
        `provenance/CHECKSUMS.index.json`，丢了就退化成全量。
        """
        previous = self._checksum_index()
        lines: list[str] = []
        index: dict[str, dict] = {}
        for path in sorted(self.root.rglob("*")):
            if not path.is_file() or path.name in (CHECKSUMS, CHECKSUMS_INDEX):
                continue
            rel = path.relative_to(self.root).as_posix()
            if rel.startswith((".staging/", "data/", "trash/")):
                continue                      # 缓存/暂存/回收站不进校验和
            st = path.stat()
            stamp = {"size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}
            old = previous.get(rel)
            if (isinstance(old, dict) and old.get("sha256")
                    and old.get("size") == stamp["size"]
                    and old.get("mtime_ns") == stamp["mtime_ns"]):
                digest = str(old["sha256"])
            else:
                digest = sha256_file(path)
            lines.append(f"{digest}  {rel}")
            index[rel] = {"sha256": digest, **stamp}
        target = self.provenance_dir / CHECKSUMS
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")
        index_path = self.provenance_dir / CHECKSUMS_INDEX
        index_path.write_text(json.dumps(index, indent=2, sort_keys=True),
                              encoding="utf-8")
        return target

    def _checksums(self) -> dict[str, str] | None:
        path = self.provenance_dir / CHECKSUMS
        if not path.is_file():
            return None
        out: dict[str, str] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            digest, _, rel = line.partition("  ")
            out[rel] = digest
        return out

    def verify(self, *, check_extra: bool = True) -> list[str]:
        """校验 profile 与 CHECKSUMS。每个文件只哈希一次（模型不再算两遍）。"""
        problems: list[str] = []
        digests: dict[str, str] = {}

        def digest_of(rel: str) -> str:
            if rel not in digests:
                digests[rel] = sha256_file(self.root / rel)
            return digests[rel]

        try:
            profile = self.profile or read_profile(self.profile_path)
            profile.validate()
        except (OSError, ValueError) as exc:
            return [f"profile 不可用：{exc}"]

        if not self.models and profile.payload.get("selected"):
            problems.append("selected 非空但 models 为空（不一致）")
        for entry in self.models:
            stage = str(entry.get("stage"))
            rel = str(entry.get("file") or "")
            if not rel:
                problems.append(f"{stage}: 缺少 file")
            elif not (self.root / rel).is_file():
                problems.append(f"{stage}: 缺少文件 {rel}")
            recorded = entry.get("sha256")
            if rel and recorded and (self.root / rel).is_file():
                actual = digest_of(rel)
                if actual != recorded:
                    problems.append(f"{stage}: model 的 sha256 与 profile 不符"
                                    f"（{actual[:12]}… vs {recorded[:12]}…）")

        expected = self._checksums()
        if expected is None:
            problems.append("缺少 provenance/CHECKSUMS.sha256（无法判断文件集合）")
            return problems
        actual_files = {p.relative_to(self.root).as_posix()
                        for p in self.root.rglob("*")
                        if p.is_file() and p.name not in (CHECKSUMS,
                                                          CHECKSUMS_INDEX)}
        for rel, digest in expected.items():
            path = self.root / rel
            if not path.is_file():
                problems.append(f"登记的文件缺失：{rel}")
            elif digest_of(rel) != digest:
                problems.append(f"文件内容变化：{rel}")
        if check_extra:
            for rel in sorted(actual_files - set(expected)):
                if rel.startswith(("data/", "trash/")):
                    continue                  # 缓存/回收站：可删、可重建
                problems.append(f"未登记的文件：{rel}（不属于这个 avatar，或忘了重新登记）")
        return problems

    # ------------------------------------------------------------ 回收 --

    def gc(self, *, keep_checkpoints: int | None = None,
           drop_cache: bool = False) -> dict:
        """回收空间：`keep_checkpoints=N` 只留最近 N 个阶段 checkpoint；
        `drop_cache` 清 `data/`。**模型与评测不删**（它们是证据）。

        返回 `{"removed": [rel…], "freed_mib": float}`。
        """
        removed: list[str] = []
        freed = 0

        def _drop(path: Path) -> None:
            nonlocal freed
            if path.is_file():
                freed += path.stat().st_size
                removed.append(path.relative_to(self.root).as_posix())
                path.unlink()

        if keep_checkpoints is not None:
            for stage_dir in sorted(self.stages_dir.glob("*")):
                if not stage_dir.is_dir():
                    continue
                _chmod_writable(stage_dir)
                checkpoints = sorted(stage_dir.glob("model_*.ply"))
                for path in checkpoints[:max(0, len(checkpoints) - int(keep_checkpoints))]:
                    _drop(path)
        if drop_cache:
            for path in sorted(self.data_dir.rglob("*"), reverse=True):
                if path.is_file():
                    _drop(path)
                elif path.is_dir():
                    shutil.rmtree(path, ignore_errors=True)
            self.data_dir.mkdir(parents=True, exist_ok=True)
        self.write_checksums()
        return {"removed": removed, "freed_mib": round(freed / 2 ** 20, 1)}


# ------------------------------------------------------------------ 导入 --

#: 旧模型目录名 → 阶段。`rgb/base` 都是 `fit`（参数不同），
#: `avatar` 含修复阶段，`unified/growth` 含拓扑扩展（复合单体）。
_LEGACY_STAGE = {
    "rgb": "fit", "base": "fit", "avatar": "repair",
    "unified": "extend", "growth": "extend",
}
_LEGACY_COMPOSITE = ("unified", "growth")


def _copy_model_ply(src: Path, target: Path) -> None:
    """复制 PLY 与它的 sidecar（`model.ply.follow.npz` → `model_<stage>.ply.follow.npz`）。"""
    shutil.copyfile(src / "model.ply", target)
    for item in sorted(src.glob("model.ply.*")):
        if item.is_file():
            shutil.copyfile(item, target.parent / (target.name + item.name[len("model.ply"):]))


def import_legacy(model_dir: Path, *, avatars_root: Path, subject: str,
                  name: str | None = None, dataset: str | None = None,
                  dataset_dir: Path | None = None) -> Bundle:
    """把一个旧模型目录（`models/<s>/<w>/`）组装成 avatar 包（不重训）。"""
    from ..config import load_config
    from .profile import SCHEMA

    src = Path(model_dir)
    for required in ("model.ply", "config.yaml"):
        if not (src / required).is_file():
            raise FileNotFoundError(f"{src} 缺少 {required}（不是模型目录）")
    work = src.name
    subject = subject or src.parent.name
    name = name or work
    dataset = dataset or subject

    cfg = load_config() if dataset_dir is None else None
    data_dir = Path(dataset_dir) if dataset_dir is not None else (
        Path(str(cfg.get("paths.data_root", "datasets"))) / dataset)

    bundle = Bundle.create(avatars_root, subject=subject, name=name)
    stage = _LEGACY_STAGE.get(work) or next(
        (v for k, v in _LEGACY_STAGE.items() if work.startswith(k)), "fit")
    target = bundle.model_path(stage)
    target.parent.mkdir(parents=True, exist_ok=True)
    _copy_model_ply(src, target)

    mask = {"kind": "full", "dilate": 16}
    mask_record = src / "mask.json"
    if mask_record.is_file():
        try:
            record = json.loads(mask_record.read_text(encoding="utf-8"))
            mask = {"kind": str(record.get("kind", "full")),
                    "dilate": int(record.get("dilate", 16))}
        except (OSError, ValueError):
            pass
    structure = _structure_from_legacy(src / "config.yaml")
    runtime = _runtime_doc(structure)

    stage_dir = bundle.stages_dir / f"01-{stage}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src / "model.ply", stage_dir / "model.ply")
    history = src / "report.json"
    if history.is_file():
        shutil.copyfile(history, stage_dir / "history.json")

    for item in sorted(src.glob("*")):
        if item.is_file() and item.name not in (
                "model.ply", "config.yaml", "report.json", "mask.json",
                "static_mesh.npz") and not item.name.startswith("model.ply."):
            legacy_dir = bundle.provenance_dir / "legacy"
            legacy_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(item, legacy_dir / item.name)

    from ..data.artifact import artifact_fingerprint

    fingerprint = None
    if (data_dir / "render_inputs.npz").is_file():
        fingerprint = artifact_fingerprint(data_dir)
    _write_json(bundle.provenance_dir / "dataset.json",
                {"name": dataset, "path": str(data_dir),
                 "fingerprint": fingerprint})
    _write_json(bundle.provenance_dir / "inputs.json",
                {"kind": "legacy-import", "model_dir": str(src),
                 "legacy_recipe": work})

    bundle.profile = Profile.from_dict({
        "schema": SCHEMA,
        "identity": {"subject": subject, "name": bundle.root.name,
                     "requested": name, "legacy": {"work": work,
                                                   "source": str(src)}},
        "dataset": {"name": dataset, "fingerprint": fingerprint},
        "structure": structure,
        "mask": mask,
        "runtime": runtime,
        "models": [{
            "stage": stage,
            "kind": ("composite" if work.startswith(_LEGACY_COMPOSITE) else "head"),
            "legacy": {"work": work},
            "file": f"{MODELS_DIR}/{model_name(stage)}",
            "gaussians": ply_vertex_count(target),
            "sha256": sha256_file(target),
        }],
        "selected": stage,
        "stages": [{"name": stage, "dir": f"stages/01-{stage}",
                    "legacy": {"work": work}}],
        "extensions": [],
        "provenance": {"inputs": "provenance/inputs.json",
                       "dataset": "provenance/dataset.json"},
    })
    bundle.save_profile()
    bundle.freeze_model(stage)
    bundle.write_checksums()
    return bundle


#: 形状字段（真正描述"模型长什么样"的键）；初始化参数不在此列。
STRUCTURE_KEYS = ("tex_size", "num_basis_in", "num_basis_blend", "mlp_hidden",
                  "use_weight_proj", "sh_degree")


def structure_form(payload: dict) -> dict:
    """从结构 YAML 的 `model:` 块里取**形状**（丢掉 init_* 之类的起步参数）。"""
    return {key: payload[key] for key in STRUCTURE_KEYS if key in payload}


def _structure_from_legacy(config_path: Path) -> dict:
    return structure_form(_read_yaml(config_path).get("model") or {})


def _runtime_doc(structure: dict) -> dict:
    """运行期约定：驱动维度与切片、默认背景。给 GUI/实时驱动读。"""
    from ..data.pose import EXPR_SLICE, HEAD_ROT_SLICE, JAW_SLICE

    model = dict(structure or {})
    return {
        "schema": "avatar-runtime/1",
        "drive": {
            "dim": int(model.get("num_basis_in", 129)),
            "layout": "flame-129",
            "expr": [EXPR_SLICE.start, EXPR_SLICE.stop],
            "head_rot": [HEAD_ROT_SLICE.start, HEAD_ROT_SLICE.stop],
            "jaw": [JAW_SLICE.start, JAW_SLICE.stop],
        },
        "structure": {"tex_size": int(model.get("tex_size", 256)),
                      "num_basis_blend": int(model.get("num_basis_blend", 20))},
        "render": {"background": [0.0, 0.0, 0.0]},
    }
