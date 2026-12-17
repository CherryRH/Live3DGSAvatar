"""avatar 包：把一次训练的全部产物收进**一个自洽目录**。

设计见 `docs/AVATAR.md`（实现口径）与 `report/2026-12-13-avatar-redesign.md`
（决策来源）。这里的三个模块各管一件事：

| 模块 | 职责 |
|---|---|
| `profile.py` | `profile.yaml` 的 schema、校验、读写（只读契约） |
| `bundle.py` | 目录布局、创建（自动加序号）、校验和、`verify`/`gc`、旧模型导入 |
| `load.py` | `Avatar.load(dir)`：只读 `profile.yaml` + `model/` 就能渲染 |

一条硬约束：**目录里的每个文件都必须被 `provenance/CHECKSUMS.sha256` 登记**，
`verify` 会同时检查"少了"和"多了"。这是"产物不再散落"的可执行版本。
"""

from __future__ import annotations

from .bundle import (AVATARS_ROOT, Bundle, _runtime_doc as runtime_doc,  # noqa: F401
                     import_legacy, next_bundle_name, ply_vertex_count,
                     sha256_file, stage_rank, structure_form)
from .discover import (AvatarRef, avatars_root, default_stage,  # noqa: F401
                       list_avatars, resolve_avatar)
from .init import create_bundle, fit_structure, run_init  # noqa: F401
from .load import Avatar  # noqa: F401
from .repair import ensure_repairs, repair_root, repairs_ready  # noqa: F401
from .train import (STAGE_DEPS, check_stage_ready, repair_base_stage,  # noqa: F401
                    run_stage)
from .sample import SampleSettings, run_sample  # noqa: F401
from .profile import (PROFILE_NAME, RESERVED_STAGES, SCHEMA, STAGES,  # noqa: F401
                      Profile, read_profile, write_profile)

__all__ = [
    "AVATARS_ROOT",
    "Avatar",
    "Bundle",
    "PROFILE_NAME",
    "Profile",
    "RESERVED_STAGES",
    "SCHEMA",
    "STAGES",
    "import_legacy",
    "next_bundle_name",
    "ply_vertex_count",
    "sha256_file",
    "stage_rank",
    "structure_form",
    "runtime_doc",
    "read_profile",
    "STAGE_DEPS",
    "check_stage_ready",
    "repair_base_stage",
    "run_stage",
    "SampleSettings",
    "run_sample",
    "AvatarRef",
    "avatars_root",
    "default_stage",
    "list_avatars",
    "resolve_avatar",
    "ensure_repairs",
    "repair_root",
    "repairs_ready",
    "create_bundle",
    "fit_structure",
    "run_init",
    "write_profile",
]
