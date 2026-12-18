"""`repair` 阶段的修复图：**只存在 avatar 内的一份**，按需重建。

修复图（SyncFix 输出）原先落在 `datasets/<subject>/repair/`，问题有两个：
它是**某个头层模型**的函数（base 换了就得重生成），却挂在共享数据集下；而且
不同 avatar 用同一份会互相覆盖。现在它是 avatar 自己的缓存：

```text
<avatars>/<subject>/<name>/data/repairs/
├── _work/               # 中间产物：views/ refs/ syncfix/ matte/ flame_surface/
├── views/ refs/ masks/  # repair-root 结构（人看/复现）
├── repairs/             # ★ 训练消费的最终标签（RGBA）
└── manifest.json        # 基帧/版本/base mtime/角度清单
```

`manifest.json` 的失效判定复用 `data/repair_cache.stale_reason`（基帧 / 算法版本 /
base 模型 mtime），所以入口只需调一次 `ensure_repairs`。
"""

from __future__ import annotations

from pathlib import Path

__all__ = ["ensure_repairs", "repair_root", "repairs_ready"]


def repair_root(bundle) -> Path:
    return bundle.data_dir / "repairs"


def repairs_ready(bundle) -> bool:
    """已有可训练标签（`repairs/` 里至少一张 PNG）。"""
    return any(repair_root(bundle).joinpath("repairs").glob("*.png"))


def ensure_repairs(bundle, *, cfg, dataset_dir: Path, base_stage: str = "fit",
                   force: bool = False) -> Path:
    """确保 `data/repairs/repairs` 有可训练标签，返回该目录。

    生成/失效判定交给 `live3dgsavatar.repair.generate --ensure`（同一套
    `repair_cache` 逻辑），这里只负责**把输出钉在 avatar 内**；进程内调用，
    不再起子进程。

    Args:
        bundle: 目标 avatar（要求 `models/<base_stage>` 已存在）
        cfg: 合并后的配置（`load_config()`）
        dataset_dir: 数据集目录（渲染与参考帧来自它）
        base_stage: 用哪个头层模型渲染（repair 固定用 `fit`）
        force: 忽略新鲜度直接重建
    """
    base_ply = bundle.model_path(base_stage)
    if not base_ply.is_file():
        raise SystemExit(
            f"[error] repair 需要一个稳定头层：{base_ply} 不存在；"
            f"先训练 fit 阶段")

    from ..pipeline.settings import resolve_repair_source

    source, external = resolve_repair_source(cfg)
    if source == "external":
        if external is None or not external.is_dir():
            raise SystemExit(
                f"[error] repair 外部伪GT目录不存在：{external}")
        labels = sorted(external.glob("*.png"))
        if not labels:
            raise SystemExit(
                f"[error] repair 外部伪GT目录没有 PNG：{external}")
        from ..data.view_label import parse_view_label

        for pth in labels:
            parse_view_label(pth.stem)
        print(f"[repair] 使用外部伪GT：{external}"
              f"（{len(labels)} 张，跳过 SyncFix）")
        return external

    root = repair_root(bundle)
    root.mkdir(parents=True, exist_ok=True)
    work = root / "_work"
    final = root / "repairs"
    subject = str(bundle.profile.subject)
    dataset = (bundle.profile.payload.get("dataset") or {}).get("name") or subject

    if force:
        # 立刻失效：删掉 manifest，`--ensure` 就会重建（脚本没有 --force）
        (root / "manifest.json").unlink(missing_ok=True)
    # `make_repairs` 仍从 ply 同级目录读 config.yaml；avatar 不存那份文件，
    # 所以在 `data/repairs/model/` 里派生一份**稳定路径**的软链 + 结构。
    # 路径稳定很重要：manifest 的失效判定按 base 路径/mtime 比，用临时目录会
    # 每次都被判成过期、反复重建。
    import yaml

    staged_dir = root / "model"
    staged_dir.mkdir(parents=True, exist_ok=True)
    staged_ply = staged_dir / "model.ply"
    if staged_ply.is_symlink() or staged_ply.exists():
        staged_ply.unlink()
    staged_ply.symlink_to(base_ply.resolve())
    (staged_dir / "config.yaml").write_text(
        yaml.safe_dump({"model": bundle.profile.structure}, sort_keys=False),
        encoding="utf-8")

    argv = ["--subject", subject, "--dataset", str(dataset),
            "--work-name", base_stage,
            "--model", str(staged_ply), "--auto", "--ensure",
            "--out", str(work), "--out-dir", str(final),
            "--repair-root", str(root)]
    print(f"[repair] 生成修复图：{base_ply.name} → {root}")
    from ..repair.generate import main as generate_main

    code = generate_main(argv, cfg=cfg)
    if code != 0:
        raise SystemExit(f"[error] 修复图生成失败（exit {code}）")
    if not any(final.glob("*.png")):
        raise SystemExit(
            f"[error] 修复图目录为空：{final.name}（检查 SyncFix 环境与权重；"
            f"见 docs/CONFIG.md 的 syncfix.*）")
    return final
