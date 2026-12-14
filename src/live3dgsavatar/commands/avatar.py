"""`avatar` 命令：avatar 包的全部操作入口。

P0 实现（先把目录跑通、把每个文件的作用定死）：

```
avatar import <models/...>   # 旧模型 → avatar 包（不重训）
avatar ls                    # 列出现有 avatar
avatar info <dir>            # 打印 profile 摘要
avatar verify <dir>          # 不变量检查（少文件/多文件/摘要不符）
avatar gc <dir>              # 回收（阶段的旧模型 / data 缓存）
avatar eval <dir>            # 评测并写进 <dir>/eval/<run>/
```

训练入口：`init` → `fit` → `repair`；`extend/hotfix` 尚未接入。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

__all__ = ["build_parser", "main"]


# ---------------------------------------------------------------- 参数 --

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="avatar", description="avatar 包：一个目录 = 一个可执行产物")
    sub = parser.add_subparsers(dest="verb", required=True)

    imp = sub.add_parser("import", help="把旧模型目录组装成 avatar 包（不重训）")
    imp.add_argument("model_dir", type=Path)
    imp.add_argument("--avatars", type=Path, default=None, help="avatars 根目录")
    imp.add_argument("--subject", default=None)
    imp.add_argument("--name", default=None, help="新 avatar 名（同名自动加序号）")
    imp.add_argument("--dataset", default=None)
    imp.add_argument("--dataset-dir", type=Path, default=None)

    ls = sub.add_parser("ls", help="列出 avatar（一行一个）")
    ls.add_argument("--avatars", type=Path, default=None)
    ls.add_argument("--subject", default=None)
    ls.add_argument("--json", action="store_true")

    info = sub.add_parser("info", aliases=["inspect"],
                          help="打印一个 avatar 的 profile")
    info.add_argument("dir", type=Path)
    info.add_argument("--json", action="store_true")

    ver = sub.add_parser("verify", help="检查目录完整性（少/多/摘要不符）")
    ver.add_argument("dir", type=Path)

    gc = sub.add_parser("gc", help="回收空间")
    gc.add_argument("dir", type=Path)
    gc.add_argument("--keep-checkpoints", type=int, default=None,
                    help="每个阶段只留最近 N 个 checkpoint")
    gc.add_argument("--drop-cache", action="store_true")

    ini = sub.add_parser("init", help="建 avatar 包并生成 init 阶段（UV 绑定）")
    ini.add_argument("--dataset", required=True)
    ini.add_argument("--name", required=True)
    ini.add_argument("--subject", default=None, help="缺省与 dataset 同名")
    ini.add_argument("--config", type=Path, default=None,
                     help="结构 YAML（缺省用 stages/init.yaml 指向的模板）")
    ini.add_argument("--fit-mask", choices=("surface", "head", "full"),
                    default="head",
                     help="fit 阶段的 mask 口径（写进 profile.masks.fit）")
    ini.add_argument("--fit-mask-dilate", type=int, default=0)
    ini.add_argument("--repair-mask", choices=("surface", "head", "full"),
                    default="head",
                     help="repair 阶段的 mask 口径（写进 profile.masks.repair）")
    ini.add_argument("--repair-mask-dilate", type=int, default=0)
    ini.add_argument("--device", default="cuda")
    ini.add_argument("--avatars", type=Path, default=None)

    tr = sub.add_parser("train", help="训练一个阶段并登记为可渲染模型")
    tr.add_argument("dir", type=Path, help="avatar 目录")
    tr.add_argument("--stage", required=True, choices=("fit", "repair"),
                    help="fit=稳定头层；repair=大角度补全（依赖同 avatar 的 fit）")
    tr.add_argument("--config", type=Path, default=None,
                    help="实例覆盖 yaml（键同 configs/stages/*.yaml；不给就用"
                         "该阶段的模板默认）")
    tr.add_argument("--iterations", type=int, default=None, help="覆盖步数（调试）")
    tr.add_argument("--device", default="cuda")
    tr.add_argument("--force", action="store_true",
                    help="该阶段已训练时原地重训（删除旧模型/评测/过程；"
                         "要保留旧版本请先 copy）")
    tr.add_argument("--no-eval", action="store_true",
                    help="训练完成后不自动评测（默认会跑一次 "
                         "`avatar eval --stage <stage>`）")
    tr.add_argument("--eval-frames", type=int, default=None,
                    help="自动评测的帧数（默认沿用 render_test 的 stratified 200；"
                         "-1=全部）")

    cp = sub.add_parser("copy", help="拷贝 avatar（序号 +1），可从此阶段起重置以分叉")
    cp.add_argument("dir", type=Path)
    cp.add_argument("--name", default=None, help="新名字（缺省沿用并自动加序号）")
    cp.add_argument("--reset-from", default=None,
                    help="从该阶段起重置（fit/repair/extend/hotfix-N）："
                         "摘掉该阶段及之后的模型/评测/过程，用于分叉后重训")
    cp.add_argument("--avatars", type=Path, default=None)

    rp = sub.add_parser("repair", help="生成/刷新修复图（只写 <dir>/data/repairs/）")
    rp.add_argument("dir", type=Path)
    rp.add_argument("--force", action="store_true", help="忽略新鲜度强制重建")
    rp.add_argument("--device", default="cuda")

    ev = sub.add_parser("eval", help="评测并写入 <dir>/eval/<run>/")
    ev.add_argument("dir", type=Path)
    ev.add_argument("--stage", default=None,
                    help="评哪个阶段的模型（fit/repair/extend/hotfix-N）；"
                         "缺省用 profile.selected")
    ev.add_argument("--frame-mode", default=None,
                    help="取帧方式（缺省用 render_test 的默认：stratified）")
    ev.add_argument("--frames", type=int, default=None)
    ev.add_argument("--mask", choices=("surface", "head", "full"), default=None,
                    help="显式覆盖评测 mask（缺省用 profile.masks[该阶段]）")
    ev.add_argument("--mask-dilate", type=int, default=None)
    ev.add_argument("--no-lpips", action="store_true")
    ev.add_argument("--lpips-frames", type=int, default=None)
    return parser


# ---------------------------------------------------------------- 工具 --

def _avatars_root(args, cfg) -> Path:
    """avatars 根目录：命令行 > `paths.avatars_dir`（config 已解析成绝对路径）。"""
    if getattr(args, "avatars", None) is not None:
        return Path(args.avatars).expanduser().resolve()
    return Path(str(cfg.get("paths.avatars_dir", "avatars"))).expanduser()


def _latest_psnr(path: Path, stage: str) -> str:
    """从 `eval/<stage>/<run>/report.json` 读最新一次的中位 PSNR（只读）。"""
    runs = sorted((path / "eval" / str(stage)).glob("*/report.json"))
    if not runs:
        return "-"
    try:
        payload = json.loads(runs[-1].read_text(encoding="utf-8"))
        value = ((payload.get("quality") or {}).get("psnr_masked") or {}).get("median")
    except (OSError, ValueError):
        return "-"
    return f"{float(value):.2f} dB" if value is not None else "-"


def _summary(profile, path: Path) -> dict:
    payload = profile.to_dict() if hasattr(profile, "to_dict") else dict(profile)
    ident = payload.get("identity") or {}
    models = payload.get("models") or []
    selected = str(payload.get("selected") or "")
    current = next((m for m in models if str(m.get("stage")) == selected), {})
    return {
        "subject": ident.get("subject", ""),
        "name": ident.get("name", ""),
        "dir": str(path),
        "dataset": (payload.get("dataset") or {}).get("name", ""),
        "models": [str(m.get("stage")) for m in models],
        "selected": selected,
        "gaussians": current.get("gaussians"),
        "created": ident.get("created"),
        "psnr_masked": _latest_psnr(Path(path), selected),
    }


# ---------------------------------------------------------------- 子命令 --

def _do_init(args, cfg) -> int:
    """建包 + 表单 + init 起点（编排在 `avatar/init.py::create_bundle`）。"""
    from ..avatar import create_bundle

    bundle, structure_path = create_bundle(
        _avatars_root(args, cfg), dataset=args.dataset, name=args.name,
        subject=args.subject, config=args.config,
        fit_mask=args.fit_mask, fit_mask_dilate=args.fit_mask_dilate,
        repair_mask=args.repair_mask, repair_mask_dilate=args.repair_mask_dilate,
        cfg=cfg, device=args.device)
    fit_mask = bundle.profile.mask_for("fit")
    repair_mask = bundle.profile.mask_for("repair")
    print(f"[init] {bundle.root}（{structure_path.name}，"
          f"fit {fit_mask['kind']}/{fit_mask['dilate']}，"
          f"repair {repair_mask['kind']}/{repair_mask['dilate']}）")
    return 0


def _do_repair(args, cfg) -> int:
    """只生成修复图（不训练），产物固定在 `<dir>/data/repairs/`。"""
    from ..avatar import Bundle, ensure_repairs
    from ..data.datasets import resolve_dataset_dir

    bundle = Bundle.open(args.dir)
    bundle.profile.payload.setdefault("dataset", {})
    dataset = (bundle.profile.payload.get("dataset") or {}).get("name") or \
        bundle.profile.subject
    dataset_dir = resolve_dataset_dir(cfg, dataset)
    if not bundle.has_model("fit"):
        raise SystemExit("[error] repair 依赖同 avatar 的 fit 模型；先训练 fit")
    # 显式 repair 命令也走阶段模板（与 train repair 的生成参数一致）；
    # 否则 generate 会自己再 load 一份默认值，忽略实例覆盖。
    from ..pipeline.stages import apply_stage
    apply_stage(cfg, "repair")
    path = ensure_repairs(bundle, cfg=cfg, dataset_dir=dataset_dir,
                          base_stage="fit", force=bool(args.force))
    bundle.write_checksums()
    print(f"[repair] {path}（{len(list(path.glob('*.png')))} 张）")
    return 0


def _do_copy(args, cfg) -> int:
    from ..avatar import Bundle

    bundle = Bundle.open(args.dir)
    moved = bundle.copy(_avatars_root(args, cfg), name=args.name,
                        reset_from=args.reset_from)
    # 分叉要能追溯来源：写进 profile.lineage（不靠目录堆旧文件）
    from datetime import datetime

    moved.profile.payload.setdefault("lineage", []).append({
        "kind": "copy", "source": str(bundle.root),
        "reset_from": args.reset_from,
        "at": datetime.now().astimezone().isoformat(timespec="seconds")})
    moved.save_profile()
    moved.write_checksums()
    print(f"[copy] {bundle.root} → {moved.root}")
    if args.reset_from:
        print(f"  已从 {args.reset_from} 起重置（旧状态留在源 avatar）")
    problems = moved.verify()
    if problems:
        print("  [warn] verify 未通过：", *problems, sep="\n    - ")
        return 1
    return 0


def _do_train(args, cfg) -> int:
    import yaml

    from ..avatar import Bundle, run_stage
    from ..data.datasets import resolve_dataset_dir

    bundle = Bundle.open(args.dir)
    dataset = (bundle.profile.payload.get("dataset") or {}).get("name") or \
        bundle.profile.subject
    dataset_dir = resolve_dataset_dir(cfg, dataset)
    instance = None
    if args.config is not None:
        if not args.config.is_file():
            raise SystemExit(f"[error] 找不到实例配置：{args.config}")
        instance = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    if args.eval_frames is not None and args.eval_frames != -1 and \
            args.eval_frames <= 0:
        raise SystemExit("[error] --eval-frames 应为 -1 或正整数")

    run_stage(bundle, stage=args.stage, dataset_dir=dataset_dir, cfg=cfg,
              instance=instance, iterations=args.iterations,
              device=args.device,
              force=bool(args.force))

    # 训练完成即评测一次：模型/阶段参数已经登记，评测产物进 eval/<stage>/。
    # 评测失败不回滚训练（模型是有效产物），但必须明确告知。
    if not args.no_eval:
        from ..avatar.eval import evaluate_bundle

        print(f"\n[train] 自动评测 {args.stage}（--no-eval 可关闭）…", flush=True)
        try:
            result = evaluate_bundle(bundle, stage=args.stage,
                                     frames=args.eval_frames)
        except (Exception, SystemExit) as exc:                 # noqa: BLE001
            print(f"[warn] 自动评测失败：{type(exc).__name__}: {exc}\n"
                  f"        模型已登记；可手动重跑："
                  f"eval {args.dir} --stage {args.stage}",
                  file=sys.stderr)
            return 0
        if int(result.get("exit", 0)) != 0:
            print(f"[warn] 自动评测退出码 {result['exit']}；模型已登记，"
                  f"可手动重跑 eval：{args.dir} --stage {args.stage}",
                  file=sys.stderr)
    return 0


def _do_import(args, cfg) -> int:
    from ..avatar import import_legacy

    bundle = import_legacy(
        args.model_dir, avatars_root=_avatars_root(args, cfg),
        subject=args.subject, name=args.name, dataset=args.dataset,
        dataset_dir=args.dataset_dir)
    problems = bundle.verify()
    print(f"[import] {args.model_dir} → {bundle.root}")
    print(f"  model : {bundle.profile.selected}（stage {bundle.model_entry()['stage']}）")
    if problems:
        print("  [warn] verify 未通过：", *problems, sep="\n    - ")
        return 1
    print("  verify: ok")
    return 0


def _do_ls(args, cfg) -> int:
    from ..avatar import read_profile

    root = _avatars_root(args, cfg)
    rows = []
    for path in sorted(root.glob("*/*/")):
        profile_path = path / "profile.yaml"
        if not profile_path.is_file():
            continue
        try:
            profile = read_profile(profile_path)
        except (OSError, ValueError) as exc:
            rows.append({"dir": str(path), "error": str(exc)})
            continue
        row = _summary(profile, path)
        if args.subject and row["subject"] != args.subject:
            continue
        rows.append(row)
    if args.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False))
        return 0
    if not rows:
        print(f"[avatar] {root} 下还没有 avatar")
        return 0
    print(f"{'subject':12s} {'name':16s} {'selected':14s} {'models':26s} "
          f"{'PSNR(mask)':>10s} {'gaussians':>9s}")
    for row in rows:
        if "error" in row:
            print(f"{row['dir']}: {row['error']}")
            continue
        print(f"{row['subject']:12s} {row['name']:16s} {row['selected']:14s} "
              f"{','.join(row['models'])[:26]:26s} {row['psnr_masked']:>10s} "
              f"{str(row['gaussians'] or '-'):>9s}")
    return 0


def _do_info(args) -> int:
    from ..avatar import Bundle

    bundle = Bundle.open(args.dir)
    payload = bundle.profile.to_dict()
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        import yaml

        print(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False))
    return 0


def _do_verify(args) -> int:
    from ..avatar import Bundle

    bundle = Bundle.open(args.dir)
    problems = bundle.verify()
    if not problems:
        print(f"[verify] ok：{bundle.root}")
        return 0
    print(f"[verify] {len(problems)} 个问题：")
    for item in problems:
        print(f"  - {item}")
    return 1


def _do_gc(args) -> int:
    from ..avatar import Bundle

    bundle = Bundle.open(args.dir)
    result = bundle.gc(keep_checkpoints=args.keep_checkpoints,
              drop_cache=args.drop_cache)
    print(f"[gc] 删除 {len(result['removed'])} 个文件，释放 "
          f"{result['freed_mib']} MiB")
    problems = bundle.verify()
    if problems:
        print("  [warn] gc 后 verify 未通过：", *problems, sep="\n    - ")
        return 1
    return 0


def _do_eval(args, cfg) -> int:
    """评测（编排在 `avatar/eval.py::evaluate_bundle`）。"""
    from ..avatar import Bundle
    from ..avatar.eval import evaluate_bundle

    bundle = Bundle.open(args.dir)
    result = evaluate_bundle(
        bundle, stage=args.stage, frame_mode=args.frame_mode,
        frames=args.frames, no_lpips=args.no_lpips,
        lpips_frames=args.lpips_frames, mask=args.mask,
        mask_dilate=args.mask_dilate)
    return int(result.get("exit", 0))


def _now_tag() -> str:
    from datetime import datetime

    return datetime.now().strftime("%Y-%m-%dT%H-%M-%S")


# ---------------------------------------------------------------- 入口 --

def main(argv: list[str] | None = None) -> int:
    from ..config import load_config

    args = build_parser().parse_args(argv)
    cfg = load_config()
    handler = {
        "init": _do_init,
        "repair": _do_repair,
        "copy": _do_copy,
        "train": _do_train,
        "import": _do_import,
        "ls": _do_ls,
        "info": _do_info,
        "verify": _do_verify,
        "gc": _do_gc,
        "eval": _do_eval,
    }[args.verb]
    try:
        if args.verb in ("init", "repair", "copy", "train", "import", "ls",
                         "eval"):
            return handler(args, cfg)
        return handler(args)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"[error] {exc}") from None


if __name__ == "__main__":
    raise SystemExit(main())
