"""`avatar eval` 的编排：把评测产物写进 `eval/<stage>/<run>/`。

`render_test` 仍按"ply 同级目录的 config.yaml"找结构；avatar 不存那份文件，
这里在临时目录派生一份（软链模型 + 写 `profile.structure`），评测完立刻清理。
"""

from __future__ import annotations

import json
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

__all__ = ["evaluate_bundle", "run_tag"]


def run_tag() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H-%M-%S")


def evaluate_bundle(bundle, *, stage: str | None = None,
                    frame_mode: str | None = None, frames: int | None = None,
                    no_lpips: bool = False,
                    lpips_frames: int | None = None,
                    mask: object = None,
                    mask_dilate: int | None = None) -> dict:
    """评测某个阶段并返回摘要（同时写入 `eval/<stage>/<run>/`）。

    返回：`{"stage", "run", "out", "report", "psnr_masked"}`。
    """
    profile = bundle.profile
    dataset = (profile.payload.get("dataset") or {}).get("name") or profile.subject
    entry = bundle.model_entry(stage or profile.payload.get("selected"))
    ply = bundle.root / str(entry["file"])
    # mask 是阶段参数：显式参数 > profile.masks[该阶段] > 旧全局 mask > surface。
    from ..data.masks import MaskSpec

    base = MaskSpec.from_dict(profile.mask_for(str(entry["stage"])))
    if mask is None:
        spec = base
    elif hasattr(mask, "kind"):
        spec = MaskSpec(kind=str(mask.kind), dilate=int(mask.dilate))
    elif isinstance(mask, dict):
        spec = MaskSpec.from_dict(mask)
    else:
        # 只覆盖 kind 时沿用阶段 mask 的 dilate
        spec = MaskSpec(kind=str(mask), dilate=base.dilate)
    if mask_dilate is not None:
        spec = MaskSpec(kind=spec.kind, dilate=int(mask_dilate))
    run = f"{run_tag()}_{frame_mode or 'stratified'}"
    out = bundle.eval_dir / str(entry["stage"]) / run
    out.mkdir(parents=True, exist_ok=True)

    work = Path(tempfile.mkdtemp(prefix="avatar-eval-"))
    try:
        (work / "model.ply").symlink_to(ply.resolve())
        import yaml

        (work / "config.yaml").write_text(
            yaml.safe_dump({"model": profile.payload.get("structure") or {}},
                           sort_keys=False), encoding="utf-8")
        argv = ["--subject", profile.subject, "--work-name", str(entry["stage"]),
                "--dataset", str(dataset), "--ply", str(work / "model.ply"),
                "--output-dir", str(out),
                "--mask", spec.kind,
                "--mask-dilate", str(int(spec.dilate))]
        if frame_mode:
            argv += ["--frame-mode", frame_mode]
        if frames is not None:
            argv += ["--frames", str(frames)]
        if no_lpips:
            argv.append("--no-lpips")
        if lpips_frames is not None:
            argv += ["--lpips-frames", str(lpips_frames)]
        print(f"[eval] {bundle.root} / {entry['stage']} → {out}")
        from ..commands import render_test as render_cli

        code = render_cli.main(argv)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    if code != 0:
        return {"stage": entry["stage"], "run": run, "out": out,
                "report": None, "psnr_masked": None, "exit": code}

    report = out / "report.json"
    psnr = None
    if report.is_file():
        payload = json.loads(report.read_text(encoding="utf-8"))
        q = (payload.get("quality") or {}).get("psnr_masked") or {}
        if q.get("median") is not None:
            psnr = float(q["median"])
            print(f"  PSNR(mask) {psnr:.2f} dB  n={q.get('n')}")
    bundle.write_checksums()
    return {"stage": entry["stage"], "run": run, "out": out,
            "report": report if report.is_file() else None,
            "psnr_masked": psnr, "exit": 0}
