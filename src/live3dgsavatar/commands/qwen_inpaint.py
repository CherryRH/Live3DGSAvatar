"""Qwen-Image-Edit-2511 补全命令：CLI 解析与结果落盘。

实际推理在 `live3dgsavatar.inpaint.qwen`；本文件只做参数、配置合并和打印。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..inpaint.qwen import InpaintRequest, QwenInpainter, resolve_mode
from ..inpaint.settings import InpaintSettings


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Qwen-Image-Edit-2511 图像补全（独立环境；见 docs/INPAINT.md）")
    p.add_argument("--source", type=Path, required=True,
                   help="待补全图像；mask 外像素将严格保留")
    p.add_argument("--mask", type=Path, default=None,
                   help="白=生成，黑=保留；native 模式必填，edit 模式可选用作输出合成")
    p.add_argument("--reference", type=Path, action="append", default=[],
                   help="身份/外观参考图，可重复；native 进 VLM，edit 还进 transformer")
    p.add_argument("--out", type=Path, required=True, help="输出图像路径（建议 .png）")
    p.add_argument("--mode", choices=("auto", "native", "edit"), default="auto",
                   help="auto：有 mask→native（参考图进 VLM 条件），只有参考图→edit；"
                        "native 是原生 mask inpaint，edit 是多图编辑 + mask 合成")
    p.add_argument("--prompt", default=None, help="覆盖 configs/system.yaml::inpaint.prompt")
    p.add_argument("--negative-prompt", default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--true-cfg-scale", type=float, default=None)
    p.add_argument("--model-dir", type=Path, default=None)
    p.add_argument("--offload", action=argparse.BooleanOptionalAction, default=None,
                   help="默认启用 CPU offload（4090 24GB 用）")
    p.add_argument("--vae-tiling", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--save-generated", type=Path, default=None,
                   help="额外保存未做 mask 合成的原生成结果（诊断用）")
    p.add_argument("--json-out", type=Path, default=None,
                   help="默认写 <out 同目录>/<out stem>.json")
    p.add_argument("--force", action="store_true", help="允许覆盖已有输出图像")
    p.add_argument("--quiet", action="store_true", help="关闭扩散进度条")
    return p.parse_args(argv)


def _preflight(args: argparse.Namespace) -> None:
    from PIL import Image

    for label, path in [("source", args.source), ("mask", args.mask),
                        *[("reference", p) for p in args.reference]]:
        if path is not None and not path.is_file():
            raise FileNotFoundError(f"{label} 不存在：{path}")
    with Image.open(args.source) as image:
        source_size = image.size
    if args.mask is not None:
        with Image.open(args.mask) as image:
            if image.size != source_size:
                raise ValueError(
                    f"mask 尺寸 {image.size} != source 尺寸 {source_size}：{args.mask}")
    out = args.out.expanduser().resolve()
    if out.exists() and not args.force:
        raise FileExistsError(
            f"输出已存在：{out}\n  换一个 --out，或加 --force 明确覆盖")
    if args.save_generated and args.save_generated.expanduser().resolve() == out:
        raise ValueError("--save-generated 不能和 --out 是同一个文件")
    out.parent.mkdir(parents=True, exist_ok=True)


def _metadata(args: argparse.Namespace, settings: InpaintSettings,
              mode: str, result, out: Path) -> dict:
    return {
        "model": "Qwen/Qwen-Image-Edit-2511",
        "quantization": {
            "transformer": "GGUF Q4_K_M",
            "text_encoder": "Qwen2.5-VL-7B-Instruct bnb-4bit",
        },
        "mode": mode,
        "mask_composited": result.mask_composited,
        "source": str(args.source.expanduser().resolve()),
        "mask": str(args.mask.expanduser().resolve()) if args.mask else None,
        "references": [str(p.expanduser().resolve()) for p in args.reference],
        "prompt": result.prompt_used,
        "negative_prompt": settings.negative_prompt,
        "steps": settings.steps,
        "true_cfg_scale": settings.true_cfg_scale,
        "seed": settings.seed,
        "offload": settings.offload,
        "vae_tiling": settings.vae_tiling,
        "image": str(out),
        "raw_generated": str(args.save_generated.expanduser().resolve())
        if args.save_generated else None,
        "elapsed_seconds": round(result.elapsed_s, 3),
        "peak_vram_bytes": result.peak_vram_bytes,
        "peak_reserved_bytes": result.peak_reserved_bytes,
        "peak_rss_bytes": result.peak_rss_bytes,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        _preflight(args)
        mode = resolve_mode(
            args.mode,
            has_mask=args.mask is not None,
            references=len(args.reference),
        )
        from live3dgsavatar.config import load_config

        cfg = load_config()
        settings = InpaintSettings.from_config(cfg, model_dir=args.model_dir)
        settings = settings.with_overrides(
            prompt=args.prompt,
            negative_prompt=args.negative_prompt,
            steps=args.steps,
            seed=args.seed,
            true_cfg_scale=args.true_cfg_scale,
            offload=args.offload,
            vae_tiling=args.vae_tiling,
        )
        settings.validate()
        out = args.out.expanduser().resolve()
        print(f"[qwen] mode={mode} source={args.source} mask={args.mask} "
              f"refs={len(args.reference)}", flush=True)
        with QwenInpainter(settings, mode) as inpainter:
            inpainter.pipeline.set_progress_bar_config(disable=args.quiet)
            result = inpainter.generate(InpaintRequest(
                source=args.source.expanduser().resolve(),
                mask=args.mask.expanduser().resolve() if args.mask else None,
                references=tuple(p.expanduser().resolve() for p in args.reference),
                prompt=settings.prompt,
                negative_prompt=settings.negative_prompt,
                steps=settings.steps,
                true_cfg_scale=settings.true_cfg_scale,
                seed=settings.seed,
            ))
        result.image.save(out)
        if args.save_generated:
            raw = args.save_generated.expanduser().resolve()
            raw.parent.mkdir(parents=True, exist_ok=True)
            result.raw_image.save(raw)
        json_out = (args.json_out.expanduser().resolve() if args.json_out
                    else out.with_suffix(".json"))
        json_out.parent.mkdir(parents=True, exist_ok=True)
        metadata = _metadata(args, settings, mode, result, out)
        json_out.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
        print(
            f"[qwen] 完成 {result.elapsed_s:.1f}s  "
            f"peak VRAM={result.peak_vram_bytes / 1024**3:.2f} GiB  "
            f"reserved={result.peak_reserved_bytes / 1024**3:.2f} GiB  "
            f"RSS={result.peak_rss_bytes / 1024**3:.2f} GiB\n"
            f"[qwen] image={out}\n[qwen] json={json_out}")
        return 0
    except (FileNotFoundError, FileExistsError, ValueError, RuntimeError) as exc:
        print(f"[qwen] 错误：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
