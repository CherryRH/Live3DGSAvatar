"""渲染测试命令：CLI 解析、配置合并与入口。

实现见 `live3dgsavatar.evaluation.render_report`；`scripts/render_test.py` 只
做转发。
"""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

from ..config import (Config, load_config, output_dir_for, resolve_data_dir,
                      resolve_model_config, resolve_model_ply)
from ..evaluation.render_report import run

# ------------------------------------------------------------------ CLI --


def _normalize_argv(argv: list[str]) -> list[str]:
    """把 `--work_name` 这类**选项名**规整成 `--work-name`（两种写法都接受）。

    只改以 `--` 开头的 token，不能碰取值：`--subject my_name` 必须保持
    `my_name`，路径里的下划线也不能被改写。
    """
    out: list[str] = []
    for token in argv:
        if token.startswith("--"):
            # 只规整**选项名**：`--ply=path/to_model.ply` 的值里有下划线，
            # 整串 replace 会把它改成不存在的路径。
            name, sep, value = token.partition("=")
            token = name.replace("_", "-") + sep + value
        out.append(token)
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="渲染测试（本项目 core vs 数据集原图）")
    p.add_argument("--subject", default=None, help="模型所属对象（models/<对象>/...）")
    p.add_argument("--work-name", default=None,
                   help="主模型版本名（models/<对象>/<版本>/）")
    p.add_argument("--work-names", nargs="+", default=None,
                   help="多版本对比：依次给出多个版本名；第一个为主版本。"
                        "省略则只渲染 --work-name")
    p.add_argument("--dataset", default=None,
                   help="用哪个数据集评测（datasets/<名字>，必须是标准数据集；"
                        "默认取 --subject 同名数据集）")
    p.add_argument("--frames", type=int, default=None,
                   help="评测多少帧；-1 表示全部。缺省时 heldout 模式取全部"
                        "留出集，其他模式取 render.frames")
    p.add_argument("--frame-mode",
                   choices=("stratified", "all", "head", "tail", "random",
                            "heldout"),
                   default="stratified",
                   help="取帧方式：stratified=按 |yaw| 分桶×正负分层抽样"
                        "（默认，预算见 render.stratified_frames）、"
                        "all=全部帧（量大）、head/tail/random=时间轴切片"
                        "（只用于调试图）、heldout=旧口径末尾 test_ratio")
    p.add_argument("--test-ratio", type=float, default=None,
                   help="heldout 模式下留出集比例（默认取 train.pipeline.test_ratio）")
    p.add_argument("--seed", type=int, default=None,
                   help="random 模式的随机种子（默认取配置）")
    p.add_argument("--save-video", action="store_true",
                   help="写对比视频（默认不写，省时间；指标/报告/showcase 照常）")
    p.add_argument("--video-fps", type=float, default=None,
                   help="对比视频帧率（默认取配置，30 = 实时指标口径）")
    # `default=None`：脚本不硬编码业务默认量，未给时在 `_finalize` 里取 0
    p.add_argument("--frame-offset", type=int, default=None,
                   help="起始帧（仅 head 模式生效）")
    p.add_argument("--batch-size", type=int, default=1,
                   help="批大小（默认 1；FPS 按单帧口径统计）")
    p.add_argument("--output-dir", type=Path, default=None,
                   help="产物根目录（默认 output/render_test/<对象>/<版本>/；数据集不同时追加 /<数据集>）")
    p.add_argument("--save-images", action="store_true",
                   help="额外落盘渲染 PNG（默认只出对比视频；多模型时按版本分子目录）")
    p.add_argument("--large-angle", dest="large_angle", action="store_true",
                   default=True, help="额外算大角度指标（默认开，±45° 视角变化）")
    p.add_argument("--no-large-angle", dest="large_angle", action="store_false",
                   help="关闭大角度指标")
    p.add_argument("--large-angle-yaws", default="45,-45",
                   help="大角度指标用的 yaw（逗号分隔，默认 45,-45）")
    p.add_argument("--camera-orbit", dest="camera_orbit",
                   action="store_true", default=True,
                   help="额外算相机绕转的无参考指标（纯头；默认开）")
    p.add_argument("--no-camera-orbit", dest="camera_orbit",
                   action="store_false", help="关闭相机绕转指标")
    p.add_argument("--camera-orbit-yaws", default="45,-45,60,-60",
                   help="相机绕转指标用的 yaw（默认 45,-45,60,-60）")
    p.add_argument("--showcase", dest="showcase", action="store_true",
                   default=True,
                   help="额外输出展示拼图（默认开）：纯头为 head yaw，"
                        "复合拓扑额外再出一张 camera yaw")
    p.add_argument("--no-showcase", dest="showcase", action="store_false",
                   help="不输出展示视频")
    p.add_argument("--showcase-frames", type=int, default=8,
                   help="兼容参数；展示已改为固定 8 张 2x4 拼图")
    p.add_argument("--showcase-fps", type=float, default=None,
                   help="展示视频帧率（默认与 --video-fps 一致）")
    p.add_argument("--showcase-frame", type=int, default=None,
                   help="展示用的基础帧下标（默认取已加载数据中 |yaw|+|pitch| 最小的一帧）")
    p.add_argument("--head-turn", dest="head_turn", action="store_true",
                   help="展示改为头/颈骨骼转（0/30/60/90），躯干保持不动；"
                        "用于 unified 的渲染过程检查，不是 GUI 相机绕转")
    p.add_argument("--frontface", action="store_true",
                   help="只渲染朝向相机的高斯（背面剔除）")
    p.add_argument("--no-lpips", action="store_true",
                   help="跳过 LPIPS（首次使用需下载 AlexNet 权重）")
    p.add_argument("--lpips-frames", type=int, default=None,
                   help="LPIPS 抽样帧数；缺省=全部，0=不算")
    p.add_argument("--ply", type=Path, default=None,
                   help="直接评一个 PLY（如 output/train 的 checkpoint）；"
                        "需同时给 --subject/--work-name 作为报告名")
    p.add_argument("--profile", action="store_true",
                   help="额外输出 deform / 光栅化分阶段耗时（诊断用）")
    p.add_argument("--regions", dest="regions", action="store_true",
                   default=None,
                   help="额外计算分区域指标（头/颈带/躯干，区别于 --region）；"
                        "默认取配置的 regions.enabled；未配置时为 false")
    p.add_argument("--no-regions", dest="regions", action="store_false",
                   help="关闭分区域指标")
    p.add_argument("--region-masks", type=Path, default=None,
                   help="区域掩码路径（默认 <数据集>/region_masks.npz）")
    p.add_argument("--mask", choices=("full", "surface"), default=None,
                   help="指标 mask 口径；缺省读模型的 mask.json，"
                        "复合拓扑没有记录时用 full；纯头缺省 surface")
    p.add_argument("--mask-dilate", type=int, default=None,
                   help="surface mask 外扩像素（缺省用模型记录里的）")
    p.add_argument("--background", type=float, nargs=3, default=None,
                   metavar=("R", "G", "B"), help="背景色")
    p.add_argument("--tex-size", type=int, default=None)
    p.add_argument("--num-basis-in", type=int, default=None)
    p.add_argument("--num-basis-blend", type=int, default=None)
    p.add_argument("--mlp-hidden", type=int, nargs="+", default=None)
    p.add_argument("--no-weight-proj", action="store_true")
    p.add_argument("--dry-run", action="store_true",
                   help="无需 GPU：用真实模型 + 合成帧验证形状与约定")
    import sys as _sys

    raw = list(_sys.argv[1:] if argv is None else argv)
    return p.parse_args(_normalize_argv(raw))


#: 这些取帧方式缺省评**全部帧**；`stratified` 用固定预算，时间轴切片用小样本。
FULL_FRAME_MODES = ("all", "heldout")


def default_frames(mode: str, cfg) -> int:
    """未给 `--frames` 时的帧数。

    - `stratified`（默认）：`render.stratified_frames`（200）。分层抽样本身保证
      每个 (|yaw| 桶 × 正负) 格都被覆盖，所以不需要评全量；整体指标只覆盖这 N 帧。
    - `all` / `heldout`：`-1`（全部）。
    - `head` / `tail` / `random`：`render.frames`（20）。

    曾经这里固定取 `render.frames`(=20)，配合 `--frame-mode head` 的默认值，
    会把训练帧当评测集写进 report。抽成函数是为了能被无 GPU 的测试直接钉住。
    """
    mode = str(mode)
    if mode == "stratified":
        return int(cfg.get("render.stratified_frames", 200))
    if mode in FULL_FRAME_MODES:
        return -1
    return int(cfg.get("render.frames", 20))


def _work_name_list(primary: str | None, raw: list[str] | None) -> list[str]:
    """合并 `--work-name` 与 `--work-names`，去重并保持顺序。"""
    names: list[str] = []
    if primary:
        names.append(str(primary))
    for item in raw or []:
        for name in str(item).split(","):
            name = name.strip()
            if name and name not in names:
                names.append(name)
    return names


def _validate(args: argparse.Namespace) -> None:
    for name in ("frames", "batch_size"):
        v = getattr(args, name)
        if v is not None and v == 0:
            raise SystemExit(f"[error] --{name.replace('_', '-')} 不能为 0")
    if args.frames is not None and args.frames < -1:
        raise SystemExit("[error] --frames 应为 -1 或正整数")
    if args.showcase_frames <= 0:
        raise SystemExit("[error] --showcase-frames 必须为正")
    if args.showcase_fps is not None and args.showcase_fps <= 0:
        raise SystemExit("[error] --showcase-fps 必须为正")
    if args.showcase_frame is not None and args.showcase_frame < 0:
        raise SystemExit("[error] --showcase-frame 不能为负")
    if args.lpips_frames is not None and args.lpips_frames < 0:
        raise SystemExit("[error] --lpips-frames 不能为负")


def _finalize(args: argparse.Namespace, cfg: Config) -> argparse.Namespace:
    """把配置与 CLI 合并成最终参数。"""
    # 先记下哪些结构参数是**用户显式给的**：只有那时才用它覆盖 PLY 的自描述，
    # 否则会让"模型结构与配置默认值不一致"的文件被错误加载。
    args.frame_offset = 0 if args.frame_offset is None else int(args.frame_offset)
    args.test_ratio = float(cfg.get("train.pipeline.test_ratio", 0.3)
                            if args.test_ratio is None else args.test_ratio)
    if not 0.0 <= args.test_ratio < 1.0:
        raise SystemExit(
            f"[error] --test-ratio 应在 [0, 1)，实际 {args.test_ratio}")
    args.seed = int(cfg.get("render.test_seed", 0)
                   if args.seed is None else args.seed)
    args.video_fps = float(cfg.get("render.video_fps", 30.0)
                           if args.video_fps is None else args.video_fps)
    args.showcase_fps = float(args.video_fps if args.showcase_fps is None
                              else args.showcase_fps)
    args._explicit_tex_size = args.tex_size is not None
    args._explicit_basis_in = args.num_basis_in is not None
    args._explicit_basis_blend = args.num_basis_blend is not None
    args._explicit_mlp_hidden = args.mlp_hidden is not None
    if args.subject is not None:
        cfg.set("subject", args.subject)
    names = _work_name_list(args.work_name, args.work_names)
    if not names and args.ply is not None:
        names = [Path(args.ply).parent.name]
    if not (str(cfg.get("subject") or "").strip() and names):
        raise SystemExit(
            "[error] 需要指定模型：--subject 与 --work-name/--work-names\n"
            "        例如 --subject <对象> --work-name <版本>\n"
            "        或 --subject <对象> --work-names base base_post_r2")
    args.subject = str(cfg.get("subject"))
    args.work_names = names
    args.work_name = names[0]
    args._multi = len(names) > 1
    cfg.set("work_name", args.work_name)

    # 数据集：必须是标准数据集（datasets/<名字>，含 images/ + render_inputs.npz）。
    # 不允许直接指任意目录 —— 数据集的构建走 scripts/build_dataset.py，渠道唯一。
    from live3dgsavatar.data.datasets import resolve_dataset_dir

    args.dataset = str(args.dataset or args.subject)
    # ⚠️ 不能改 cfg 的 subject：模型路径是按 subject 拼的，
    # 改了就会去找 `models/<数据集>/<版本>/model.ply`（渲染别的数据集时必错）
    try:
        args.data = resolve_dataset_dir(cfg, args.dataset)
        if args.ply is not None:
            ply = Path(args.ply).expanduser()
            if not ply.is_file():
                raise SystemExit(f"[error] --ply 不存在：{ply}")
            if len(names) != 1:
                raise SystemExit("[error] --ply 只支持单模型（一个 --work-name）")
            args.plies = [ply]
            sibling = ply.parent / "config.yaml"
            args.model_configs = [sibling if sibling.is_file() else None]
        else:
            args.plies = []
            args.model_configs = []
            for name in names:
                cfg.set("work_name", name)
                args.plies.append(resolve_model_ply(cfg))
                args.model_configs.append(resolve_model_config(cfg))
    except (FileNotFoundError, ValueError) as e:
        # 模型/数据集缺一不可，错误要能直接指出该补哪个
        raise SystemExit(f"[error] {e}") from None
    finally:
        cfg.set("work_name", args.work_name)
    args.ply = args.plies[0]
    args.model_config = args.model_configs[0]
    args.gt_dir = args.data / str(cfg.get("paths.image_subdir", "images"))

    # 多模型时不要覆盖单模型目录：默认用 `<主版本>_multi` 作为对比实验名。
    out_work = args.work_name if not args._multi else f"{args.work_name}_multi"
    out_root = (Path(args.output_dir) if args.output_dir
                else output_dir_for(cfg, "render_test", args.subject,
                                    out_work, args.dataset))
    args.output_dir = out_root

    # 缺省帧数跟着取帧方式走：heldout 默认评**整个**留出集（与 EVALUATION.md
    # 一致）；其余模式沿用 render.frames 的抽样默认，避免"点一下就跑半小时"。
    # 曾经这里固定取 render.frames=20，配合 head 默认值会把训练帧当评测集。
    if args.frames is None:
        args.frames = default_frames(args.frame_mode, cfg)
    if args.lpips_frames is None:
        default_lpips = int(cfg.get("render.eval_lpips_frames", 30))
        args.lpips_frames = None if default_lpips <= 0 else default_lpips
    else:
        args.frames = int(args.frames)
    args.batch_size = int(cfg.get("render.batch_size", 1)
                          if args.batch_size is None else args.batch_size)
    if args.tex_size is None:
        args.tex_size = int(cfg.get("model.network.tex_size", 256))
    if args.num_basis_in is None:
        args.num_basis_in = int(cfg.get("model.network.num_basis_in", 129))
    if args.num_basis_blend is None:
        args.num_basis_blend = int(cfg.get("model.network.num_basis_blend", 20))
    if args.mlp_hidden is None:
        args.mlp_hidden = list(cfg.get("model.network.mlp_hidden") or [])
    args.use_weight_proj = (not args.no_weight_proj) and bool(
        cfg.get("model.network.use_weight_proj", True))
    args._explicit_background = args.background is not None
    if args.background is None:
        args.background = [float(x) for x in cfg.get("render.background", [0, 0, 0])]
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _validate(args)
    cfg = load_config()
    args = _finalize(args, cfg)
    args._command = shlex.join(sys.argv)
    return run(args, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
