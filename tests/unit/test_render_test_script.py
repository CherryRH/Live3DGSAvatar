"""`scripts/render_test.py` 里可以离线验证的部分（不需要 GPU）。

模型目录与 work-name 是**一一对应**的（前端也按这个约定找模型），
所以渲染测试只认一个 `model.ply`；`--ply` 只是显式覆盖。

这里覆盖三件事：

1. 帧偏移时 GT 必须跟着走（曾经只偏移渲染、不偏移 GT，PSNR 全是错的）
2. 每个实验的产物落在自己的目录里（不同 work-name 互不覆盖）
3. 对比图是"原图 | 渲染"两格横排，格子上带 PSNR 标签
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "render_test.py"
COMMAND = REPO_ROOT / "src" / "live3dgsavatar" / "commands" / "render_test.py"
IMPL = REPO_ROOT / "src" / "live3dgsavatar" / "evaluation" / "render_report.py"


def _impl():
    from live3dgsavatar.evaluation import render_report
    return render_report


def _cli():
    from live3dgsavatar.commands import render_test
    return render_test


# ------------------------------------------------------------------ 拼图 --


def test_comparison_has_two_panels_side_by_side(tmp_path) -> None:
    m = _impl()
    from PIL import Image

    panel = np.zeros((8, 8, 3), np.uint8)
    out = tmp_path / "diff" / "00000.png"
    m.write_comparison(out, [("target 00000", panel),
                             ("render  27.18 dB", panel)])

    img = Image.open(out)
    # 两格横排 + 4 px 间隔；高度 = 图高 + 标签条
    assert img.size == (8 * 2 + 4, 8 + 20)


def test_comparison_ignores_empty_panels(tmp_path) -> None:
    m = _impl()
    out = tmp_path / "c.png"
    m.write_comparison(out, [])
    assert not out.exists()


# -------------------------------------------------------------- 产物目录 --


def test_output_dir_is_per_experiment() -> None:
    """产物按对象/版本分层，不同实验互不覆盖。"""
    src = COMMAND.read_text(encoding="utf-8")
    assert 'output_dir_for(cfg, "render_test"' in src


def test_multi_model_comparison_is_supported() -> None:
    """单模型仍走原路径；`--work-names` 支持一次比较多个版本。"""
    command = COMMAND.read_text(encoding="utf-8")
    impl = IMPL.read_text(encoding="utf-8")
    assert "--work-names" in command
    assert "compose_panels" in impl
    assert "resolve_models" not in command + impl, "仍按显式版本名找模型，不扫描目录"


# ------------------------------------------------------------------ GT 偏移 --


def test_load_gt_composites_alpha_background(tmp_path) -> None:
    """带软 alpha 的新数据集不能把采集白墙直接当成 GT 背景。"""
    from PIL import Image

    m = _impl()
    gt_dir = tmp_path / "images"
    gt_dir.mkdir()
    rgba = np.zeros((4, 4, 4), np.uint8)
    rgba[..., :3] = 230
    rgba[0, 0, 3] = 255
    rgba[0, 0, :3] = 10
    # 软边：直通 RGB=200、alpha=128，正确合成应为 200*128/255≈100，
    # 而不是 alpha>127 直接拿 200。
    rgba[1, 1] = [200, 200, 200, 128]
    Image.fromarray(rgba).save(gt_dir / "00000.png")

    class Args:
        background = [0.0, 0.0, 0.0]

    args = Args(); args.gt_dir = gt_dir
    got = m.load_gt(args, [0])
    rgb, mask = got[0]
    assert tuple(rgb[0, 0]) == (10, 10, 10)
    assert mask[1, 1]
    assert tuple(rgb[1, 1]) == (100, 100, 100)
    assert not mask[2, 2]
    assert tuple(rgb[2, 2]) == (0, 0, 0)


def test_load_gt_follows_frame_offset(tmp_path) -> None:
    """`--frame-offset N` 时 GT 必须取第 N 帧起，否则 PSNR 无意义。"""
    from PIL import Image

    m = _impl()
    gt_dir = tmp_path / "images"
    gt_dir.mkdir()
    for i in range(4):
        arr = np.full((4, 4, 4), i, np.uint8)
        arr[..., 3] = 255
        Image.fromarray(arr).save(gt_dir / f"{i:05d}.png")

    class Args:
        background = [0.0, 0.0, 0.0]

    args = Args()
    args.gt_dir = gt_dir
    got = m.load_gt(args, [0, 1], offset=2)
    assert sorted(got) == [0, 1]
    # 第 0 格应是数据集第 2 帧（像素值 2）
    assert int(got[0][0][0, 0, 0]) == 2
    assert int(got[1][0][0, 0, 0]) == 3


# ------------------------------------------------------ 参数与产物组织 --


def test_cli_takes_multiple_work_names() -> None:
    m = _cli()
    args = m.parse_args([
        "--subject", "crh_1",
        "--work-names", "base", "base_post_r2,wk1116_mask_r2",
        "--dataset", "crh_1",
    ])
    assert args.work_names == ["base", "base_post_r2,wk1116_mask_r2"]
    assert m._work_name_list(None, args.work_names) == [
        "base", "base_post_r2", "wk1116_mask_r2"]


def test_cli_takes_model_and_dataset(tmp_path) -> None:
    """两个参数：模型（subject/work-name）与数据集（datasets/<名字>）。"""
    m = _cli()
    args = m.parse_args(["--subject", "crh_1", "--work-name", "run",
                         "--dataset", "crh_2", "--frames", "20"])
    assert args.subject == "crh_1"
    assert args.work_name == "run"
    assert args.dataset == "crh_2"
    assert args.frames == 20


def test_default_frame_mode_is_stratified_with_budget() -> None:
    """默认按角度分层抽样，且预算有上限（`all` 量太大，不是默认）。

    历史坑：默认曾是 `head`（时间轴前 20 帧），正好是训练帧，却写进 report
    当评测结果。现在默认 `stratified`，预算取 `render.stratified_frames`。
    """
    m = _cli()
    cfg = {"render.frames": 20, "render.stratified_frames": 200}
    args = m.parse_args(["--subject", "crh_1", "--work-name", "run"])
    assert args.frame_mode == "stratified"
    assert args.frames is None          # 帧数由 _finalize 按模式决定

    assert m.default_frames("stratified", cfg) == 200
    assert m.default_frames("all", cfg) == -1        # 显式要全量才评全量
    assert m.default_frames("head", cfg) == 20
    assert m.default_frames("random", cfg) == 20

    impl = _impl()
    assert impl.select_indices(100, -1, "all") == list(range(100))
    # 全量 + 限帧：沿时间轴等距，覆盖整段而不是只取开头
    even = impl.select_indices(100, 5, "all")
    assert even[0] == 0 and even[-1] == 99 and len(even) == 5
    # 旧口径仍可显式复现
    assert impl.select_indices(100, -1, "heldout", test_ratio=0.3) == list(range(70, 100))


def test_stratified_covers_every_yaw_bin_and_both_sides() -> None:
    """分层取帧：预算足够时每个 (|yaw| 桶, 正/负) 格都有，且单调可复现。"""
    import numpy as np

    impl = _impl()
    yaws = np.array([0, 5, 10, 20, 25, 35, 40, 50, 70, 80], float)
    yaws = np.concatenate([yaws, -yaws])          # 正负各 10 帧

    got = impl.select_indices(20, -1, "stratified", yaws=yaws)
    assert got == list(range(20))                 # 预算 >= 总帧数 = 全量

    got = impl.select_indices(20, 10, "stratified", yaws=yaws)
    assert len(got) == 10
    assert got == impl.select_indices(20, 10, "stratified", yaws=yaws)  # 可复现
    signs = {bool(yaws[i] >= 0) for i in got}
    assert signs == {True, False}, "两侧都要有，避免只评一侧"
    mags = {abs(float(yaws[i])) for i in got}
    assert max(mags) >= 50, "大角度必须进抽样，否则修好的大角度永远看不到"


def test_stratified_degrades_to_even_spacing_without_yaws() -> None:
    """拿不到头姿时退回等距抽样 —— 既不是"全部帧"（`--frames` 失效），
    也不是"开头一段"（只评个开头就下结论）。"""
    impl = _impl()
    assert impl.select_indices(30, -1, "stratified", yaws=None) == list(range(30))
    few = impl.select_indices(30, 3, "stratified", yaws=None)
    assert few == [0, 14, 29], few        # np.linspace(0,29,3).round()


def test_no_arbitrary_directory_option() -> None:
    """不再接受任意目录：数据集必须先由 scripts/build_dataset.py 建好。

    这条约束保证"渲染的输入都是标准数据集"，避免两条并行的数据通道。
    """
    for path in (SCRIPT, COMMAND, IMPL):
        src = path.read_text(encoding="utf-8")
        assert "--frames-dir" not in src
        assert 'add_argument("--data"' not in src


def test_output_dir_has_dataset_axis() -> None:
    """产物目录按对象/版本分层；不同数据集追加一层。"""
    command = COMMAND.read_text(encoding="utf-8")
    impl = IMPL.read_text(encoding="utf-8")
    assert 'output_dir_for(cfg, "render_test"' in command
    assert 'out_root / "report.json"' in impl
    assert 'out_root / "compare"' in impl, "对比视频写在产物根目录"
    assert 'out_root / "images"' in impl, "可选：--save-images 时才落图"


def test_scene_is_loaded_from_selected_dataset() -> None:
    """`--dataset` 选的数据集与模型 subject 可以不同名，场景必须按它加载。

    真实故障：日志显示的数据集是 A（212 帧），
    却渲染了 2863 帧 —— `load_scene(cfg)` 只按 cfg 的 subject 找数据集，
    于是读成了 crh_1。
    """
    src = IMPL.read_text(encoding="utf-8")
    assert "data_dir=args.data" in src, "load_scene 必须显式传 --dataset 的目录"


def test_two_datasets_load_independently() -> None:
    """同一份 cfg，换 `data_dir` 就换帧数（功能层面锁住上面的契约）。"""
    from live3dgsavatar.config import load_config
    from live3dgsavatar.data.scene import load_scene

    root = REPO_ROOT / "datasets"
    # `crh_2` 已随数据集整理移除；用现存的两个不同帧数的对象。
    a, b = root / "crh", root / "bala"
    if not (a.is_dir() and b.is_dir()):
        pytest.skip("缺少仓库内数据集（crh / bala）")

    cfg = load_config()
    cfg.set("subject", "crh")          # 故意固定 subject
    cfg.set("runtime.device", "cpu")
    scene_a = load_scene(cfg, frames=4, data_dir=a)
    scene_b = load_scene(cfg, frames=4, data_dir=b)
    assert scene_a.num_frames == scene_b.num_frames == 4
    assert scene_a.total_frames != scene_b.total_frames, "两个数据集帧数应当不同"


def test_clean_previous_outputs_removes_stale_images(tmp_path) -> None:
    """换帧数/换数据集重跑时，旧的渲染图与对比图必须清掉。

    实测踩过：先跑 2863 帧中断，再跑 212 帧，images/ 里留了 1025 张混杂图。
    """
    m = _impl()
    out = tmp_path / "exp"
    images = out / "images"
    images.mkdir(parents=True)
    for i in range(3):
        (images / f"{i:05d}.png").write_bytes(b"x")
    (out / "compare.webp").write_bytes(b"old")
    (out / "showcase.webp").write_bytes(b"old")
    (out / "report.json").write_text("{}", encoding="utf-8")

    removed = m.clean_previous_outputs(out, images)

    assert removed == 6, "3 张图 + 对比/展示视频 + 旧报告"
    assert list(images.glob("*.png")) == []
    assert not (out / "compare.webp").exists()
    assert not (out / "showcase.webp").exists()
    assert not (out / "report.json").exists(), "旧报告必须清掉，避免失败时被当成新结果"


# ------------------------------------------------------------- 对比视频 --


def test_compose_panels_supports_five_panels() -> None:
    m = _impl()
    panel = np.zeros((8, 8, 3), np.uint8)
    frame = m.compose_panels([(f"model{i}", panel) for i in range(5)])
    assert frame.shape == (8 + 34, 8 * 5 + 4 * 4, 3)


def test_compose_pair_is_two_panels_with_label_strip() -> None:
    m = _impl()
    left = np.zeros((16, 16, 3), np.uint8)
    right = np.full((16, 16, 3), 200, np.uint8)
    frame = m.compose_pair(left, right, "target 00001",
                           "render 00001 | PSNR 27.1 | SSIM 0.91 | LPIPS 0.08")
    assert frame.shape == (16 + 34, 16 * 2 + 4, 3), "两格横排 + 标签条"


def test_write_video_produces_a_file(tmp_path) -> None:
    """没有 imageio 时退化为动图 WebP，仍然要产出一个文件。"""
    m = _impl()
    frames = [np.zeros((8, 8, 3), np.uint8),
              np.full((8, 8, 3), 255, np.uint8)]
    out = m.write_video(tmp_path / "compare", frames, 12.0)
    assert out.is_file() and out.stat().st_size > 0
    assert out.suffix in (".mp4", ".webp")


def test_write_video_streams_from_a_source(tmp_path) -> None:
    """`frames` 可以传"每次调用返回新迭代器"的函数：视频逐帧消费不进内存。"""
    m = _impl()
    frames = [np.zeros((8, 8, 3), np.uint8),
              np.full((8, 8, 3), 255, np.uint8)]
    out = m.write_video(tmp_path / "compare", lambda: iter(frames), 12.0)
    assert out.is_file() and out.stat().st_size > 0


def test_write_video_empty_source_writes_nothing(tmp_path) -> None:
    m = _impl()
    out = m.write_video(tmp_path / "empty", lambda: iter(()), 12.0)
    assert not out.exists()


def test_video_sink_streams_frames_without_buffering(tmp_path) -> None:
    """流式 eval 逐批 `append`，最后 `close` 出文件并计数。"""
    m = _impl()
    sink = m._VideoSink(tmp_path / "compare", 12.0)
    for fill in (0, 255):
        sink.append(np.full((8, 8, 3), fill, np.uint8))
    out = sink.close()
    assert sink.count == 2
    assert out is not None and out.is_file()


def test_video_sink_empty_produces_nothing(tmp_path) -> None:
    m = _impl()
    sink = m._VideoSink(tmp_path / "empty", 12.0)
    assert sink.close() is None


def test_image_saver_writes_lossless_pngs(tmp_path) -> None:
    """`--save-images` 后台写 PNG 仍逐像素无损。"""
    from PIL import Image

    m = _impl()
    frames = [np.full((8, 8, 3), value, np.uint8) for value in (0, 128, 255)]
    saver = m._ImageSaver(tmp_path)
    for index, frame in enumerate(frames):
        saver.submit(index, frame)
    saver.close()
    for index, frame in enumerate(frames):
        path = tmp_path / f"{index:05d}.png"
        assert path.is_file()
        assert np.array_equal(np.array(Image.open(path)), frame)


# ------------------------------------------------------------- 取帧方式 --


def test_select_indices_head_tail_random() -> None:
    m = _impl()
    assert m.select_indices(100, 5, "head") == [0, 1, 2, 3, 4]
    assert m.select_indices(100, 5, "head", offset=90) == [90, 91, 92, 93, 94]
    assert m.select_indices(100, 5, "tail") == [95, 96, 97, 98, 99]
    got = m.select_indices(100, 5, "random", seed=7)
    assert len(got) == 5 and got == sorted(got)
    assert got == m.select_indices(100, 5, "random", seed=7), "同种子可复现"
    assert len(m.select_indices(100, -1, "head")) == 100


def test_select_indices_heldout_matches_training_split() -> None:
    """eval 的 heldout 与 ManifestSource 的 test 切分必须用同一个比例。"""
    m = _impl()
    # 100 帧、0.3 → 训练 70 / 留出 30
    assert m.select_indices(100, -1, "heldout", test_ratio=0.3) == list(range(70, 100))
    assert m.select_indices(100, 5, "heldout", test_ratio=0.3) == [70, 71, 72, 73, 74]
    # 小数据集至少留 1 帧
    assert m.select_indices(3, -1, "heldout", test_ratio=0.3) == [2]
    assert m.select_indices(1, -1, "heldout", test_ratio=0.3) == []


def test_select_indices_handles_more_frames_than_available() -> None:
    m = _impl()
    assert m.select_indices(10, 99, "tail") == list(range(10))
    assert len(m.select_indices(10, 99, "random", seed=3)) == 10


def test_showcase_poses_turns_yaw_then_pitch() -> None:
    m = _impl()
    poses = m.showcase_poses(30)
    assert len(poses) == 30
    assert poses[0] == (0.0, 0.0)
    assert max(y for y, _ in poses) == 40.0
    assert min(y for y, _ in poses) == -40.0
    assert poses[-1][0] == 0.0 and poses[-1][1] == 0.0
    # smoothstep：第一段起步比线性慢（线性第 1 帧应为 40/6）
    assert poses[1][0] < 40.0 / 6.0


def test_showcase_base_prefers_frontal_frame() -> None:
    """showcase 默认基帧应选头姿最接近正脸的一帧，而不是盲取第一帧。"""
    import math

    import torch

    m = _impl()

    def yaw_rot6d(deg: float) -> list[float]:
        a = math.radians(deg)
        return [math.cos(a), 0.0, math.sin(a), 0.0, 1.0, 0.0]

    weights = torch.zeros(3, 129)
    weights[0, 100:106] = torch.tensor(yaw_rot6d(30.0))
    weights[1, 100:106] = torch.tensor(yaw_rot6d(0.0))
    weights[2, 100:106] = torch.tensor(yaw_rot6d(-10.0))

    class _Scene:
        def weights_tensor(self, idx, device=None):
            return weights[idx]

    assert m._frontal_frame(_Scene(), [0, 1, 2]) == 1


def test_showcase_base_uses_pitch_too() -> None:
    """showcase 基帧必须同时看 pitch，不能选 yaw=0 的仰头帧。"""
    import math

    import torch

    m = _impl()

    def pitch_rot6d(deg: float) -> list[float]:
        p = math.radians(deg)
        return [1.0, 0.0, 0.0, 0.0, math.cos(p), -math.sin(p)]

    def yaw_rot6d(deg: float) -> list[float]:
        a = math.radians(deg)
        return [math.cos(a), 0.0, math.sin(a), 0.0, 1.0, 0.0]

    weights = torch.zeros(2, 129)
    weights[0, 100:106] = torch.tensor(pitch_rot6d(20.0))
    weights[1, 100:106] = torch.tensor(yaw_rot6d(5.0))

    class _Scene:
        num_frames = 2

        def weights_tensor(self, idx, device=None):
            return weights[idx]

    assert m._frontal_frame(_Scene(), [0, 1]) == 1

# ------------------------------------------------------------ 入口薄层 --


def test_script_is_thin_wrapper() -> None:
    """`scripts/render_test.py` 只转发；实现与 CLI 都在 src/。"""
    src = SCRIPT.read_text(encoding="utf-8")
    assert "commands.render_test import main" in src
    assert len(src.splitlines()) <= 40
    for token in ("def render_core", "def parse_args", "def main("):
        assert token not in src


def test_argv_normalisation_keeps_values_intact() -> None:
    """只把**选项名**里的下划线换成连字符，`--opt=value` 的值不能动。"""
    m = _cli()
    got = m._normalize_argv(["--ply=models/my_model/model.ply",
                             "--work_name", "a_b",
                             "--output_dir=/tmp/x_y"])
    assert got == ["--ply=models/my_model/model.ply", "--work-name", "a_b",
                   "--output-dir=/tmp/x_y"]


# --------------------------------------------------------- 多相机测试集 --

def test_multicam_test_discovery(tmp_path) -> None:
    m = _impl()
    d = tmp_path / "074"
    assert m._multicam_cameras(d) is None
    test = d / "test"
    (test / "cam_00").mkdir(parents=True)
    (test / "cam_01").mkdir()
    (test / "cam_00" / "render_inputs.npz").write_bytes(b"x")
    (test / "cam_01" / "render_inputs.npz").write_bytes(b"x")
    (test / "manifest.json").write_text("{}")
    found = m._multicam_cameras(d)
    assert found is not None
    root, dirs = found
    assert root == test
    assert [p.name for p in dirs] == ["cam_00", "cam_01"]


def test_multicam_aggregate_uses_per_frame_metrics() -> None:
    m = _impl()
    reports = [
        {"models": [{"work_name": "fit", "quality": {"per_frame": [
            {"psnr": 10.0, "ssim": 0.5, "lpips": 0.2},
            {"psnr": 20.0, "ssim": 0.7, "lpips": None},
        ]}}]},
        {"models": [{"work_name": "fit", "quality": {"per_frame": [
            {"psnr": 30.0, "ssim": 0.9, "lpips": 0.1},
        ]}}]},
    ]
    got = m._multicam_aggregate(reports)
    assert got["fit"]["psnr"]["median"] == pytest.approx(20.0)
    assert got["fit"]["psnr"]["mean"] == pytest.approx(20.0)
    assert got["fit"]["psnr"]["n"] == 3
    assert got["fit"]["lpips"]["n"] == 2


def test_render_cli_has_multicam_switch() -> None:
    cli = _cli()
    assert cli.parse_args(["--subject", "074", "--work-name", "fit"]).no_multicam is False
    assert cli.parse_args(["--subject", "074", "--work-name", "fit",
                           "--no-multicam"]).no_multicam is True


def test_run_multicam_loops_each_camera(tmp_path) -> None:
    m = _impl()
    root = tmp_path / "074"
    test = root / "test"
    for name in ("cam_00", "cam_01"):
        (test / name).mkdir(parents=True)
        (test / name / "render_inputs.npz").write_bytes(b"x")
    out = tmp_path / "out"
    calls = []

    def fake_run(sub, cfg):
        calls.append((sub.data.name, sub.dataset, sub.frames, sub.frame_mode,
                      sub.large_angle, sub.camera_orbit, sub.showcase,
                      sub.multicam, sub._skip_multicam))
        sub.output_dir.mkdir(parents=True, exist_ok=True)
        (sub.output_dir / "report.json").write_text(json.dumps({
            "num_frames": 105,
            "models": [{"work_name": "fit", "quality": {
                "psnr_masked": {"median": 20.0},
                "per_frame": [{"psnr": 20.0, "ssim": 0.8, "lpips": 0.1}],
            }}],
        }), encoding="utf-8")
        return 0

    with patch.object(m, "run", fake_run):
        from types import SimpleNamespace

        args = SimpleNamespace(
            data=root, dataset="074", multicam=True, _skip_multicam=False,
            output_dir=out, frames=200, frame_mode="stratified",
            frame_offset=0, test_ratio=0.3, seed=0)
        cfg = {"paths.image_subdir": "images"}
        summary = m._run_multicam(args, cfg, out)
    assert summary is not None
    assert summary["num_cameras"] == 2
    assert len(calls) == 2
    for call in calls:
        assert call[0] in ("cam_00", "cam_01")
        assert call[1].startswith("074/test/cam_")
        # 测试相机继承 root 的取帧规则，而不是强制全量。
        assert call[2:] == (200, "stratified", False, False, False, False, True)
    assert summary["aggregate"]["fit"]["psnr"]["n"] == 2


def test_multicam_table_is_printed() -> None:
    m = _impl()
    cameras = [
        {"name": "cam_00", "frames": 200, "metrics": {"fit": {
            "psnr_masked": {"median": 20.0}, "ssim": {"median": 0.8},
            "lpips": {"median": 0.1}}}},
        {"name": "cam_01", "frames": 200, "metrics": {"fit": {
            "psnr_masked": {"median": 22.0}, "ssim": {"median": 0.9},
            "lpips": {"median": 0.2}}}},
    ]
    agg = {"fit": {
        "psnr": {"median": 21.0, "mean": 21.0},
        "ssim": {"median": 0.85, "mean": 0.85},
        "lpips": {"median": 0.15, "mean": 0.15},
    }}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        m._print_multicam_table(cameras, agg)
    out = buf.getvalue()
    assert "cam_00" in out and "20.00" in out and "0.8000" in out
    assert "cam_01" in out and "22.00" in out and "0.9000" in out
    assert "均值" in out and "21.00" in out
