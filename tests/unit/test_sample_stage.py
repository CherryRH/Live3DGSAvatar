"""`avatar.sample` 的纯计算层：颜色模式、UV 先验、按类别采样。"""

from __future__ import annotations

import numpy as np
import pytest

from live3dgsavatar.avatar.sample import (SampleSettings, fit_color_modes,
                                          sample_base_fields, uv_class_prior,
                                          uv_class_prior_by_group)


def _colors() -> np.ndarray:
    return np.array(
        [[0.05, 0.05, 0.05]] * 8
        + [[0.30, 0.22, 0.20]] * 8
        + [[0.65, 0.45, 0.40]] * 8,
        dtype=np.float32,
    )


def test_fit_color_modes_puts_dark_cluster_in_hair() -> None:
    rgb = _colors()
    labels, centers = fit_color_modes(rgb, 3, 0)
    assert set(labels.tolist()) == {0, 1}
    assert labels[:8].tolist() == [0] * 8
    assert labels[8:].tolist() == [1] * 16
    assert labels.dtype == np.int8
    # 按亮度升序输出中心
    assert float(centers[0].mean()) < float(centers[1].mean())


def test_uv_class_prior_is_local() -> None:
    obs_uv = np.array([[0.0, 0.0], [0.05, 0.0], [1.0, 0.0], [1.05, 0.0]])
    obs_class = np.array([0, 0, 1, 1], dtype=np.int8)
    query = np.array([[0.02, 0.0], [1.02, 0.0], [2.0, 0.0]])
    cls, conf = uv_class_prior(obs_uv, obs_class, query, 2)
    assert cls.tolist() == [0, 1, 1]
    assert np.all(conf >= 0.5)
    assert conf[0] > 0.5 and conf[1] > 0.5


def test_uv_class_prior_by_group_prevents_cross_group_and_reports_fallback() -> None:
    obs_uv = np.array([[0.0, 0.0], [0.01, 0.0], [1.0, 0.0], [1.1, 0.0]])
    obs_class = np.array([0, 1, 1, 1], dtype=np.int8)
    obs_group = np.array([0, 1, 1, 1])
    query = np.array([[0.02, 0.0], [1.02, 0.0], [0.5, 0.0]])
    query_group = np.array([0, 1, 2])
    cls, conf, fallback = uv_class_prior_by_group(
        obs_uv, obs_class, obs_group, query, query_group, 1)
    # 全局最近邻是组 1 的 skin，但组 0 只能看组 0 的 hair。
    assert cls.tolist() == [0, 1, 1]
    assert fallback.tolist() == [False, False, True]
    assert np.all(conf > 0.5)


def test_group_prior_beats_edge_skin_neighbor() -> None:
    # 组内 4 个 hair、1 个 skin；查询点最近的组内邻居恰好是那 1 个 skin。
    # 只看 UV 会把边界的皮肤色扩散到未观测区；组先验必须把它拉回来。
    obs_uv = np.array([[0.0, 0.0], [0.0, 0.01], [0.0, 0.02], [0.0, 0.03],
                       [0.01, 0.0]])
    obs_class = np.array([0, 0, 0, 0, 1], dtype=np.int8)
    obs_group = np.zeros(5, dtype=np.int16)
    query = np.array([[0.02, 0.0]])
    cls, conf, fallback = uv_class_prior_by_group(
        obs_uv, obs_class, obs_group, query, np.zeros(1, dtype=np.int16), 1)
    assert cls.tolist() == [0]
    assert fallback.tolist() == [False]
    assert 0.5 < float(conf[0]) < 1.0


def test_sample_base_fields_uses_class_sources_and_is_reproducible() -> None:
    n = 8
    observed = np.array([True, True, True, True, False, False, False, False])
    labels = np.array([0, 0, 1, 1, 0, 1, 0, 1], dtype=np.int8)
    color = np.arange(n * 3, dtype=np.float32).reshape(n, 3)
    opacity = np.linspace(0.6, 0.9, n).astype(np.float32)
    scaling = np.arange(n * 3, dtype=np.float32).reshape(n, 3)
    rotation = np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (n, 1))
    xyz = np.arange(n * 3, dtype=np.float32).reshape(n, 3)
    kwargs = dict(
        observed=observed, labels=labels, query_class=np.array([0, 1, 0, 1]),
        color=color, opacity=opacity, scaling=scaling, rotation=rotation,
        xyz=xyz,
    )
    a = sample_base_fields(**kwargs, seed=3)
    b = sample_base_fields(**kwargs, seed=3)
    for key in ("color", "opacity", "scaling", "rotation", "xyz"):
        assert a[key].shape == ((4,) + a[key].shape[1:])
        assert np.allclose(a[key], b[key])
    # 采样值必须来自对应类别的已观测行。
    assert set(a["color"][0::2, 0].tolist()) <= {color[0, 0], color[1, 0]}
    assert set(a["color"][1::2, 0].tolist()) <= {color[2, 0], color[3, 0]}
    assert np.allclose(np.linalg.norm(a["rotation"], axis=1), 1.0)


def test_repair_starts_from_sample_when_present() -> None:
    from types import SimpleNamespace

    from live3dgsavatar.avatar.train import repair_base_stage

    assert repair_base_stage(SimpleNamespace(
        has_model=lambda stage: stage == "sample")) == "sample"
    assert repair_base_stage(SimpleNamespace(
        has_model=lambda stage: stage == "fit")) == "fit"


def test_settings_from_cfg_reads_stage_template() -> None:
    from live3dgsavatar.config import load_config
    from live3dgsavatar.pipeline.stages import apply_stage

    cfg = load_config()
    apply_stage(cfg, "sample")
    settings = SampleSettings.from_cfg(cfg)
    assert settings.color_modes == 3
    assert settings.min_opacity == pytest.approx(0.5)
    assert settings.seed == 0
