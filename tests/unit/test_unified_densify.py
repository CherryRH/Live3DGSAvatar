"""区域配额加密的离线测试（不需要 GPU）。

覆盖三件事：配额怎么定（显式 / 自动）、一轮里怎么剪与分、以及"总量不变"
这条硬约束（UV 图已满，加密只能腾挪）。
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from live3dgsavatar.core.avatar import AvatarConfig, GaussianAvatar
from live3dgsavatar.core.deform.bind import Binding
from live3dgsavatar.unified.densify import QuotaDensify
from live3dgsavatar.unified.policy import FaceSplit


def _avatar(n_head: int = 4, n_torso: int = 4) -> GaussianAvatar:
    """前 `n_head` 行绑 FLAME 面 0，其余绑静态面 1。"""
    n = n_head + n_torso
    face_ids = [0] * n_head + [1] * n_torso
    binding = Binding(
        face_id=torch.tensor(face_ids, dtype=torch.long),
        face_bary=torch.tensor([[1.0, 0.0, 0.0]] * n),
        valid_mask=torch.ones(n, dtype=torch.bool))
    # tex_size=8 → 容量 64，够 8 行分裂
    return GaussianAvatar(
        AvatarConfig(tex_size=8, num_basis_in=8, num_basis_blend=2,
                     mlp_hidden=()), binding)


class _Trainer:
    """最小 trainer 替身：只提供加密要读的东西。"""

    def __init__(self, avatar, parts=None):
        self.avatar = avatar
        self.last_batch = SimpleNamespace(
            mesh=torch.zeros(1, 2, 3), image=torch.zeros(1, 3, 8, 8),
            mask=torch.ones(1, 1, 8, 8), K=None, w2c=None)
        self.last_out = SimpleNamespace(
            color=torch.zeros(1, 3, 8, 8),
            est_weight=torch.linspace(1.0, 2.0, avatar.num_gaussians)
            .unsqueeze(0))
        self.report = SimpleNamespace(last_parts=parts or {"l1_head": 1.0,
                                                           "l1_torso": 3.0})
        self.rebuilt = 0

    def rebuild_optimizer(self) -> None:
        self.rebuilt += 1


def _recorder(lines: list[str]):
    """收集打印（`QuotaDensify` 会带 `flush=`，`list.append` 不吃）。"""
    return lambda msg, **_: lines.append(msg)


def _densify(avatar, **kw):
    kw.setdefault("shares", (0.75, 0.25))
    kw.setdefault("every", 1)
    kw.setdefault("budget", 10)
    return QuotaDensify(avatar, FaceSplit(flame=1, static=1),
                        scene=None, camera=None, glctx=None,
                        print_fn=lambda *a, **k: None, **kw)


def test_target_shares_explicit_and_auto() -> None:
    d = _densify(_avatar(), shares=(0.3, 0.7))
    assert d.target_shares({}) == pytest.approx((0.3, 0.7))
    auto = _densify(_avatar(), shares=None)
    head, torso = auto.target_shares({"l1_head": 1.0, "l1_torso": 3.0})
    assert (head, torso) == pytest.approx((0.25, 0.75))
    # 没有测量值时退化成五五开
    assert auto.target_shares({}) == pytest.approx((0.5, 0.5))


def test_round_prunes_over_quota_and_grows_under_quota() -> None:
    avatar = _avatar(4, 4)
    d = _densify(avatar, shares=(0.75, 0.25))
    # 逐面得分：静态面（躯干）误差更大，分裂应该落在头上
    d._face_score = lambda batch, out: torch.tensor([0.2, 1.0])
    trainer = _Trainer(avatar)
    d.observe(trainer.last_out)          # 攒一个窗口的贡献
    d(trainer)
    assert len(d.rounds) == 1
    r = d.rounds[0]
    # 头 4/8 → 目标 6/8，所以要 +2；躯干 4/8 → 目标 2/8，要 -2
    assert r["pruned"] == [0, 2]
    assert r["grown"][0] > 0
    # 总量不膨胀（容量已满，只能腾挪）
    assert r["n"] <= 8
    assert r["n"] == 8 - r["pruned"][1] + sum(r["grown"])
    assert trainer.rebuilt == 1


def test_round_does_nothing_without_reallocation() -> None:
    """两块都在配额内（或都不动）时不该瞎剪。"""
    avatar = _avatar(4, 4)
    d = _densify(avatar, shares=(0.5, 0.5))
    d._face_score = lambda batch, out: torch.tensor([1.0, 1.0])
    trainer = _Trainer(avatar)
    lines: list[str] = []
    d._print = _recorder(lines)
    d.observe(trainer.last_out)
    d(trainer)
    assert d.rounds == [] and trainer.rebuilt == 0
    assert any("配额已达标" in line for line in lines)


def test_deadband_stops_churn_near_target() -> None:
    """配额已经近似达标时不再每轮来回腾挪。"""
    avatar = _avatar(6, 6)
    d = _densify(avatar, shares=(0.5, 0.5), deadband=0.1)
    d._face_score = lambda batch, out: torch.tensor([1.0, 1.0])
    trainer = _Trainer(avatar)
    d.observe(trainer.last_out)
    d(trainer)
    assert d.rounds == [] and trainer.rebuilt == 0


def test_prune_candidates_prefer_low_usage() -> None:
    avatar = _avatar(2, 6)
    d = _densify(avatar, min_usage_keep=0.2)
    # 躯干行（2..7）：前两个贡献高、后四个几乎为零
    d._usage = torch.tensor([1.0, 1.0, 5.0, 5.0, 0.01, 0.01, 0.01, 0.01])
    rows = torch.tensor([False, False, True, True, True, True, True, True])
    picked = d._prune_candidates(rows, k=4)
    assert set(picked.tolist()) <= {4, 5, 6, 7}
    assert int(picked.numel()) == 4


def test_prune_keeps_most_of_the_region() -> None:
    """候选池不够就少剪 —— 不能把整个区域剪没。"""
    avatar = _avatar(2, 2)
    d = _densify(avatar, min_usage_keep=0.5)
    d._usage = torch.ones(4)
    rows = torch.tensor([False, False, True, True])
    picked = d._prune_candidates(rows, k=2)
    assert int(picked.numel()) <= 1


def test_usage_resets_after_a_round() -> None:
    avatar = _avatar(4, 4)
    d = _densify(avatar)
    d._face_score = lambda batch, out: torch.tensor([1.0, 1.0])
    trainer = _Trainer(avatar)
    d.observe(trainer.last_out)
    assert d._usage is not None and float(d._usage.sum()) > 0
    d(trainer)
    assert d._usage is None


def test_observe_ignores_mismatched_or_missing_weights() -> None:
    avatar = _avatar(2, 2)
    d = _densify(avatar)
    d.observe(SimpleNamespace(est_weight=None))
    assert d._usage is None
    d.observe(SimpleNamespace(est_weight=torch.ones(1, 99)))
    assert d._usage is None
