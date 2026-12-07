"""区域配额的加密：把名额从"没在画东西"的地方挪到"画错了"的地方。

合并模型的 UV 图已经满了（207809 / 456² = 207936），所以**加密不是加量，是
重配**：先剪掉在窗口期内几乎没贡献的高斯，再把腾出来的名额按区域配额分给
残差大的区域。

三条输入都是现成的，不需要额外监督：

- **谁在画**：`est_weight[B,N]`（光栅化时就有），窗口内累加成 `usage`
- **哪里画错了**：本批次的像素残差 → 逐面误差（`face_id_map`）
- **区域**：静态附着（`face_id ≥ FLAME 面数`），与归属同源

配额 `shares` 可以显式给（头/躯干），也可以按两块归一化损失自动定（`alpha`
压一下，避免被面积主导）。
"""

from __future__ import annotations

import torch

from live3dgsavatar.core.render.faceid import face_id_map
from live3dgsavatar.core.types import Camera
from live3dgsavatar.training.param_mask import static_rows


class QuotaDensify:
    """按区域配额做 prune + split（总量不变）。

    Args:
        avatar: 高斯模型
        split: 复合拓扑的面表切分（`FaceSplit`）
        every: 每多少步做一轮
        budget: 每轮最多挪动多少个名额（默认 3000）
        shares: `(头, 躯干)` 的目标容量占比；`None` 表示按区域损失自动定
        alpha: 自动配额时的指数（`share ∝ loss**alpha`，<1 更保守）
        prune_opacity: 不透明度低于它的直接进剪枝候选
        prune_usage_frac: 窗口内贡献低于区域内中位数该比例的，也进候选
        min_usage_keep: 每轮至少保留该比例的"在用"高斯（防剪空）
        max_offset: 只允许偏移不超过它（米）的高斯当分裂候选 —— 别给已经
            漂到轮廓外的高斯再发副本
        deadband: 配额差距小于该比例（占总数）就不动 —— 否则会在目标附近
            来回腾挪（实测每轮 ±760 个名额的空转）
        scale / jitter / pattern / mode: 原样传给 `split_unified`
        capacity: 集合容量上限；缺省 `tex_size²`
        print_fn: 打印函数（测试可注入）
    """

    def __init__(self, avatar, split, *, scene, camera, glctx,
                 every: int = 500, budget: int = 3000,
                 shares: tuple[float, float] | None = None, alpha: float = 1.0,
                 prune_opacity: float = 0.01, prune_usage_frac: float = 0.05,
                 min_usage_keep: float = 0.5, deadband: float = 0.01,
                 max_offset: float = 0.008,
                 scale: float = 0.7,
                 jitter: float = 0.8, pattern: str = "random",
                 mode: str = "copy", capacity: int | None = None,
                 print_fn=print) -> None:
        self.avatar = avatar
        self.split = split
        self.scene = scene
        self.camera = camera
        self.glctx = glctx
        self.every = int(every)
        self.budget = int(budget)
        self.shares = shares
        self.alpha = float(alpha)
        self.prune_opacity = float(prune_opacity)
        self.prune_usage_frac = float(prune_usage_frac)
        self.min_usage_keep = float(min_usage_keep)
        self.deadband = float(deadband)
        self.max_offset = float(max_offset)
        self.scale = float(scale)
        self.jitter = float(jitter)
        self.pattern = pattern
        self.mode = mode
        self.capacity = (int(capacity) if capacity is not None
                         else int(avatar.config.tex_size) ** 2)
        self._print = print_fn
        self._step = 0
        self._usage: torch.Tensor | None = None
        self.rounds: list[dict] = []

    # ------------------------------------------------------------ 归属 --
    def _region_masks(self) -> tuple[torch.Tensor, torch.Tensor]:
        rows = static_rows(self.avatar.binding_face_id, self.split.flame)
        return ~rows, rows      # (head, torso)

    # ------------------------------------------------------------ 记账 --
    def observe(self, out) -> None:
        """把本步的屏幕贡献累加进窗口统计。"""
        weight = getattr(out, "est_weight", None)
        n = int(self.avatar.num_gaussians)
        if weight is None:
            return
        w = weight.detach().sum(dim=0).to(dtype=torch.float32)
        if w.numel() != n:
            return
        if self._usage is None or self._usage.numel() != n:
            self._usage = torch.zeros(n, device=w.device)
        self._usage += w

    # -------------------------------------------------------- 配额与目标 --
    def target_shares(self, parts: dict[str, float]) -> tuple[float, float]:
        if self.shares is not None:
            head, torso = float(self.shares[0]), float(self.shares[1])
        else:
            lh = float(parts.get("l1_head", 0.0)) ** self.alpha
            lt = float(parts.get("l1_torso", 0.0)) ** self.alpha
            if lh + lt <= 0:
                return 0.5, 0.5
            head, torso = lh / (lh + lt), lt / (lh + lt)
        total = head + torso
        return head / total, torso / total

    # ------------------------------------------------------------ 主入口 --
    def __call__(self, trainer) -> None:
        self._step += 1
        self.observe(getattr(trainer, "last_out", None))
        if self.every <= 0 or self._step % self.every != 0:
            return
        try:
            self._round(trainer)
        except Exception as exc:          # 加密失败不该毁掉整次训练
            self._print(f"  [densify] 本轮跳过：{exc}", flush=True)

    def _round(self, trainer) -> None:
        avatar = self.avatar
        batch = getattr(trainer, "last_batch", None)
        out = getattr(trainer, "last_out", None)
        if batch is None or out is None or self._usage is None:
            return
        head_rows, torso_rows = self._region_masks()
        n = int(avatar.num_gaussians)
        if self._usage.numel() != n:
            self._usage = None
            return

        shares = self.target_shares(getattr(trainer.report, "last_parts", {}) or {})
        current = (int(head_rows.sum()), int(torso_rows.sum()))
        wanted = (shares[0] * n, shares[1] * n)
        delta = [int(round(wanted[i] - current[i])) for i in (0, 1)]
        if max(abs(d) for d in delta) <= max(1, int(self.deadband * n)):
            self._print(f"  [densify] 配额已达标（头{current[0]}/躯{current[1]}，"
                        f"目标 {shares[0]:.0%}/{shares[1]:.0%}），跳过", flush=True)
            self._usage = None
            return
        move = min(sum(abs(d) for d in delta), self.budget)
        if move <= 0:
            self._print(f"  [densify] 配额已达标（头{current[0]}/躯{current[1]}，"
                        f"目标 {shares[0]:.0%}/{shares[1]:.0%}），跳过", flush=True)
            self._usage = None
            return
        # 让"要多"的区域拿到名额，同时把"要少"的区域腾出来
        grow = [max(0, d) for d in delta]
        shrink = [max(0, -d) for d in delta]
        g_total, s_total = sum(grow), sum(shrink)
        if g_total == 0 or s_total == 0:
            # 只增不减会让总量膨胀（UV 已满），所以这一轮不动
            self._print(f"  [densify] 配额未形成腾挪（{delta}），跳过", flush=True)
            self._usage = None
            return

        keep = torch.ones(n, dtype=torch.bool, device=avatar.opacity.device)
        pruned = [0, 0]
        for i, rows in enumerate((head_rows, torso_rows)):
            k = min(int(round(shrink[i] * move / s_total)), int(rows.sum()))
            if k <= 0:
                continue
            idx = self._prune_candidates(rows, k)
            keep[idx] = False
            pruned[i] = int(idx.numel())
        if int((~keep).sum()) == 0:
            self._usage = None
            return
        self._usage = self._usage[keep]
        avatar.prune_unified(keep)

        # 剪完之后重新算区域行（行号已变），再分配分裂名额
        head_rows, torso_rows = self._region_masks()
        face_score = self._face_score(batch, out)
        split_budget = int((~keep).sum())
        grown = [0, 0]
        if face_score is not None:
            want = [grow[0] / g_total, grow[1] / g_total]
            for i, rows in enumerate((head_rows, torso_rows)):
                k = int(round(split_budget * want[i]))
                if k <= 0:
                    continue
                grown[i] = self._split(face_score, rows, k, is_head=(i == 0))
        self.rounds.append({"step": self._step, "shares": shares,
                            "pruned": pruned, "grown": grown,
                            "n": int(avatar.num_gaussians)})
        self._print(f"  [densify] 配额 {shares[0]:.0%}/{shares[1]:.0%}："
                    f"剪 头{pruned[0]}/躯{pruned[1]}，"
                    f"分 头{grown[0]}/躯{grown[1]} → "
                    f"{int(avatar.num_gaussians)} 个（容量 {self.capacity}）",
                    flush=True)
        self._usage = None
        if grown[0] or grown[1]:
            trainer.rebuild_optimizer()

    # ------------------------------------------------------------ 内部 --
    def _prune_candidates(self, rows: torch.Tensor, k: int) -> torch.Tensor:
        """区域内最该剪的 k 个：低贡献、低不透明；至少留 `min_usage_keep`。

        只从"候选池"里挑，池子不够就少剪 —— 宁可这一轮少腾名额，也不把
        正在画的地方剪掉。
        """
        idx = torch.nonzero(rows, as_tuple=False).squeeze(1)
        if k <= 0 or idx.numel() == 0:
            return torch.empty(0, dtype=torch.long,
                               device=self.avatar.opacity.device)
        usage = self._usage[idx]
        opacity = torch.sigmoid(self.avatar.opacity.detach()).squeeze(-1)[idx]
        # 排序键：几乎没画的、几乎透明的排前面
        rank = usage * opacity
        threshold = self.prune_usage_frac * float(torch.median(usage))
        is_junk = (opacity < self.prune_opacity) | (usage <= threshold)
        # 先剪"垃圾"，不够再按贡献从低到高补 —— 配额是策略，不是垃圾检测：
        # 要腾名额就一定能腾，但每轮至少保留 `min_usage_keep` 的在用高斯。
        order = torch.argsort(rank)
        pool = torch.cat([order[is_junk[order]], order[~is_junk[order]]])
        keep_at_least = int(self.min_usage_keep * idx.numel())
        k = min(int(k), max(0, int(idx.numel()) - keep_at_least))
        if k <= 0:
            return torch.empty(0, dtype=torch.long, device=idx.device)
        return idx[pool[:k]]

    def _split(self, face_score: torch.Tensor, rows: torch.Tensor, k: int,
               *, is_head: bool) -> int:
        """在区域内按逐面残差分裂 k 个（别的区域的面得分置 0）。"""
        avatar = self.avatar
        score = face_score.to(avatar.binding_face_id.device).clone()
        # 区域的面在 score 上是连续一段：头 = [0, flame)，躯干 = [flame, end)
        if is_head:
            score[self.split.flame:] = 0.0
        else:
            score[: self.split.flame] = 0.0
        idx = avatar.residual_indices(score, k, max_offset=self.max_offset)
        idx = idx[rows[idx]]
        if idx.numel() == 0:
            return 0
        added = avatar.split_unified(
            idx, scale_factor=(self.scale if self.mode == "subdivide" else 0.5),
            jitter=self.jitter, pattern=self.pattern, mode=self.mode)
        if not added:
            return 0
        # 新副本沿用父高斯的贡献统计，下一轮之前不会立刻被当"没在画"
        if self._usage is not None:
            self._usage = torch.cat([self._usage, self._usage[idx]])
        return int(added)

    def _face_score(self, batch, out) -> torch.Tensor | None:
        """本批次残差 → 逐面误差（归一化到 [0,1]）。"""
        scene, glctx = self.scene, self.glctx
        if scene is None or glctx is None:
            return None
        device = out.color.device
        n_faces = int(scene.faces.shape[0])
        face_err = torch.zeros(n_faces, device=device)
        face_cnt = torch.zeros(n_faces, device=device)
        for i in range(int(batch.mesh.shape[0])):
            if getattr(batch, "K", None) is not None:
                cam_i = Camera(K=batch.K[i:i+1].to(device),
                               w2c=batch.w2c[i:i+1].to(device),
                               width=scene.width, height=scene.height).to(device)
            else:
                cam_i = self.camera
            v = batch.mesh[i:i+1].to(device)
            ids = face_id_map(v, scene.faces.to(device), cam_i, glctx,
                              flip_y=False)
            ids = ids.reshape(-1)
            err = (out.color[i:i+1] - batch.image[i:i+1].to(device)).abs() \
                .mean(1).reshape(-1)
            m = batch.mask[i:i+1, 0].to(device).reshape(-1).bool()
            valid = (ids >= 0) & m
            if bool(valid.any()):
                f = ids[valid].long()
                face_err.index_add_(0, f, err[valid])
                face_cnt.index_add_(0, f, torch.ones_like(err[valid]))
        mean = face_err / face_cnt.clamp_min(1.0)
        peak = mean.max().clamp_min(1e-8)
        return mean / peak



class OutsideDensify:
    """E2：只增长 surface 外（O）的容量，H 不动。

    旧 `QuotaDensify` 会在 H/O 之间腾挪名额；E1 证明这会把已经收敛的头
    越剪越少。这里保留 H 的集合不变，只在 O 上按残差 split。
    """

    def __init__(self, avatar, split, *, scene, camera, glctx,
                 every: int = 500, budget: int = 2000,
                 capacity: int | None = None, max_offset: float = 0.008,
                 mode: str = "copy", jitter: float = 0.8,
                 print_fn=print) -> None:
        self.base = QuotaDensify(
            avatar, split, scene=scene, camera=camera, glctx=glctx,
            every=every, budget=budget, shares=(0.0, 1.0),
            prune_opacity=0.0, prune_usage_frac=0.0,
            max_offset=max_offset, mode=mode, jitter=jitter,
            capacity=capacity, print_fn=print_fn)
        self.every = int(every)
        self.budget = int(budget)
        self.capacity = int(capacity) if capacity is not None else int(
            avatar.config.tex_size) ** 2
        self.max_offset = float(max_offset)
        self._step = 0
        self.rounds: list[dict] = []
        self._print = print_fn

    def __call__(self, trainer) -> None:
        self._step += 1
        if self.every <= 0 or self._step % self.every != 0:
            return
        n = int(self.base.avatar.num_gaussians)
        if n >= self.capacity:
            return
        batch = getattr(trainer, "last_batch", None)
        out = getattr(trainer, "last_out", None)
        if batch is None or out is None:
            return
        score = self.base._face_score(batch, out)
        if score is None:
            return
        _, o_rows = self.base._region_masks()
        k = min(self.budget, self.capacity - n)
        grown = self.base._split(score, o_rows, k, is_head=False)
        self.rounds.append({"step": self._step, "grown": grown,
                            "n": int(self.base.avatar.num_gaussians)})
        if grown:
            self._print(f"  [densify] O-only +{grown} → "
                        f"{int(self.base.avatar.num_gaussians)} 个"
                        f"（容量 {self.capacity}）", flush=True)
            trainer.rebuild_optimizer()
