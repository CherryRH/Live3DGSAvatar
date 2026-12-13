"""训练数据源：把"数据集 / RDF 导出"统一成可以按 batch 取的样本流。

## 为什么单独一层

"数据长什么样"（网格 / 驱动参数 / 图像 / 掩码）与"训练怎么取"
（切分、shuffle、batch、验证遍历）是两件事。分开之后：


- `ManifestSource`：读 `render_inputs.npz` + `images/`，**末尾 N 帧作验证集**
- 图像按需读取（小 LRU），不必把几千帧全塞进内存

样本契约：

```
mesh          [V,3] float32   世界空间顶点（5083，带牙齿）
blend_weight  [D]   float32   驱动参数（129）
image         [3,H,W] float32 前景已叠到背景上的 RGB，值域 [0,1]
mask          [1,H,W] bool    前景
```

背景合成也在这里做：读取时就把掩码外填成背景色，
`Objective` 只处理像素，不必关心"这张图有没有透明通道"。
"""

from __future__ import annotations

import queue
import random
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .rgba import composite_rgba

#: 默认验证集比例（末尾 30%，仅 `split_mode=tail` 的旧口径使用）
DEFAULT_TEST_RATIO = 0.3


def supervised_end(total: int, *, split_mode: str = "all",
                   test_ratio: float = DEFAULT_TEST_RATIO) -> int:
    """参与训练的最后一帧（不含）。**唯一**的切分定义。

    `split_mode="all"`（默认）= 全量训练，返回 `total`；
    `"tail"` = 旧口径，末尾 `test_ratio` 不参与训练。

    `make_repairs` 的参考帧选择、`train_avatar.sh` 的基帧失效判定都用它，
    否则"哪几帧算训练段"会出现多份互相差一帧的实现。
    """
    total = int(total)
    if str(split_mode) == "all":
        return total
    ratio = float(test_ratio)
    if not 0.0 <= ratio < 1.0:
        raise ValueError(f"test_ratio 应在 [0,1)，实际 {ratio}")
    held = int(round(total * ratio))
    if ratio > 0 and held == 0 and total > 1:
        held = 1
    return max(1, total - min(held, total - 1))


@dataclass
class Sample:
    """一个训练样本。"""

    mesh: torch.Tensor
    blend_weight: torch.Tensor
    image: torch.Tensor
    mask: torch.Tensor
    name: str = ""


@dataclass
class Batch:
    """一批样本（已堆叠）。

    `weight` 是**逐样本**的损失权重（`[B]`，`None` 表示全 1）。
    真实数据与增强数据混训时，用它给增强样本打折 —— 打折比"直接丢弃"平滑，
    也不会让某个 batch 里全是合成图。
    """

    mesh: torch.Tensor
    blend_weight: torch.Tensor
    image: torch.Tensor
    mask: torch.Tensor
    #: 这批样本在数据集里的全局帧号（FLAME surface mask 缓存用）
    indices: torch.Tensor | None = None
    weight: torch.Tensor | None = None
    #: 逐像素监督权重 `[B,1,H,W]`（缺陷加权微调用）
    weight_map: torch.Tensor | None = None
    #: 逐样本相机（缺省表示用数据集相机广播）：内参与 world→camera
    K: torch.Tensor | None = None
    w2c: torch.Tensor | None = None
    #: 本批使用的背景色 `[B,3,1,1]`（随机背景时每批重采样；None = 黑底）
    bg: torch.Tensor | None = None
    #: 逐帧 FLAME surface mask（修复帧混合训练用）
    surface: torch.Tensor | None = None
    #: 逐帧 alpha 目标 `[B,1,H,W]`；None = 用 `loss_mask`（mask 内 1、外 0）。
    #: 修复帧的目标是它的光度 mask（`surface ∩ 修复图 alpha`：key matte
    #: 或几何有效区），不再用整张 surface（表面内没画到的地方没有颜色监督）。
    alpha_target: torch.Tensor | None = None
    #: 逐样本 alpha 监督权重 `[B]`；None = 全 1。修复帧默认也给 1：
    #: 目标是它的光度 mask（surface ∩ 修复图 alpha），不再是整张表面。
    alpha_weight: torch.Tensor | None = None
    #: 逐样本"这是修复帧吗" `[B]`。保留给诊断/后续策略用；
    #: 当前 alpha 目标已统一为各样本的 loss_mask。
    is_repair: torch.Tensor | None = None
    #: 逐帧区域权重（头/颈带/躯干），来自 `region_masks.npz`（区域损失/指标）
    regions: object | None = None
    #: alpha 目标专用的羽化权重（交界处淡出）；None = 与 `regions` 相同
    alpha_regions: object | None = None

    def __len__(self) -> int:
        return self.image.shape[0]

    @property
    def rgb(self) -> torch.Tensor:
        """前景已合成到背景上的 RGB（数据源已做，这里只是语义别名）。"""
        return self.image


class ManifestSource:
    """读 `<data_dir>/render_inputs.npz` 与 `<data_dir>/images/`。

    Args:
        data_dir: 数据集目录
        split: ``"train"`` / ``"test"`` / ``"monitor"`` / ``"all"``
        split_mode: ``all``（默认）= 全部帧训练，``test``/``monitor`` 退化为
            全量里的等间隔抽样；``tail`` = 旧口径（末尾 ``test_ratio`` 不作训练）
        test_ratio: ``tail`` 模式下末尾多少比例归验证集
        monitor_frames: ``all`` 模式下监控集的帧数（只用于选 checkpoint）
        device: 样本放到哪个设备
        image_cache: 图像缓存条数（0 = 不缓存）
        background: 背景色 `[3]`；掩码外填它
        seed: shuffle 的随机种子
    """

    #: 图像缓存的默认文件名（`build_dataset` 自动生成）
    CACHE_NAME = "images.npy"

    def __init__(self, data_dir: Path, *, split: str = "train",
                 test_ratio: float = DEFAULT_TEST_RATIO,
                 split_mode: str = "all",
                 monitor_frames: int = 64,
                 device: str | torch.device = "cpu",
                 image_cache: int = 64,
                 background=(0.0, 0.0, 0.0),
                 seed: int = 0,
                 use_cache: bool = True,
                 preload: bool = True,
                 exclude: set[int] | None = None,
                 max_frames: int | None = None,
                 random_bg: bool = False,
                 region_masks=None,
                 static=None) -> None:
        if split not in ("train", "test", "monitor", "all"):
            raise ValueError(
                f"split 只能是 train/test/monitor/all，实际 {split!r}")
        if split_mode not in ("all", "tail"):
            raise ValueError(f"split_mode 只能是 all/tail，实际 {split_mode!r}")
        self.root = Path(data_dir)
        self.split = split
        self.split_mode = str(split_mode)
        self.monitor_frames = int(monitor_frames)
        self.device = device
        #: 随机背景（RGBAvatar 的 `random_bg_color`）：每批换一个背景色，
        #: 避免模型把"背景恒为黑"当成捷径。
        self.random_bg = bool(random_bg)
        self.background = torch.tensor(background, dtype=torch.float32)
        self._background_np = np.asarray(background, np.float32).reshape(3)
        self._cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._cache_limit = int(image_cache)
        self._memmap = None
        self._preload = bool(preload)
        self._use_cache = bool(use_cache)
        self._rng = random.Random(seed)
        #: 区域掩码（`data.region_masks.RegionMasks`）；None = 不分区
        self.region_masks = region_masks
        #: 静态子网格（`data.static_layer.StaticLayer`）：给了就把它的顶点接在
        #: 每帧网格后面，与 `load_scene(static_mesh=...)` 的复合拓扑保持一致。
        #: 统一模型（一个高斯集绑"头 + 静态躯干"）训练时必须传。
        self.static = static
        self._region_width_checked = False

        manifest = self.root / "render_inputs.npz"
        if not manifest.is_file():
            raise FileNotFoundError(f"找不到 {manifest}")
        with np.load(manifest, allow_pickle=True) as d:
            if "mesh" not in d.files or "blend_weight" not in d.files:
                raise ValueError(
                    f"{manifest} 不是训练用的烘焙格式（缺少 mesh/blend_weight）。\n"
                    f"        实际字段：{sorted(d.files)}\n"
                    "        如果是 RDF 原始结果（x/verts），先整理成数据集：\n"
                    f"        python scripts/build_dataset.py {self.root} --name <对象名>")
            self._mesh = np.asarray(d["mesh"], dtype=np.float32)
            self._weight = np.asarray(d["blend_weight"], dtype=np.float32)
            self._names = [str(n) for n in d["names"]] if "names" in d.files else [
                f"{i:05d}" for i in range(self._mesh.shape[0])]
        if self.static is not None:
            n = self._mesh.shape[0]
            # 逐帧仿射（`torso_pose.npz`）在这里落地；没有 pose 时就是常量。
            w = int(getattr(self.static, "weld_count", 0))
            if getattr(self.static, "skin_weights", None) is not None:
                # 蒙皮带：用当帧 FLAME 头网格的颈环位移驱动躯干顶部。
                sv = np.stack([
                    np.asarray(
                        self.static.vertices_for(i, head=self._mesh[i]),
                        np.float32) for i in range(n)])
            else:
                sv = np.stack([
                    np.asarray(self.static.vertices_for(i)[w:], np.float32)
                    for i in range(n)])
            self._mesh = np.concatenate([self._mesh, sv], axis=1)
        self._n_all = self._mesh.shape[0]
        if self._use_cache:
            cache = self.root / self.CACHE_NAME
            if cache.is_file():
                self._memmap = np.load(cache, mmap_mode="r")
                if self._memmap.shape[0] != self._n_all:
                    raise ValueError(
                        f"{cache} 有 {self._memmap.shape[0]} 帧，"
                        f"数据集有 {self._n_all} 帧：重建数据集后请删除该缓存")
                from .artifact import (artifact_fingerprint,
                                       describe_mismatch,
                                       load_artifact_fingerprint)

                diff = describe_mismatch(
                    load_artifact_fingerprint(cache),
                    artifact_fingerprint(self.root,
                                         params={"kind": "images_cache"}))
                if diff:
                    raise ValueError(
                        f"{cache} 与当前数据集不一致：{diff}\n"
                        f"        删除后重跑 scripts/build_dataset.py 生成新缓存")
        # 网格/驱动参数常驻设备：每帧都要用，反复 H2D 是浪费
        self._preloaded = None
        if self._preload:
            self._preloaded = (
                torch.from_numpy(self._mesh).to(self.device),
                torch.from_numpy(self._weight).to(self.device),
            )
        self._index = self._select_split(split, test_ratio)
        if exclude:
            # 把用于评估的帧从训练切分里剔掉，避免"自己考自己"
            dropped = set(int(i) for i in exclude)
            self._index = [i for i in self._index if i not in dropped]
        if max_frames is not None:
            mf = int(max_frames)
            if mf <= 0:
                raise ValueError(f"max_frames 应为正整数，实际 {max_frames}")
            if mf < len(self._index):
                pick = np.linspace(0, len(self._index) - 1, mf).round().astype(int)
                self._index = [self._index[i] for i in pick]
        if not self._index:
            raise ValueError(f"{self.root} 的 {split} 切分为空")
        if self.region_masks is not None:
            if len(self.region_masks) < self._n_all:
                raise ValueError(
                    f"region_masks.npz 只有 {len(self.region_masks)} 帧，少于数据集的 "
                    f"{self._n_all} 帧：请重新运行 scripts/build_dataset.py 或删除后自动补全")

    # ------------------------------------------------------------ 基本信息 --

    def _select_split(self, split: str, test_ratio: float) -> list[int]:
        """按 `split_mode` 取帧下标。

        - ``all``：``train``/``all`` = 全部帧；``test``/``monitor`` = 全量里
          等间隔抽 ``monitor_frames`` 帧（**这些帧同样参与训练**，只用来选
          checkpoint，所以不要当成泛化指标）；
        - ``tail``：旧口径，末尾 ``test_ratio`` 归验证集。

        用比例/帧数而不是写死下标，换数据集时不必重算参数。
        """
        n = self._n_all
        if self.split_mode == "all":
            if split in ("train", "all"):
                return list(range(n))
            k = max(1, min(int(self.monitor_frames), n))
            if k >= n:
                return list(range(n))
            return [int(i) for i in np.linspace(0, n - 1, k).round()]
        end = supervised_end(n, split_mode="tail", test_ratio=test_ratio)
        if split == "train":
            return list(range(end))
        if split in ("test", "monitor"):
            return list(range(end, n))
        return list(range(n))

    @property
    def has_image_cache(self) -> bool:
        """是否存在 `images.npy` 缓存（有则跳过 PNG 解码）。"""
        return self._memmap is not None

    def _read_array(self, i: int) -> np.ndarray:
        """取第 i 帧的原始像素（HWC uint8）。有缓存走 memmap，否则解 PNG。"""
        if self._memmap is not None:
            return np.asarray(self._memmap[i])
        from PIL import Image

        name = self._names[i]
        path = self.root / "images" / f"{name}.png"
        if not path.is_file():
            path = self.root / "images" / name
        return np.array(Image.open(path))

    def _load_image(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        """读第 i 帧并合成背景。返回 `(rgb [3,H,W], mask [1,H,W])`。"""
        cached = self._cache.get(i)
        if cached is not None:
            return cached

        arr = self._read_array(i)
        # 直通 RGBA → 按 alpha 合成到背景；mask 只用于前景统计。
        # 不能在 alpha>127 处直接拿直通 RGB：软边里如果是旧数据残留的
        # 采集背景色，会在黑底 GT 上变成白边。
        rgb_np, mask_np = composite_rgba(arr, self._background_np)
        rgb = torch.from_numpy(rgb_np).permute(2, 0, 1).contiguous()
        mask = torch.from_numpy(mask_np.copy())[None].bool()
        item = (rgb, mask)
        if self._cache_limit > 0:
            if len(self._cache) >= self._cache_limit:
                self._cache.pop(next(iter(self._cache)))
            self._cache[i] = item
        return item

    def sample(self, i: int) -> Sample:
        rgb, mask = self._load_image(i)
        if self._preloaded is not None:
            mesh_all, weight_all = self._preloaded
            mesh, weight = mesh_all[i], weight_all[i]
        else:
            mesh = torch.from_numpy(self._mesh[i].copy()).to(self.device)
            weight = torch.from_numpy(self._weight[i].copy()).to(self.device)
        return Sample(
            mesh=mesh,
            blend_weight=weight,
            image=rgb.to(self.device),
            mask=mask.to(self.device),
            name=self._names[i],
        )

    def batch(self, indices: list[int]) -> Batch:
        items = [self.sample(i) for i in indices]
        mask = torch.stack([s.mask for s in items])
        image = torch.stack([s.image for s in items])
        bg = None
        if self.random_bg:
            color = torch.rand(3, dtype=image.dtype, device=image.device)
            image = torch.where(mask, image, color.view(3, 1, 1))
            bg = color.view(1, 3, 1, 1).expand(int(mask.shape[0]), -1, -1, -1)
        regions = None
        if self.region_masks is not None:
            h, w = int(mask.shape[-2]), int(mask.shape[-1])
            if not self._region_width_checked:
                if int(self.region_masks.width) != w:
                    raise ValueError(
                        f"区域掩码宽度 {self.region_masks.width} 与图像宽度 {w} "
                        "不一致：数据集分辨率变了，请重新生成 region_masks.npz")
                self._region_width_checked = True
            regions = self.region_masks.weights(indices, height=h, width=w)
            # alpha 目标用**羽化**权重（区域归属仍用二值的 regions）：
            # 二值目标会让交界处两层都"必须完全不透明"，合并模型单次渲染时
            # 近的那层直接盖住另一层（脖子被躯干糊掉）。
            alpha_regions = self.region_masks.alpha_weights(
                indices, height=h, width=w)
        else:
            alpha_regions = None
        return Batch(
            mesh=torch.stack([s.mesh for s in items]),
            blend_weight=torch.stack([s.blend_weight for s in items]),
            image=image,
            mask=mask,
            indices=torch.tensor(indices, dtype=torch.long),
            bg=bg,
            regions=regions,
            alpha_regions=alpha_regions,
        )

    # ------------------------------------------------------------ 迭代 --

    def __len__(self) -> int:
        """当前切分的帧数（`PrefetchSource` 也依赖它）。"""
        return len(self._index)

    def set_sample_weights(self, weights_by_frame: np.ndarray) -> None:
        """按**全局帧号**给训练采样加权（验证遍历不受影响）。

        用于"大角度帧多抽"：`weights_by_frame[i]` 是第 i 帧的权重，
        本方法只取当前切分里那些帧的权重并归一化。
        """
        w = np.asarray(weights_by_frame, dtype=np.float64)
        if w.shape[0] <= max(self._index, default=0):
            raise ValueError("采样权重长度不足，需覆盖所有全局帧号")
        picked = np.asarray([w[i] for i in self._index], dtype=np.float64)
        total = float(picked.sum())
        if total <= 0:
            raise ValueError("采样权重之和必须为正")
        self._sample_w = picked / total

    def random_indices(self, n: int) -> list[int]:
        """随机取 n 个帧号（有放回，训练用）。

        设过 `set_sample_weights` 就按权重抽，否则均匀。
        """
        w = getattr(self, "_sample_w", None)
        if w is None:
            return [self._rng.choice(self._index) for _ in range(int(n))]
        return list(self._rng.choices(self._index, weights=w.tolist(), k=int(n)))

    def random_batch(self, batch_size: int) -> Batch:
        return self.batch(self.random_indices(batch_size))

    def iter_batches(self, batch_size: int, *, shuffle: bool = False,
                     limit: int | None = None):
        """顺序/打乱遍历整份切分（验证用）。

        `limit` 只取等间隔的 N 帧；**逐批产出**，不把整份验证集物化到内存。
        """
        idx = list(self._index)
        if shuffle:
            self._rng.shuffle(idx)
        if limit is not None and 0 < int(limit) < len(idx):
            n = int(limit)
            step = max(1, len(idx) // n)
            idx = idx[::step][:n]
        for start in range(0, len(idx), batch_size):
            yield self.batch(idx[start:start + batch_size])


class PrefetchSource:
    """在后台线程里预取 batch，让取数（PNG 解码 / H2D 拷贝）与 GPU 计算重叠。

    训练时 GPU 利用率长期上不去，绝大多数情况是**取数在主线程串行做**：
    解一帧 512² PNG 要几毫秒，一个 batch 就是几十毫秒，而一步计算只有十几
    毫秒 —— GPU 大部分时间在等数据。

    用法：

        src = PrefetchSource(ManifestSource(...), batch_size=10, workers=2, depth=4)
        ... Trainer(source=src, ...)      # 训练结束会自动 close()

    `random_batch(n)` 的 `n` 会被忽略（必须与 `batch_size` 一致），
    因为预取队列按固定批大小生产。
    """

    def __init__(self, inner, batch_size: int, *, workers: int = 2,
                 depth: int = 4) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size 必须为正，实际 {batch_size}")
        self.inner = inner
        self.batch_size = int(batch_size)
        self.workers = max(1, int(workers))
        self._queue: queue.Queue = queue.Queue(maxsize=max(1, int(depth)))
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._error: BaseException | None = None
        self._started = False

    # ------------------------------------------------------------ 生命周期 --

    def start(self) -> "PrefetchSource":
        if self._started:
            return self
        self._started = True
        for k in range(self.workers):
            th = threading.Thread(target=self._work, name=f"prefetch-{k}",
                                  daemon=True)
            th.start()
            self._threads.append(th)
        return self

    def close(self) -> None:
        self._stop.set()
        # 唤醒可能阻塞在 put 上的线程
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        for th in self._threads:
            th.join(timeout=1.0)
        self._threads.clear()

    def __enter__(self) -> "PrefetchSource":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.close()

    # ------------------------------------------------------------ 取数 --

    def _work(self) -> None:
        while not self._stop.is_set():
            try:
                batch = self.inner.random_batch(self.batch_size)
            except BaseException as e:                        # noqa: BLE001
                self._error = e
                return
            while not self._stop.is_set():
                try:
                    self._queue.put(batch, timeout=0.2)
                    break
                except queue.Full:
                    continue

    def random_batch(self, batch_size: int):
        if not self._started:
            self.start()
        if int(batch_size) != self.batch_size:
            raise ValueError(
                f"PrefetchSource 固定批大小 {self.batch_size}，"
                f"调用方给了 {batch_size}")
        while True:
            if self._error is not None:
                raise self._error
            try:
                return self._queue.get(timeout=0.2)
            except queue.Empty:
                continue

    def __len__(self) -> int:
        return len(self.inner)

    def iter_batches(self, batch_size: int, shuffle: bool = False,
                     limit: int | None = None):
        """验证遍历直接透传（预取对顺序遍历没意义，反而占内存）。"""
        return self.inner.iter_batches(batch_size, shuffle=shuffle, limit=limit)


