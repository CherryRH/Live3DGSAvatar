# FLAME 语义区域资产与 sample 语义先验

> 后续（2026-12-18）：用户认为 sample 阶段的采样效果仍不理想，sample 阶段已从
> 流程中删除；语义分区资产保留为分析工具。下方 sample 接入部分记录的是当时的
> 实验，不代表当前管线。

## 结论

官方 FLAME 已经提供了**顶点级语义 mask**（`FLAME_masks.pkl`，FLAME 官网
`FLAME_masks.zip`），这是社区常用的部件资产（GaussianAvatars、NHA 等使用；
MICA 也分发同一份），不需要重新训练语义分割。它包含 `eye_region`、`neck`、
左右眼球/耳、
`forehead`、`lips`、`nose`、`scalp`、`boundary`、`face` 等，但这些 mask
**有重叠、不是互斥分区**，也没有单独的“头顶/后脑”。

本项目新增了可复用的统一分区资产：

- 代码：`src/live3dgsavatar/data/flame_regions.py`
- 生成资产：`data/FLAME2023/flame_regions.npz`（已生成；`data/` 不入库）
- 输入：官方 `FLAME_masks.pkl`（已放在 `data/FLAME2023/`）+ 现有 FLAME 拓扑
- 输出：顶点/面/UV 顶点/UV 面的互斥 region id，以及粗粒度 group id

`sample` 阶段已接入该资产：类别先验从“只看 UV 最近邻”改为
“语义组先验（组内已观测 hair/skin 计数）+ 组内 UV 局部证据”。在
`avatars/074/front` 上，14,429 个未观测头部高斯中：

| 指标 | 旧：全局 UV kNN | 同组 UV kNN | 新：组先验 + 组内 UV |
|---|---:|---:|---:|
| 未观测 hair | 435 | 611 | **11,730** |
| 未观测 skin | 13,994 | 13,818 | **2,699** |
| 未观测 scalp 中 hair | 356 / 11,730 | 503 / 11,730 | **11,730 / 11,730** |

后脑（yaw 180°）不再是肤色，见
[四视角对比](../../tmp/inspect/074-front-sample-yaw.png)
（上=fit，下=sample；含 0/-90/+90/180）。

## 先例与来源

- FLAME 官方 `FLAME_masks.zip`：
  <https://files.is.tue.mpg.de/tbolkart/FLAME/FLAME_masks.zip>
  （内含 `FLAME_masks.pkl`、readme 和可视化 gif）
- [GaussianAvatars](https://github.com/ShenhanQian/GaussianAvatars) 的
  FLAME 下载说明要求 `FLAME_masks.pkl`（`FLAME Vertex Masks`）。
- [MICA](https://github.com/PeterZs/MICA) 仓库的
  `data/FLAME2020/FLAME_masks/` 也存放同一份 mask 和 readme。
- [Neural Head Avatars from Monocular RGB Videos](https://openaccess.thecvf.com/content/CVPR2022/papers/Grassal_Neural_Head_Avatars_From_Monocular_RGB_Videos_CVPR_2022_paper.pdf)
  把 FLAME 部件 mask 变成顶点语义标签，并做空间软化后的语义条件；
  代码见 [neural-head-avatars](https://github.com/philgras/neural-head-avatars)。

因此“基于 FLAME 网格做语义区域”本身是成熟做法；本项目新增的是
**互斥分区、头顶/后脑派生切分、粗粒度分组和 UV 映射**，并把它做成阶段外
可复用的资产。

## 分区规则

细粒度区域（`REGION_NAMES`）：

```text
left_eyeball / right_eyeball / left_ear / right_ear / eye_region /
lips / nose / forehead / scalp_top / scalp_back / scalp_side /
face / neck_base / neck / mouth_inside / teeth
```

生成规则：

1. 官方 mask 重叠时按优先级覆盖：`neck < boundary < face < forehead < nose
   < lips < eye_region < 左右耳 < 左右眼球 < scalp`（后者覆盖前者）。
2. 官方没有“头顶/后脑”：把官方 `scalp` 按模板坐标切成
   `scalp_top`（y > 0.06）、`scalp_back`（其余且 z < -0.06）、
   `scalp_side`（其余）。这是**几何派生**，不是官方语义标签。
3. 官方 mask 漏掉的 200 个隐藏顶点按连通块补齐：口腔内壁 → `mouth_inside`，
   眼窝内壁 → `eye_region`，耳内小凹 → 左右耳；追加的 60 个牙齿顶点/56 个面
   → `teeth`。
4. 面标签取三个顶点标签的多数票（平票按 `REGION_NAMES` 的“具体程度”顺序）；
   `face_purity` 记录票数。当前 10,032 个面中，纯度 3/2/1 分别为
   9,331 / 673 / 28 个。
5. UV 面与网格面一一对应，UV 顶点标签由面角映射。完整结果里 5,083 个顶点
   （5,023 FLAME + 60 牙齿）、10,032 个面、5,178 个 UV 顶点都有标签。

粗粒度组（`REGION_GROUPS`，采样使用）：

```text
eyeball  ear  eye_region  lips  nose  forehead  scalp  face  neck
mouth_inside  teeth
```

`scalp_top/back/side` 合并为 `scalp`，`neck_base` 合并为 `neck`，左右眼球/耳
分别合并为 `eyeball`/`ear`。资产带分区版本和 FLAME 拓扑指纹；官方 mask 或
模板变化会自动重建。`.npz` 同时保存 `uv_vertex_region` / `uv_face_region`，
可直接用于 UV 纹理分析。见 `../tmp/flame_regions_uv.png` 和
`../tmp/flame_groups_uv.png`。

## sample 接入

```text
组内已观测计数作先验：n_group_c（c = hair/skin）
组内 UV 局部证据：p_local_hair（同组最近邻投票）
k = min(sample.uv_neighbors, n_group)
posterior_hair = (n_group_hair + k * p_local_hair) / (n_group + k)
```

某组完全没有已观测样本时，该组查询回退全局 UV kNN，并把行数写入
`analysis.json` 的 `semantic_regions.global_fallback_queries`。074/front
本次回退 0 行。`sample.npz` 追加 `region_group` 和 `region_fallback`，
`analysis.json` 追加每组的观测/类别/采样计数。

**为什么不能只做“同组 UV 最近邻”**：观测到的 scalp 在 UV 上是一个环，
内部是 hair、边缘是 skin；未观测的头顶/后脑在环外侧。即使限制到同组，
最近邻仍会落在边缘的 skin 上——本轮实验里同组 UV kNN 仍给出
503 hair / 11,227 skin。加入组内全体已观测计数的先验后，scalp 才整体
落到 hair。

## 验证

- `tests/unit/test_flame_regions.py`：分区覆盖、UV 映射、左右侧/牙齿、
  资产写回与脱离官方 mask 复用、缺文件报错。
- 历史 `tests/unit/test_sample_stage.py`：组内 UV 防跨组扩散、组先验压过边界
  skin 邻居、旧 UV 先验行为保留（该测试已随 sample 阶段删除）。
- `tests/unit/test_flame_head.py`：模板加载重构后的 head ring 回归。
- `./avatar.sh verify avatars/074/front` 通过。
- 全套单元测试：`pytest tests/unit` 为 607 passed / 2 skipped；
  `python tests/run_tests.py tests/unit` 为 607 passed / 0 failed / 2 skipped。

## 限制与未做

- 头顶/后脑切分阈值是启发式坐标，不是官方标注；换 FLAME 版本需复核。
- 官方 `eye_region` 包含眉毛/鼻根带，`face` 是扣掉五官后的剩余脸颊/下巴；
  没有独立的眼睑、眉毛、脸颊、下巴子区。
- 没有后脑 GT，语义正确性目前只能视觉核对；要量化需要 held-out 相机或
  360° 多视角数据。
- 组先验是统计先验，不是学习模型。胡须脸/光头等分布会由观测计数驱动，
  但未观测的脸部胡须仍可能被组多数拉成皮肤。
- 本次没有改各字段独立重采样、形变基采样或 SyncFix；采样值仍不是局部
  连贯的 patch 采样。
