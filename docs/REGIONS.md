# 区域划分：头 / 颈带 / 躯干

带肩数据（`user1` 这类有衣服/肩部的视频）一进训练管线，头部质量就会下降。
根因不是"数据脏"，而是**所有权没有被显式定义**：谁解释哪片像素、哪个基该动哪块，
此前全靠"谁能画得更好"隐式竞争。本文描述把这套东西收敛成一条标准管线的结果。

> 设计背景与判据见 `docs/Reviews/DESIGN-2026-12-01-SHOULDER-NECK.md`；
> 这里只写**怎么用**和**为什么这么定**。

## 1. 三个概念

| 概念 | 含义 | 唯一实现 |
|---|---|---|
| **接缝（seam）** | 一条在**躯干空间**固定的折线，落在真实领口线上 | `core/regions.py` |
| **头区 support** | 逐帧二值掩码：**头的几何覆盖到哪儿**（网格轮廓 ∪ 头发） | `data/region_support.py` |
| **区域权重** | 逐像素的 `head / collar / torso`，三者相加恒为 1 | `core/regions.weights_from_*` |
| **分层合成** | 头层和躯干层各自渲染后按权重混合（不是 over） | `core/render/composite.py` |

为什么接缝必须在躯干空间：整头刚性转头时，FLAME 颈口环（30 顶点，锁骨高度）
在 60° yaw 下整体滑移 **9.2 cm（最大 11.1 cm）**。任何"在解剖颈根缝合两张面"的方案
都要求颈柱在 10 cm 内吸收这个扭转，视觉上不成立。而**领口线**在数据里是真实存在、
静止、高对比的边界，衣领天然遮住颈部形变——把接缝放在这里，需要吸收的形变被衣服挡住。

反过来说：**不要用随头旋转的颈根环去投影边界**。那会让边界跟着头扫过脸颊，
也是本项目早期"越训越紧、头部边缘发虚"的根源。

## 2. 数据侧：只加掩码，不动数据

生成（一次性，不需要 GPU 也能跑，前提是人像解析权重已就位）：

```bash
python scripts/make_region_masks.py --subject user1
# 产物：datasets/user1/region_masks.npz
```

它**只写一个新文件**：不改 `render_inputs.npz`、不改 `images/`、不改 alpha、不动网格。
因此"要不要分区训练"是一个随时可开关的变量，而不是一次性数据手术。

文件内容：

| 字段 | 形状 | 含义 |
|---|---|---|
| `support` | `[N, H, W]` bool | **几何依托的头区掩码**（优先使用，见 §2.1） |
| `weight` | `[N, H, W]` uint8 | 可选：support 的羽化版，只用于 alpha 目标 |
| `rows` | `[N, W]` float32 | 每列接缝行号（像素）；`-1` 表示该帧无效 |
| `valid` | `[N]` bool | 是否估出了领口 |
| `band_px` | 标量 | 过渡带总宽 |
| `outside` | 字符串 | `top` / `ignore`；只在"没有逐列行号"时生效（见 §7） |
| `meta` | JSON 字符串 | 来源、模型、平滑窗口、中位接缝行等 |

估领口的流程：人像解析（`data/garment.py`，标签 4=Upper-clothes / 7=Dress）→
每列衣服最高行 → 用**全帧中位行**剔除分割错误列（偏离超过图像高度 18% 的列视为误判）
→ 逐列插值补洞 → 沿列盒式平滑。一帧衣服像素少于 `min_cloth_px`（默认 64）时判为
"没有躯干"，整帧无效。

**无效帧的语义是"不切"**：接缝被推到图像外，`head=1, torso=0`。宁可少切，不在错误的
位置切一刀——切错会把真实的颈部/下颌像素教成透明，这正是我们要避免的。

### 2.1 几何 support（`--geometric`，非默认）

只按列切一条横线回答不了"肩部、敞口、吊带"：那些像素只要在接缝上方就会被判给头，
于是头层被要求去画肩/领口（边缘散落的高斯、半透明鬼影都是这么来的）。
`data/region_support.head_support` 用三条**语义/几何**事实的交集代替横切：

```
support = 接缝上方 ∩ ¬衣服 ∩ (FLAME 投影轮廓 ∪ 头发)
```

- 轮廓逐帧投影、外扩 `SUPPORT_DILATE_PX`（默认 20）像素；
- 头发来自人像解析（标签 2），补上网格画不出的发梢；
- `¬衣服` 保证头层没有任何理由去渲染布料（领口整块归躯干）。

**外扩不是"羽化"**，而是"网格表达不了的那一圈"的容差：FLAME 颈管比真实脖子细、
发梢在网格之外。实测 user1：外扩 2px 时漏掉约 3k 个脖子/头发像素（占头区 4%），
这些像素被判给躯干，躯干的管子就把脖子糊掉（合并单次渲染掉 2 dB）；外扩 20px 时
漏掉的只剩个位数，而"多算进来"的前景像素为 **0** —— 也就是只补容差，不改归属。

于是 `head` 与 `torso` **逐像素二值互补**：没有过渡带，就没有"两层各画一半"，
合成覆盖率自然是 1，分层训练也可以直接把这个二值 support 当 alpha 目标。

`rows` 仍会写；不给 `--geometric` 时就是默认的"每列接缝行 + 过渡带"路径。
代价是 `region_masks.npz` 从 2.7 MB 变约 11 MB（bool 逐帧压缩约 2.6 KB）。

**实测（user1，同一批 100 帧留出集，均值）**：

| 区域定义 | 2D 加权合成 | 合并单次渲染 | 头区 | 躯干区 |
|---|---:|---:|---:|---:|
| 每列接缝 + 过渡带（默认） | 21.72 | **21.28** | **29.90** | 18.62 |
| 几何 support（二值 alpha，外扩 2px） | **22.36** | 18.94 | 26.34 | 16.37 |
| 几何 support（二值 alpha，外扩 20px） | — | 19.58 | 25.76 | 17.11 |
| 几何 support（羽化 alpha） | 19.71 | 20.82 | 25.74 | 18.61 |

结论：几何 support 在**2D 加权合成**上更好（+0.6 dB，头/躯干都涨），但在**合并
单次渲染**上差 2.3 dB —— 归属变成二值后躯干在领口处不再"淡出"，近的那层
（躯干管子）把头层的脖子盖掉了；外扩 2px→20px 只把差距从 -2.3 收到 -1.7。
所以默认仍走接缝行；真正的解法是让躯干模板有领口几何（见 §6）。

可选 `--alpha-feather` 会另存一份羽化的 `weight`（只用于 alpha 目标）；它让交界处
两层都淡出，单次渲染好一些，但 2D 合成在带内会塌到 ~0.5 覆盖率。

## 3. 训练侧

```bash
bash train_base.sh --subject user1 --regions          # 打开
bash train_base.sh --subject user1 -- --regions --no-repairs   # 直传训练参数
```

参数全部在 `configs/regions.yaml` 的 `regions` 下（**脚本里不再有第二份默认值**）：

| 键 | 作用 |
|---|---|
| `enabled` | 总开关；关闭时完全走原路径（逐字节兼容） |
| `band_px` | 过渡带总宽（像素）；0 = 硬边界 |
| `outside` | 折线 x 范围之外的列：`top` 退回最高行（排除两侧肩部、保留头发） |
| `loss.head/collar/torso` | 三块**各自归一化**后加权；系数会被归一化成和=1，所以"打开分区"不改变整体量级 |
| `loss.ssim` | SSIM 用哪块：`head`（默认）/ `all` / `none` |

为什么必须"各自归一化"而不是给一张 `weight_map`：`weighted_l1` 的分母是权重之和，
一张整体权重图只能做再加权，不能保证三块各占固定份额；而且 SSIM/LPIPS 不吃
`weight_map`，语义会不一致。实现见 `training/objectives.py:_region_l1`。

**基解耦（推荐做法）**：`configs/model.yaml` 的 `num_basis_in` 控制"哪些驱动维进入基"。
头层模型把它设成 `100`（只用表情维，姿态完全交给网格绑定），躯干层模型用常数驱动或
独立小基。这样"衣服不跟头动"不是靠损失去压，而是**驱动它的基根本不吃头姿**——
RGBAvatar 的 NeRSemble 配置本来就是 `num_basis_in: 100`。

## 3.5 分层训练与评测（头 / 躯干两个模型）

同一套区域掩码可以训练**两个独立模型**：头层（FLAME）和躯干层（静态模板）。
每层只监督自己的区域，合成时再接起来。

```bash
# 1) 躯干模板（现有参数网格）+ 训练资产（柱面 UV）
python scripts/build_torso.py --subject user1
python scripts/prepare_torso_asset.py --subject user1

# 2) 两个模型（都用区域掩码）
python scripts/train.py --subject user1 --work-name head_regions \
    --layer head --regions --iterations 6000 --model-config configs/model_rgb.yaml
python scripts/train.py --subject user1 --work-name torso_regions \
    --layer torso --regions --iterations 12000 --model-config configs/model_torso.yaml

# 3) 合成评测（分区 PSNR + 对比图 + 头转 showcase）
python scripts/eval_layered.py --subject user1 \
    --head-work head_regions --torso-work torso_regions \
    --frames 100 --yaws "0,20,40" --head-coverage
```

分层语义（`--layer` 覆盖 `configs/regions.yaml` 的区域权重）：

| `--layer` | 损失区域权重（头/颈带/躯干） | 形变基 | 验证区域 |
|---|---|---|---|
| `all`（默认） | 取配置（1.0 / 0.8 / 0.6） | 正常 | 全前景 |
| `head` | 1.0 / 0.5 / 0.0 | 正常 | `head` |
| `torso` | 0.0 / 0.5 / 1.0 | **永不激活**（静态层） | `torso` |

两个必须知道的细节：

1. **alpha 目标按区域裁剪**。分层时 `alpha_target = mask × 本层区域权重`，
   否则头层会因为躯干区 alpha=0 而被 alpha 项处罚，被鼓励向下 splat 去解释衣服。
   几何 support 下这个权重是 0/1，所以目标天然是二值归属（每像素恰好一层负责）。
2. **合成用 `head_coverage`**。固定接缝在头转时会失效：转过去的脸颊会落进
   接缝以外的列（那里接缝被肩部抬高），躯干的领口模糊就糊到下巴上。
   开 `head_coverage` 后接缝退化成"头层没覆盖时的先验"，
   `w_head ← 1−(1−w_head)(1−cov)`。

### 3.6 合并成一个 work（GUI 只能载入一个模型）

GUI 是"一个 `avatar` + 一套拓扑"，而分层是两个模型、两套拓扑（头绑 FLAME
的 5083 顶点、躯干绑 `torso_asset` 的 630 顶点）。直接把躯干层当普通模型载入，
它的 `face_id` 会指到 FLAME 的三角形上 —— 就是"错误绑定"。

`merge_avatar_layers.py` 把躯干顶点**接在 FLAME 顶点之后**（面表 / UV 面表同步
偏移），两个层于是活在同一套拓扑里：

```bash
python scripts/merge_avatar_layers.py --subject user1 \
    --head-work head_regions --torso-work torso_regions
# → models/user1/layered/{model.ply, config.yaml, static_mesh.npz, layers.json}
```

- 躯干段逐帧恒定 → 静止躯干是白拿的，不需要额外骨骼；
- 一次光栅化渲染，**层间遮挡由深度排序决定**（2D 加权合成做不到这一点）；
- 躯干层的形变基清零（否则会被头层的权重投影 MLP 带动）；
- `load_scene` 看到 `<work>/static_mesh.npz` 就自动拼拓扑，训练/评测/GUI 都不用改。

同一批留出帧上：合并单次渲染 21.28 dB / 合成 21.12 dB（均值口径），
且合并版只有一次渲染、一个模型（GUI 直接可选）。

## 4. 评测侧

```bash
bash eval.sh --subject user1 --work-name <版本> -- --regions
```

报告里多一个 `quality.regions`：

```json
{"head":   {"psnr_masked": {"median": 29.1, ...}, "ssim": {...}, "n": 998},
 "collar": {...}, "torso": {...}}
```

口径与主指标完全一致（同样的 `psnr_masked` + `Accum` 中位数），只是掩码换成
"前景 mask ∩ 区域 mask"，避免报告里出现两套 PSNR。颈带在小图/裁剪上可能因像素太少
被跳过（阈值 16 px）。

判断"带肩数据有没有把头部带坏"就看 `quality.regions.head.psnr_masked` 与纯头层数据集的
差距，而不是全图 PSNR——全图会被衣服面积主导。

## 5. 分层合成

`core/render/composite.py` 是全项目唯一的"两张图拼起来"实现：

```python
from live3dgsavatar.core.regions import weights_from_rows
from live3dgsavatar.core.render.composite import render_layered

w = weights_from_rows(rows, H, W, band_px=20.0)
res = render_layered(gaussians, head_mask, rasterizer, camera, bg, w)
res.out      # 合成图（已叠背景）
res.head     # 头层预乘渲染（零背景），供分层损失
res.torso    # 躯干层预乘渲染
```

公式与两条硬性约定：

```
C = C_head·w_head + C_torso·w_torso
A = clamp(A_head·w_head + A_torso·w_torso, 0, 1)
color = C + background·(1 − A)
```

1. **两层必须用零背景渲染**（`render_layered` 负责）。否则背景被算进每层的颜色，
   合成两次后重复叠加。
2. **必须 clamp alpha**。过渡带内两层都覆盖到接近观测 alpha 的值，加权和会 >1，
   不夹紧会出现一圈"发亮"的环。

## 6. 已知限制

1. **只支持固定相机**：`rows` 是屏幕空间的。相机移动时需要改存 3D 接缝环 + 逐帧躯干
   变换（`core/regions.project_polyline` 已提供投影，接口扩展点在这里）。
2. **领口估不出来时退化为不切**：低领/无领数据（颈部可见段很长）会出现
   "颈部整块刚性"，这是预期行为，不是 bug；解法是颈部 twist 场（尚未实现）。
3. **颈带很薄**：三块互补归一化后，`collar` 的 argmax 区域只有 1–2 行（512² 上约
   10 行）。做损失没问题（用软权重），做"区域二值掩码统计"时会偏小。
4. **support 的边界是硬切**：头/躯干在 support 边界上一刀切（没有羽化）。边界落在
   脖子皮肤上时，两层的颜色若有差异会看出来；需要羽化时用 `collar` 那一档（目前
   几何路径下恒为 0）。
5. **头发归属**：头发应始终算 head。解析模型把头发判成衣服时，`rows` 会被中位行
   约束拉回来；极端情况（长发盖住肩）需要人工检查 `meta["valid_ratio"]`。

## 7. 新数据集接入检查清单

1. `python scripts/make_region_masks.py --subject <对象>` → 看 `有效帧` 比例
   （低于 ~80% 说明分割/构图有问题，先别开分区）。
2. 用 `--dry-run` 看训练入口打印的 `regions(头/颈带/躯干 …, 带 …px, 有效帧 …%)`。
3. 短训 2k 步，对比 `eval.sh --regions` 的 `quality.regions.head`，
   与同对象纯头层的 `psnr_masked` 比（差 ≤0.3 dB 才算没被衣服带坏）。
4. 录一段 ±40° 转头 showcase，人眼确认接缝处没有暗环/重影。
