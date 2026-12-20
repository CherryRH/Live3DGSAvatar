# data

`src/live3dgsavatar/data/` 负责"数据长什么样"和"怎么取一批"。

数据构建的 CLI 在 `commands/`，实现在 `data/build/`（视频、抠图、mask、缓存）与 `pipeline/build_dataset.py`（RDF → 烘焙格式）；`scripts/` 只保持薄入口。

## 1. 数据集格式

`datasets/<对象>/` 有两种可驱动格式：

| 格式 | 判据 | 说明 |
|---|---|---|
| manifest | `render_inputs.npz` | 帧内已含网格、驱动参数、相机；训练/评测默认 |
| checkpoint | `checkpoint/*.frame` | 需要 FLAME 前向还原网格 |

共用可选目录：

```text
images/   抠图人像（RGBA，直通 RGB），训练/评测目标
input/    原始画面，RDF 实时驱动优先使用
```

从视频构建：

```bash
bash build_dataset.sh --video videos/crh_1 --name crh_new
# 只调试前 300 帧：
bash build_dataset.sh --video videos/crh_1 --name crh_new --limit 300
```

视频入口依次做：

1. `ffmpeg` 按 `--fps`（默认 30）抽帧；
2. 用 U2Net 逐段估人像 bbox，并用 InsightFace 脸框做**自适应头肩构图**：
   - 头顶留 `0.08×脸框高`；
   - 下沿到下巴以下 `0.25×脸框高`（锁骨/上肩区域）；
   - 取景边长至少覆盖 `80%` 的估计肩宽（肩宽 ≈ `1.9×脸框宽`），
     全片取 p90 边长避免逐帧变焦，窗口中心跟随脸心；
   - 没有可用人脸时才回退到头宽裁剪（`head_factor=2.0`、`top_margin=0.06`）。
   **默认不再需要逐视频调 `head_factor`/`top_margin`**；这两个参数保留为
   特殊视频的手动覆盖。窗口超出原图宽度时用背景色补成方形（不做非等比
   缩放）；BiRefNet 会把补边抠掉。
3. 输出 `input/`（裁好的 RGB，供 RDF 跟踪）与 `images/`（裁好并抠图的 RGBA）；
4. RDF 在 `input/` 上跟踪，最后烘焙成 `datasets/<name>/`；
   `input/` 会复制保留，便于对照。
5. 最终 `images/` 用 BiRefNet-portrait（PyTorch）做人像 matting；裁切阶段仍用
   U2Net 估人像 bbox。BiRefNet 输出的软 alpha 更适合发丝、耳饰和眼镜边缘，
   不再做硬内缩。
   matting 后必须做一次**边缘 RGB 清理**：`alpha < 0.02` 的 RGB 置黑，
   `0.02 <= alpha < 1` 的 RGB 用最近的不透明前景色替换
   （`live3dgsavatar.data.rgba.clean_edge_rgb`）。只改 RGB，不改 alpha；
   否则软边里会保留采集背景色，黑底 GT 上就是白边。
   这一步由 `build_dataset` 内部的 BiRefNet 抠图完成；边缘 RGB 用空间+颜色联合取色（`clean_edge_rgb`），避免发丝被染成肤色。
6. **可选**：用 `--remove-clothes` 让 SegFormer 去掉 Upper-clothes/Dress，
   保留脸、头发、脖子和露出的胸口；肩部衣服变透明，不额外增加训练 mask。
   去衣效果不稳定，默认**保留上衣**；只有纯头/实验需要才显式开启。
   模型目录：`data/matting/birefnet_portrait/`、`data/matting/clothes_seg/`。
   下载：
   ```
   python -c "from huggingface_hub import snapshot_download; \
     snapshot_download('ZhengPeng7/BiRefNet-portrait', local_dir='data/matting/birefnet_portrait')"
   python -c "from huggingface_hub import snapshot_download; \
     snapshot_download('mattmdjaga/segformer_b2_clothes', local_dir='data/matting/clothes_seg')"
   ```
   说明：衣服解析模型来自 ATR human parsing；使用前确认其许可证适用于项目。

7. 所有消费端（训练 `ManifestSource`、`render_test` 的对比/视频/showcase、
   GUI 对比帧）都必须用 `live3dgsavatar.data.rgba.composite_rgba*()` 按
   `rgb*alpha + bg*(1-alpha)` 合成；mask 统一为 `alpha > 0.5`。不能再在
   `alpha > 127` 处直接拿直通 RGB —— 这会把软边里的背景色当 GT 显示。

`datasets.py`：

- `inspect(cfg, name)`：读帧数、格式、是否有 images/input；
- `list_datasets(cfg)`：只返回可驱动数据集；
- `resolve_dataset_dir(cfg, name)`：不存在/不可用时给出明确错误；
- `data_root(cfg)`：展开 `paths.data_root`。

## 2. Scene

`scene.py` 把数据集读成渲染所需的统一结构：

```text
Scene.frames        list[dict]：mesh [V,3]、blend_weight [D]
Scene.faces         [F,3]
Scene.uvs           [Vuv,2]
Scene.uv_faces      [F,3]
Scene.K             [3,3]
Scene.R / T         相机外参
Scene.K_list        可选逐帧内参
Scene.w2c_list      可选逐帧 world→camera
Scene.dataset_frames 数据集总帧数
```

设备契约：`load_scene(device=...)` 后所有张量都在同一设备；调用方不要再逐个
`.to()`，漏掉一个就会触发 indices/device 不一致。

`load_scene(frames=...)` 可只载入部分帧，`total_frames` 仍保留数据集总数。

## 3. 样本源

`ManifestSource`：

- `split="train" | "test" | "all"`；
- `split.mode` 默认 `all`（全部帧参与训练）；`tail` 才用 `test_ratio`（默认 0.3）
  把末尾 30% 排除出训练；
- 图像按需读取，带 LRU 缓存；`images.npy` 可选；
- 读取时把 mask 外填成背景色，训练侧只处理 RGB。

样本：

```text
mesh          [V,3] float32
blend_weight  [D] float32
image         [3,H,W] float32（已合成背景）
mask          [1,H,W] bool
```

批次 `Batch`：

```text
mesh / blend_weight / image / mask
weight        [B] 可选，逐样本损失权重
weight_map    [B,1,H,W] 可选，逐像素监督权重
K / w2c       [B,...] 可选，逐样本相机
```

`render_inputs.npz` 可选带 `K_frames [N,3,3]` 与 `w2c_frames [N,4,4]`。
给了它们时，`ManifestSource` 会在每个 `Batch` 里带上该帧相机，训练验证/渲染
按帧使用；否则沿用全局 `K`/`w2v`。单相机数据不需要这两项。多相机拼成的
单目训练集必须同时提供这两项，并把 mask 也按帧相机生成好。

`PrefetchSource` 用后台线程预取，减少 PNG 解码造成的 GPU 空转。

## 4. FLAME

- `flame_model.FlameModel`：加载 FLAME 模板、shape/expression 基，前向输出顶点；
- `flame_topology`：构建/缓存 UV 拓扑；10032 行对应 `face_id` 上界；
- `checkpoint_loader`：读 RDF dump 的 129 维参数：

```text
[0:100]    表情
[100:106]  头姿 rot6d
[106:112]  下颌 rot6d
[112:124]  眼球两组 rot6d
[124:126]  眼睑
[126:129]  平移
```

`mesh_and_weight()` 返回 `(mesh, blend_weight)`；rot6d 归一化后供前向与绑定共用。

### 语义区域（`flame_regions.py`）

官方 `FLAME_masks.zip` 解出的 `FLAME_masks.pkl` 给出有重叠的顶点集合
（`eye_region`、`neck`、左右眼球/耳、`forehead`、`lips`、`nose`、`scalp`、
`boundary`、`face` 等）。把它放到 `paths.flame_dir` 后，`data/flame_regions.py`
会生成一套**互斥**的顶点/面/UV 分区，并缓存到同目录的 `flame_regions.npz`：

```text
eyeball  ear  eye_region  lips  nose  forehead  scalp  face  neck
mouth_inside  teeth
```

细粒度区域为左右眼球、左右耳、`eye_region`、`lips`、`nose`、`forehead`、
`scalp_top`/`scalp_back`/`scalp_side`、`face`、`neck`/`neck_base`、
`mouth_inside`、`teeth`。`scalp_top/back/side` 是官方 `scalp` 在模板坐标里的
派生切分（y>0.06 为头顶，其余 z<-0.06 为后脑）；官方没有“头顶/后脑”独立 mask。
面的标签按三个顶点多数票，`face_purity` 记录票数；UV 面与网格面一一对应，
UV 顶点标签由面角映射。粗粒度组（`scalp_*` 合并成 `scalp`）保留给纹理分析/
统计使用；`sample` 阶段已移除，语义资产不再进入训练路径。

资产带 `REGION_VERSION` 与 FLAME 拓扑指纹，模板或官方 masks 更新会自动重建。
有有效资产时不需要保留 `FLAME_masks.pkl`；要重建则必须放回官方文件。
`FLAME_masks.zip` 由 FLAME 官网提供
（<https://files.is.tue.mpg.de/tbolkart/FLAME/FLAME_masks.zip>）；这些资产沿
`data/*` 不入库。

### 头区域 mask（`head_masks.npz`）

`data/flame_head.py` 从 FLAME 颈根开放环（ring 0）沿网格 BFS 取顶点环：
ring 5 是跳过肩胸裙边后的干净单闭合颈部环（26 顶点、组内度数 2）。保留下来的
三角面 `min(ring) >= 5`，边界就是这条环；不切拓扑、不改 UV/牙齿，眼睛与牙齿
（独立分量）原样保留。环编号在 `configs/dataset.yaml` 的
`dataset.masks.head_ring` 固定为 5。

- 生成：`build_dataset` 的轻资产补全自动写 `datasets/<对象>/head_masks.npz`
  （`masks.json` 记录 ring）；训练/评测缺文件时 `FrameMasks.ensure` 自动补。
- 训练口径：`profile.masks.fit/repair` 可用 `kind=head`（默认 `dilate=0`）或
  `full`；当前 fit/repair 模板默认 `full`，`head` 保留为头壳专用口径。
  `head` 不覆盖 `surface_masks.npz`。
- 旧的 `mask.kind=surface` 保留作对照（FLAME 完整表面，含肩胸裙边）。

## 5. 姿态

`pose.py`：

- `rot6d_to_matrix(d6)`：6D → 3×3；
- `head_yaw(blend_weight)`：`atan2(-R[2,0], R[2,2])`，度；
- `head_pitch(blend_weight)`：`asin(R[2,1])`，度；
- `angle_weights(yaw, scale=20, floor=1)`：大角度样本加权。

这些函数用于选角、统计与角度加权采样，不参与模型前向。

## 6. 数据集构建的抠图

`build_dataset` 对视频默认跑 BiRefNet 生成 RGBA；如果输入帧**已经带 alpha**，
会自动识别并跳过（不再对已抠好的图二次 matte），也可用 `--no-matte` 强制。
已抠图的输入缺少 alpha 时会补不透明 alpha，由调用方保证背景已去除。

## 7. 模型目录（旧）

`models.py` 仍保留旧目录工具（`models_root` / `list_models` / `promote_model`），
服务 `render_test.py` 等"直接给 PLY"的路径；新流程的模型在 avatar 包里
（`avatars/<subject>/<name>/models/model_<stage>.ply`），见 [`AVATAR.md`](AVATAR.md)。

加载结构时按"PLY 内嵌 → avatar `profile.structure` → 旧目录 `config.yaml`"的顺序；
新流程只用前两者。

## 8. 修复图背景

修复图渲染在灰底（`view_bg`），而 **SyncFix 本身只输出 RGB**（`inference.py`
把输入/输出都转 RGB，模型没有 alpha 头），透明背景只能由后处理做。

`repair.mask: auto`（默认）先跑 BiRefNet matte 取头/发轮廓，再与背景色键
（`key_threshold`）取并集：matte 负责发丝软边，色键保住靠近浅灰底的白衣领。
输出是**真 RGBA**（alpha=0 处 RGB=0），训练侧按 alpha 合成，不会再学到灰白边。
旧值 `mask: render` 用 base 渲染 alpha 反解，SyncFix 把灰底画回来时会留下轮廓灰边。

## 9. RDF 导出

`tracking/tracked.py`：

- `load_rdf_dump(path)`：读 RDF 二进制/JSON dump；
- `to_frames(dump, flame_dir)`：转成 `mesh + blend_weight`；
- `frames_schema` / `load_frames_dir`：按目录批量读取；
- 数据集构建和实时驱动共用同一套参数解释。

RDF 仓库（RealDenseFace）现在是 `submodules/RealDenseFace`（git submodule）；
`scripts/rdf_dump.py` / `scripts/rdf_bridge.py` 的默认 `--rdf-root` 指向它。
它需要独立的 `realdenseface` 环境与自己的 CUDA 扩展，**不装进 `live3dgs`**。

## 10. NeRSemble（公开多视角数据集）

NeRSemble 需要先在[官网申请访问](https://tobias-kirschstein.github.io/nersemble/)；
通过后会收到一个 `NERSEMBLE_*` 下载 URL。**主数据不带 FLAME tracking**，
且全量超过 1.5 TB；按 participant/sequence/camera 选子集。数据许可为
申请制、教育/研究用途、禁止转发；数据放 `datasets/`（gitignore），不要入库。

### 10.1 官方 v2：下载原始多视角

兼容器在 `submodules/nersemble-data`（代码，不含数据）：

```bash
pip install -e submodules/nersemble-data
# 申请通过后，把 URL 写入 ~/.config/nersemble_data/.env：
# NERSEMBLE_DATA_URL = "..."
nersemble-data list
nersemble-data download /path/to/nersemble --participant 393 \
  --camera 222200037 --sequence EMO-1-shout+laugh --assets images calibration
```

布局：`<pid>/sequences/<seq>/images/cam_<serial>.mp4`、
`<pid>/calibration/camera_params.json`（`world_2_cam`，OpenCV 约定）；
另有 color calibration、metadata、背景图。`--assets` 可只取
`images calibration`。主数据无 FLAME tracking；`submodules/RealDenseFace/
preprocess_nersemble_v2.py` 可对 raw v2 做 16 路共享跟踪，输出
`flame_tracking/<seq>/tracking_results.npz`，但还要转换成
`datasets/<subject>/render_inputs.npz` + `images/`，转换器尚未入库
（计划在 `experiments/nersemble/`）。

### 10.2 GaussianAvatars 预处理数据（9 个 subject）

[GaussianAvatars 的下载说明](https://github.com/ShenhanQian/GaussianAvatars/blob/main/doc/download.md)
提供 9 个 subject 的**预处理 NeRSemble**：

- LRZ 直链或 OneDrive（OneDrive 需按 README 申请）；
- 解压到 `data/`；FLAME 2023 资产按他们的说明放到
  `flame_model/assets/flame/flame2023.pkl` 与 `FLAME_masks.pkl`；
- 训练目录名形如
  `data/UNION10_<subject>_EMO1234EXP234589_v16_DS2-0.5x_lmkSTAR_teethV3_SMOOTH_offsetS_whiteBg_maskBelowLine`；
- 这是 **多视角** 数据集（16 路），FLAME 参数含 `static_offset`，
  相机/网格组织与我们的单相机 `render_inputs.npz` 不同；要直接用于本仓库
  需要先做格式转换（计划 `experiments/nersemble/`）。它更适合复现
  GaussianAvatars 的多视角训练，不适合原样喂给当前单相机 fit。
- 当前 074 **不使用** 这个 `static_offset`：它把 `scalp_top` 顶点整体外推
  （中位约 29 mm、p95 约 46 mm）来包住头发，会同时改变后脑/头顶的静态形状；
  与 RDF 的 stock FLAME 头壳不同几何。当前重建方式见 10.5。

### 10.3 Mono FLAME Avatar Benchmark（当前单相机管线的首选入口）

[NeRSemble Benchmark](https://github.com/tobias-kirschstein/nersemble-benchmark)
额外提供 5 个 subject 的**单相机** FLAME tracking benchmark：

- participant：393/404/461/477/486；
- 训练相机固定 `222200037`；
- 18 个训练序列 + 4 个测试序列，约 144 MB 总计；训练/测试帧与
  `flame2023_tracking_v2`（含 shape/expression/rotation/jaw/eyes/neck/translation）
  均提供；图像 512×512，背景已去除；
- 申请同一个 NeRSemble 访问后，按 benchmark README 把
  `NERSEMBLE_BENCHMARK_URL` 写入 `~/.config/nersemble_benchmark/.env`，安装
  `pip install nersemble_benchmark` 后运行：

```bash
nersemble-benchmark-download /path/to/benchmark mono_flame_avatar
```

它与我们当前“单相机 + 逐帧 FLAME mesh/驱动参数”的管线最接近，且数据量小；
仍需把 benchmark 的 tracking/image 转成我们的 `datasets/<name>/` 格式
（同一套转换器目标，尚未入库）。

### 10.4 建议顺序

1. 先用 10.3 的 Mono FLAME Benchmark 跑通公开数据集头壳流程（最小改动）；
2. 若要做 GaussianAvatars 同口径的多视角/大角度对照，再用 10.2；
3. 10.1 的原始 v2 用于我们自己的跟踪/预处理实验，注意 16 路跟踪成本。


### 10.5 074 FREE 的单相机训练 + 16 相机测试集

本地把 074 FREE 拆成：

```text
datasets/074/                 训练：camera 8，全 timestep 0–350（351 帧）
datasets/074/test/            测试：16 台相机，各自全 0–350（每台 351 帧）
  manifest.json
  cam_00/  ...  cam_15/       每台是标准单相机数据集
```

- 这是“单目输入、看其他角度”的协议：训练只用 camera 8；测试集包含全部 16 台。
- camera 8 在训练和测试中都出现（且都是全 0–350），所以 `cam_08` 的数值会偏高，
  只作同相机对照；其余 15 台相机训练时未见，是做泛化对比的重点。
- 相机 8 是原 val 相机（最正脸）；074 的 15 个相机全在正面弧，**没有后脑视角**。
- 当前 074 用本地脚本 `tmp/rebuild_074_rdf.py` 从**原始 images 重建**：16 台
  相机的 RGB images 都送入 RDF 多视角跟踪（`tmp/rdf_track_074_multiview.py`，
  vitb，`GNFlameOptimizer.fit_sequence_mv`），得到一份 shared **stock FLAME**
  mesh/blend_weight；不使用 NeRSemble `flame_param` 的 shape/static_offset。
- 训练只用 camera 8；测试 16 台相机共享这份多视角 RDF mesh/blend_weight，
  各自 `K/w2v` 取自 `transforms.json`。图像 alpha 取自 source `fg_masks`，
  仅用于渲染/监督，不参与 RDF 跟踪。
- 旧的 `tmp/convert_nersemble074.py`、`tmp/convert_nersemble074_fulltest.py`
  使用 GaussianAvatars 预处理的 `static_offset`（头发包络壳），已不再用于当前
  074；它们只保留为历史参考。
- 图像保持原始 550×802；mask builder 已按 x/y 分别缩放 K（非方图修复）。

### 10.6 074 all-camera 单目训练集（上限实验）

`datasets/074_allcams/` 是特殊训练集，把 074 的 16 台相机都当单目数据：

```text
datasets/074_allcams/
├── images/                  # 16×351 = 5616 张，按 camera-major 顺序（硬链接）
├── render_inputs.npz        # 5616 帧；mesh/weight 共享；带 K_frames/w2c_frames
├── head_masks.npz / surface_masks.npz  # 5616 帧，按各帧相机生成
├── source.json              # 来源/排序/逐帧相机约定
└── test -> ../074/test      # 原有 16 相机测试，约 351 帧/相机
```

- 16 台相机在 074 上**共享完全相同的 mesh/blend_weight**（已逐帧核对），
  所以不需要重新 RDF 追踪；若换数据发现不一致，转换器会直接报错，要求先统一追踪。
- 训练时每帧用 `K_frames/w2c_frames` 的真实相机；不是把所有图像硬套 camera8。
- `test` 仍是原 16 相机测试。注意训练使用了全部相机/全部帧，因此这个试验的
  test 是**样本内**的多相机上限，不是泛化测试；与基线比较时请按这个口径解读。
- 生成脚本：本地 `tmp/build_074_allcams.py`（一次性；把各相机的 mask/图像/
  逐帧相机拼起来）。上限模型与基线对比见
  [`report/research/2026-12-17-allcams-monocular-upper-bound.md`](../report/research/2026-12-17-allcams-monocular-upper-bound.md)。
- 2026-12-20 按同一协议重建了本地 `datasets/074_allcams/`（5616 帧、16×351；
  `test -> ../074/test`）。`source.json` 的 `camera` 仍是“每帧真实
  `K_frames/w2c_frames`”，不是把所有帧硬套 camera 8；训练/测试相机口径与
  上面的上限实验一致。图像是硬链接，不额外复制 2.6 GB 像素。
