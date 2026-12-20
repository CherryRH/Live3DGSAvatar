# Seedance 视频的 RDF 追踪验证

> **历史验证**：该验证使用的是旧的 `datasets/074` 背景；用户随后清掉旧
> 数据集/模型，当前 074 已按 images-only RDF 重建（见
> [`report/research/2026-12-19-074-rdf-images-only.md`](2026-12-19-074-rdf-images-only.md)）。

## 结论

**RDF 可以跟踪这段 193 帧的 360° 视频。** 使用 RDF 的 offline tracker
（`vits`，共享 identity）在**对齐到 074 frame 0 的 550×802 帧**上跑完整序列，
193/193 帧全部产出，没有丢帧。用 074 的原始 `K/w2v` 固定相机后，输出的是
**074 世界坐标下的逐帧 FLAME 顶点**；可视化里从正脸 → 右侧 → 背面 → 左侧
→ 正脸，网格都跟随头部。

但“能跟住”不等于“像素级精确”：

- 正脸段（frame 0–29）RDF 网格 5 点 landmark 与 InsightFace 的中位误差约
  **7.7 px**；frame 170–192 约 **8.2 px**。
- 侧脸段（30–59 / 60–79）约 **20.8 / 24.8 px**；背面 80–139 的数值被
  InsightFace 在头发上的误检污染（90–108 无脸），不能当作可靠指标。
- RDF 的网格是**只有皮肤/头颈的 FLAME**，不含头发和胡须体积；背面可视化里
  能看到网格在头发内部。
- RDF 在 074 相机下的 frame 0 网格与 074 原 fit/base 网格不一致：整体质心
  差约 **6.3 cm**（主要在深度），去质心后顶点距离中位约 **5.5 mm**。
  3D 深度/尺度在单目 RDF 里是弱约束；送入统一 fit 前需要决定是否对齐到
  074 的 identity/尺度，或者接受 RDF 的 identity。

因此：**RDF 跟踪这一关通过，可以作为逐帧伪GT的来源；但还不能直接把
RDF 网格无处理地塞进现有 fit。**

## 本次环境与输入

RDF 环境原本跑不起来；这次补齐了：

- `realdenseface` 环境里的 `flame_solver` 重新从 submodule 编译。CUDA 13
  下必须加 `-static-global-template-stub=false`，否则链接器会报
  `AssembleExpPoseRegJacobianCuda<50/100>` 未定义：

  ```bash
  NVCC_PREPEND_FLAGS='-static-global-template-stub=false' \
    conda run -n realdenseface pip install -e \
    ./submodules/RealDenseFace/cuda_extensions/flame_solver --no-build-isolation
  ```

- RDF 权重不在仓库里，从 Hugging Face 镜像取：
  `weights/realdenseface/vits.pth`、`weights/facebox/face_box.pth`、
  `weights/flame/flame_assets.npz`；`flame2023.pkl` 符号链接到
  `data/FLAME2023/flame2023.pkl`。权重不入库。
- 输入帧：用之前 video repair 的同一 2D similarity 把生成视频裁成 550×802，
  共 193 帧，放在 `tmp/rdf_video_frames/`。这个 2D 对齐只保证 frame 0 的
  位置；RDF 的逐帧跟踪补齐后续帧。

## 两次运行

| 运行 | 相机 | 结果 |
|---|---|---|
| `track_video_offline.py`（默认 RDF 相机） | 默认 `rot/pos`，优化 fov | fov 自动优化到 27.639°；193/193 帧 |
| 临时脚本用 074 相机 | 原 `K/w2v`，fov 固定 22.15° | 193/193 帧；输出在 074 世界坐标 |

074 相机这次才是后续要用的结果：

- 输入：`tmp/rdf_video_frames/`
- 输出：`tmp/rdf_074cam.npz`
  - `verts (193, 5023, 3)`：逐帧 FLAME 顶点
  - `x (193, 118)`：`[exp 100][pose 15][trans 3]`
  - `identity (300,)`、`K/w2v`、`image_names`
- 可视化：`tmp/rdf_074cam.mp4`
- 抽帧：[正脸/右侧/背面/左侧/左前](../../tmp/inspect/rdf_074cam_overlay_strip.jpg)

## 5 点误差（074 相机运行）

| 帧段 | 人脸帧数 | 中位误差 |
|---|---:|---:|
| 0–29 | 30 | 7.70 px |
| 30–59 | 30 | 20.79 px |
| 60–79 | 20 | 24.77 px |
| 80–139 | 26 | 35.13 px（含误检，不可靠） |
| 140–169 | 30 | 22.48 px |
| 170–192 | 23 | 8.24 px |

正脸误差与之前 base/head-turn 的正脸 landmark 误差量级相当，侧面/背面
明显优于“base 网格按猜测 yaw 转”的旧方案；但 RDF 的 shared identity
和生成的 AI 脸不是完全同一身份，侧面仍不是逐像素贴合。

## 对下一步的影响

1. **RDF 可以先跑完整段视频**，不需要逐帧人脸检测；它靠首帧 facebox
   和逐帧更新，193 帧能连续。背面没有可靠 face landmark，但视觉上网格
   仍跟随头部。
2. 下一步应当把 RDF 输出转成与 `datasets/074` 并列的逐帧伪GT序列，而不是
   继续用 `repair` 的 `frame00000 + yaw` 标签：
   - images：生成帧（带 alpha/head mask）
   - `render_inputs.npz`：`mesh`（RDF 5023 顶点，补本项目 60 颗牙）、
     `blend_weight`（`tracking/param_map.py` 已有 x→blend_weight 映射）、
     `K/w2v`、`names`
   - 每帧的 head/surface mask
3. **先处理 identity/尺度**：RDF 在 074 相机下的 frame 0 与 074 base 有
   约 6 cm 的深度差、去质心后约 5.5 mm 的顶点差。需要决定：
   - 用 RDF 自己的 identity（把视频作为一个独立 subject 序列），还是
   - 用 074 的 identity 约束 RDF，或对 RDF 序列做一个全局相似变换对齐到
     074 frame 0 后再融合。
4. 保留 `fit → repair` 和 SyncFix 纹理修复流程；视频伪GT以后只进入
   dataset/fit 的逐帧观测，不再作为 `repair` 的标签目录。当前
   `front/repair` 仍是之前 head-turn 视频伪GT实验版；旧的 SyncFix repair
   模型已在成功 `--force` 后删除，只有评测快照。

## 文件

- `tmp/rdf_track_074cam.py`：用 074 相机跑 RDF offline tracker 的临时脚本
- `tmp/rdf_074cam.npz`、`tmp/rdf_074cam.mp4`
- `tmp/rdf_video_offline.npz`、`tmp/rdf_video_offline.mp4`（默认相机对照）
- `tmp/inspect/rdf_074cam_overlay_strip.jpg`
- `tmp/rdf_video_frames/`（193 张对齐帧）
- `tmp/rdf_video_offline.log`、`tmp/rdf_track_074cam.log`
