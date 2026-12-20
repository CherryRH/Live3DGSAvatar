# 074 all-camera 单目训练集重建（2026-12-20）

## 结论

按 [`2026-12-17-allcams-monocular-upper-bound.md`](2026-12-17-allcams-monocular-upper-bound.md)
和 `docs/DATA.md` 10.6 的协议，重建了本地 `datasets/074_allcams/`。
**本任务没有重新训练**；训练由用户自行运行。

## 数据

- 训练：16 台相机 × 351 帧 = **5,616 帧**，camera-major。
- 每帧：真实 `K_frames` / `w2c_frames`（16 台相机 K 相同、w2c 不同）；
  `K`/`w2v` 保留 camera 8 作为非逐帧回退。
- 图像：`images/` 硬链接到 `datasets/074/test/cam_XX/images/`，不重复占像素空间。
- mask：`head_masks.npz` / `surface_masks.npz` 各 5,616 帧，全部重写了
  dataset fingerprint；每帧 mask 来自对应相机。
- 测试：`test -> ../074/test`，仍是 16 相机、每台 351 帧。
- 元数据：`source.json` 记录顺序、逐帧相机和 tracking 约定；`masks.json`
  记录 mask 文件、帧数。

**口径提醒**：旧协议是“所有相机各自作为单目帧，但每帧用该相机真实相机参数”，
不是把 16 台相机硬套 camera 8。将其他视角图像硬套 camera 8 会改变旧上限实验的
含义，也会让其与 `docs/DATA.md` 的记录不一致；当前重建保持原口径。

## 验证

重建后检查：

```text
images/                       5616 个
render_inputs.npz             mesh (5616,5083,3), blend_weight (5616,129)
                              K_frames (5616,3,3), w2c_frames (5616,4,4)
head_masks.npz / surface_masks.npz   各 5617 个键（5616 + fingerprint）
test symlink                  ../074/test
```

另用 `ManifestSource(split="all", preload=False, use_cache=False)` 实际取
`batch([0, 351, 5615])`：返回 3 个相机不同的 `w2c`，K 一致；证明逐帧相机
进入训练/验证 Batch，且图像/名字可以正确配对。

实现细节：一次性生成脚本 `tmp/build_074_allcams.py` 原先只接受
`00000` 形式的 `names`；当前 `datasets/074/test/cam_08` 是 `00000.png`，
其余相机是 `00000`，所以脚本兼容两种写法。重建输出统一写无后缀 frame name，
实际图像仍是 `.png`。
