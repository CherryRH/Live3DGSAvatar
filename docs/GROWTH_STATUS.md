# 生长路线当前状态（2026-12-09）

## 1. 当前主线

当前验证通过的模型：`models/user1/growth_torso_rotbasis`（E24 复跑）。

配置：

- 头：`avatar` 原始 60,353 行完全冻结，head MLP 冻结；
- **无 neck residual**（`--residual-rows 0`）；
- 躯干：9,316 个 **detached root-follow** 行（2,343 表面 + 6,973 自适应种子）；
- 每帧颈根环 Kabsch 得到全局 `T_root`，root 组共享基础跟随；
- 独立 torso MLP：`pose 9D → 64 → 64 → K=20`，与 head MLP 分开；
- torso 基：`xyz_b` + `rotation_b` 可训；`scaling` / `color_b` 关闭；
- 肩部几何/尺度/旋转冻结，只训颜色/不透明度/torso 基；
- torso MLP 状态：`model.ply.torso.npz`；root 状态：`model.ply.follow.npz`。

训练命令：

```bash
bash train_growth.sh --subject user1 --init-work avatar \
  --work-name growth_torso_rotbasis --force --no-eval -- \
  --head-residual --residual-rows 0 --residual-top-quantile 1.0 \
  --residual-shoulder --residual-shoulder-adaptive \
  --residual-shoulder-stride 3 --residual-shoulder-max-rows 12000 \
  --residual-shoulder-opacity 0.7 \
  --residual-torso-mlp --residual-torso-input pose \
  --residual-torso-hidden 64 --residual-torso-depth 2 \
  --residual-torso-lr 0.001 --residual-torso-rotation-basis \
  --ring-step-mm 5 --ring-spacing-mm 5 --ring-margin-mm 4 --max-rings 72 \
  --patience 100 --seed 0
```

2026-12-09 实跑验证：3000 步，exit 0，best 1499；1000 帧 held-out：

| overall | head | collar | torso | SSIM | LPIPS |
|---:|---:|---:|---:|---:|---:|
| **22.99** | 31.83 | 15.04 | **20.50** | 0.746 | 0.079 |

3D：±45° coverage 0.997 / hole 0.003 / haze 0.029（E20 口径；E24 同 root 组）。

训练脚本的自动评测已统一走 `render_test.py`，不再调用独立 `eval_work.py`：

```bash
bash train_growth.sh --subject user1 --work-name growth_torso_rotbasis
# 自动输出：
# output/render_test/user1/growth_torso_rotbasis/
#   report.json
#   showcase.png             camera yaw
#   showcase_head_turn.png   head yaw（blend rot6d，非颈部蒙皮）
```

## 2. 关键实验结论

| 实验 | 结论 |
|---|---|
| E2/E3 冻结头 vs 放开头 | 冻结头保头；放开头是头绑定肩部，3D 不稳 |
| E6 头绑定残差 | 2D 好，但继承父行基+大行，侧视拉丝 |
| E11 基切断/基能量 | 能量能降，但 2D/LPIPS 不退；不是主因 |
| E12 硬 cap/scale 能量 | 硬 cap 碎片化；裸 scale 被 L1 用来盖肩 |
| E13 独立肩部 | 方向成立；共享 face TBN 仍不够 |
| E15 真 root follow | 基础跟随成立，但静态覆盖弱 |
| E16 自适应种子 | 覆盖上去，haze 0.112（固定深度反投影外溢） |
| E17 无 neck 静态 | 无大洞、3D 稳，但 torso 18.49（表达弱） |
| **E18 独立 torso MLP** | 同 9,316 种子：torso 18.49→20.00，LPIPS 0.104→0.079 |
| **E19 D+9 pose** | 22.64 / 20.07 / LPIPS 0.076；但 D+9 是重复喂头姿 |
| **E20 pose-only 9D 64×2** | **22.99 / 20.50 / SSIM 0.746**；证明 129 表情维是干扰 |
| E21 full 64×2 | 22.57 / 20.02；表情维拖累 |
| E22 blend 64×2 | 22.56 / 20.04；更差 |
| E23 开 scaling | LPIPS 0.066，但 tan p99 12.85mm/max 122mm，边缘糊；不保留 |
| E24 开 rotation_b | 23.00 / 20.51 / SSIM 0.748 / LPIPS 0.076；保留 |
| E25 开 color_b | 异色（SH p99 0.836/max 2.80）；不保留 |
| E26 局部边缘 densify+局部引力 | 22.98 / 20.48；rest z std 2.9→3.0cm，无收益 |

## 3. 当前限制

- **高频纹理不足**：9,316 行覆盖 torso，约每十几像素一个；固定 2.5mm；均匀加行饱和（9k→16k 只 +0.07dB）。
- **空间凝实度不足**：root rest z std≈2.9cm、range≈19cm；局部 kNN 引力无效，需要全局厚度/表面先验。
- **scale/color 不能裸开**：scale 被 L1 用来覆盖肩部；color_b 无约束会异色。
- head 31.83，比有 neck 低约 0.1；按用户决定 **neck seam 暂缓**。

## 4. 下一步

1. **误差驱动 patch densify**：渲染 E24 → 高误差 patch → 一次补 5k–10k 小行（颜色/alpha 从 patch 初始化），保持 scale 固定；
2. **全局软厚度约束**：对 root rest 拟合平滑 torso 表面/平面，对偏离行加软能量；不用局部 kNN 引力；
3. 暂不做：neck seam、color_b、裸 scale、均匀加行。

## 5. 代码状态

- 分支 `feature/avatar-reg`
- 当前提交 `bbe4bfc`（E26 局部 densify/gravity）
- 单测 597 passed, 8 skipped
- 主要文件：
  - `src/live3dgsavatar/core/avatar.py`：root follow / torso MLP / 基
  - `src/live3dgsavatar/growth/shoulder.py`：独立 seed / root 行
  - `src/live3dgsavatar/growth/pipeline.py`：E13–E26 入口
  - `src/live3dgsavatar/core/io/ply.py`：follow/torso sidecar
