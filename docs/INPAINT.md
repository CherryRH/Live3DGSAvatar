# Qwen-Image-Edit-2511 补全

## 1. 定位

`inpaint/` 是独立的**图像补全**工具：给定 fit 相机下的渲染图、未观测
mask 和身份参考图，生成缺失区域的外观。它不是 repair 阶段的伪 GT，不参与
`fit`/`repair` 训练路径，也不做视频生成。后续流程是把生成结果按已知 fit
相机投影到源 FLAME UV，只填未观测 texel。

## 2. 部署选择

当前部署在 `models/qwen-image-edit-2511/`（权重不入库），模型与量化：

| 组件 | 选择 | 磁盘 | 来源/许可证 |
|---|---|---:|---|
| Transformer | Qwen-Image-Edit-2511 **GGUF Q4_K_M** | 12.84 GB | [unsloth/Qwen-Image-Edit-2511-GGUF](https://huggingface.co/unsloth/Qwen-Image-Edit-2511-GGUF)，Apache 2.0 |
| 文本编码器 | Qwen2.5-VL-7B-Instruct **bnb-4bit** | 6.9 GB | [unsloth/Qwen2.5-VL-7B-Instruct-bnb-4bit](https://huggingface.co/unsloth/Qwen2.5-VL-7B-Instruct-bnb-4bit)，Apache 2.0 |
| VAE / scheduler / tokenizer / processor | 官方 Qwen-Image-Edit-2511 组件 | 约 0.25 GB | [Qwen/Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511)，Apache 2.0 |
| 推理库 | diffusers 0.43.0 + bitsandbytes + gguf | — | Apache 2.0 / MIT |

为什么选 Q4_K_M：官方 FP8 mixed 约 20.5 GB、Q8_0 约 22.3 GB，24 GB 卡只能
单组件上卡；Q2_K（7.7 GB）/Q3_K_M（9.9 GB）更小，但后脑、耳后和头发细节
对量化更敏感。Q4_K_M 是当前“身份细节”和“显存压力”的折中；文本编码器再压到
4-bit，总权重约 20 GB 磁盘。运行时用 `enable_model_cpu_offload()` 和 VAE
tiling，实际峰值显存见第 6 节实测。

## 3. 环境

训练环境 `live3dgs` **不安装**这些生成依赖；推理放在独立 venv。当前本机：

```text
解释器：/home/test/.venvs/qwen-image/bin/python
基础包：qwen-serve 的 torch 2.14 / transformers 5.22
```

重建方式：

```bash
/home/test/miniconda3/envs/qwen-serve/bin/python \
  -m venv --system-site-packages ~/.venvs/qwen-image
~/.venvs/qwen-image/bin/pip install -r requirements-inpaint.txt
```

换机器时若没有 `qwen-serve` 基础环境，先在目标环境装好 CUDA 版 torch 和
transformers，再执行 pip 安装；不要把 `live3dgs` 的 transformers 降级来迁就它。

## 4. 权重

目录：

```text
models/qwen-image-edit-2511/
├── official/                    # Qwen 官方小组件（VAE、config、tokenizer）
│   ├── model_index.json
│   ├── transformer/config.json
│   ├── scheduler/
│   ├── tokenizer/
│   ├── processor/
│   ├── vae/
│   └── text_encoder/config.json
├── transformer/
│   └── qwen-image-edit-2511-Q4_K_M.gguf
└── text_encoder/
    ├── model.safetensors        # Unsloth bnb-4bit
    ├── config.json
    ├── preprocessor_config.json
    └── generation_config.json
```

重新下载（`hf-mirror` 下建议禁用 xet；大文件单连接慢是网络侧问题）：

```bash
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1
HF=/home/test/miniconda3/envs/qwen-serve/bin/hf

$HF download Qwen/Qwen-Image-Edit-2511 --local-dir models/qwen-image-edit-2511/official \
  --include "model_index.json" --include "transformer/config.json" \
  --include "scheduler/*" --include "tokenizer/*" --include "processor/*" \
  --include "vae/*" --include "text_encoder/config.json" \
  --include "text_encoder/generation_config.json"

$HF download unsloth/Qwen-Image-Edit-2511-GGUF \
  qwen-image-edit-2511-Q4_K_M.gguf \
  --local-dir models/qwen-image-edit-2511/transformer

$HF download unsloth/Qwen2.5-VL-7B-Instruct-bnb-4bit \
  model.safetensors config.json preprocessor_config.json generation_config.json \
  --local-dir models/qwen-image-edit-2511/text_encoder
```

## 5. 用法

唯一入口是 `./qwen_inpaint.sh`：

```bash
# 原生 mask inpaint：单张 source + mask
./qwen_inpaint.sh \
  --source tmp/inspect/qwen_smoke/src_cam0.png \
  --mask tmp/inspect/qwen_smoke/mask_backhair.png \
  --out tmp/inspect/qwen_smoke/native.png

# 原生 mask inpaint + 身份参考图（推荐）：参考图只进 VLM 条件，mask 进 latent
./qwen_inpaint.sh \
  --source tmp/inspect/qwen_smoke/src_cam0.png \
  --mask tmp/inspect/qwen_smoke/mask_backhair.png \
  --reference tmp/inspect/qwen_smoke/ref_front_cam8.png \
  --reference tmp/inspect/qwen_smoke/ref_right_cam15.png \
  --mode native \
  --out tmp/inspect/qwen_smoke/native_ref.png

# 只有参考编辑、没有 mask（edit 管线，输出端不做 mask 合成）
./qwen_inpaint.sh \
  --source tmp/inspect/qwen_smoke/src_cam0.png \
  --reference tmp/inspect/qwen_smoke/ref_front_cam8.png \
  --mode edit \
  --out tmp/inspect/qwen_smoke/edit.png
```

`--mode`：

- `auto`（默认）：有 mask → `native`（参考图自动进入 VLM）；只有参考图、没有
  mask → `edit`。
- `native`：使用 `QwenImageEditInpaintPipeline`，mask 进入 latent 去噪。
  不带参考图时使用管线自带单图条件；带参考图时，把 `[refs, target]` 一起送进
  Qwen2.5-VL 得到多图 prompt embeddings，再交给同一个 native 管线。这样
  “强身份参考”和“原生 latent mask”可以同时成立。
- `edit`：使用 `QwenImageEditPlusPipeline`，把参考图按顺序放在 source 前；
  这是 2511 官方多图编辑路径。带 mask 时，生成后**只在 mask 内**取生成像素，
  mask 外逐像素保留 source（这也让“已观测区域不被改写”成为硬保证）。多参考时
  程序会在 prompt 前自动加“Picture N 是 target，前面是同一主体参考图”，
  写入输出 JSON 的 `prompt` 字段。

补洞默认走 `native`；`edit` 是 2511 官方多图编辑路径，适合没有 mask 的编辑，
不要把它当作 native inpaint 的替代。

输出默认同时写同目录 `<out stem>.json`，记录 mode、references、prompt、steps、
seed、峰值显存与耗时；`--save-generated` 可保存未合成的原生成图。

后续逐视角生成不必反复起进程：在 `~/.venvs/qwen-image/bin/python` 里
`QwenInpainter(settings, mode)` 加载一次，多次调用 `generate(InpaintRequest(...))`。
`InpaintResult` 同时返回合成图、原生成图和峰值显存，供 UV 融合阶段记录置信度/来源。

## 6. 验证记录

2026-12-20，用 074 camera 0 单帧（550×802）做部署烟雾测试，mask 覆盖后脑
头发；参考图为 camera 8 正脸和 camera 15 另一侧。全部 20 步 smoke：

| 模式 | mask | 参考图 | 生成耗时 | peak allocated | peak reserved | 进程 peak RSS | mask 外最大差 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `native` | 有 | 0 | 99.7 s | 13.15 GiB | 14.43 GiB | 24.28 GiB | 0 |
| `native`（auto 选中） | 有 | 2 | 93.5 s | 13.19 GiB | 14.49 GiB | 24.97 GiB | 0 |
| `edit` | 有 | 2 | 164.8 s | 13.85 GiB | 15.55 GiB | 24.97 GiB | 0 |
| `edit`（30 步对照） | 有 | 2 | 242.9 s | 13.85 GiB | 15.55 GiB | 24.97 GiB | 0 |

- 生成耗时不含进程启动和约 28–34 s 的模型加载；单次完整进程约 2–4.5 分钟。
- `native` 与 `native + refs` 输出在 mask 外逐像素等于 source（最大差 0）；
  `native + refs` 的参考图确实进入 VLM prompt（prompt_embeds 形状约 1838
  个 token），mask 仍走原生 latent inpaint。
- **`edit` 路径有稳定性问题**：20/30 步都把头发压黑；带 mask 合成后在后脑出现
  一块明显暗区。它的 mask 只在输出端合成，不是原生 latent mask；因此当前补洞
  默认用 `native`（即使带参考图），`edit` 仅作无 mask 的多图编辑入口。
- 文本编码器 4-bit 加载时，Transformers 5.22 的视觉塔是 `model.visual.*`，
  Unsloth 配置的 skip list 只有 `visual`；loader 显式加了 `model.visual`，
  否则视觉塔会被误换成 4-bit Linear 且缺少 quant_state。
- 权重 SHA256 校验通过：
  - GGUF：`07951f61941a81e236cbd4a9b6f250d49626b3ba518f260135bf2e01a87cf1c8`
  - 文本编码器：`a357c4a6a35954c373817bbe98da7829e9d931b9ee643991ff7a2504f531f05a`
- `python tests/run_tests.py tests/unit`：**613 passed, 2 skipped**。

未验证：fit 相机渲染 + UV 投影；目前 smoke 用的是真实相机图像和人工 mask，
不是最终 UV 融合流程。

## 7. 已知边界

- 输入/输出按 RGB 处理，源 RGBA 的 alpha 不保留；UV prior 只需要 RGB。
- `native` 的参考图是“多图 VLM 条件”，不是把参考图 latent 也拼进 transformer；
  mask 仍是原生 latent mask。`edit` 的 mask 是输出合成约束，不是 latent mask。
- 实测 `edit` 路径在 20/30 步时会把头发整体压黑；当前补洞默认用 `native`
  （原生 mask + 参考图条件），不要默认用 `edit` 输出长毛发。
- 大洞风险：用 `074/front` fit 在 camera yaw ±120° 做未观测高斯 mask 时，
  mask 约占头部 45–50%；`native` + 参考图在 20 步内会在 mask 里生成第二张脸，
  明确“不要生成脸”、去掉参考图或先把源 mask 填黑都未解决。小 mask（0°/±60°）
  则几乎不改变画面，本次也没有显示可见增益。当前不能直接当后脑生成器；
  多角度演示记录见
  [`report/research/2026-12-20-front-qwen-inpaint-demo.md`](../report/research/2026-12-20-front-qwen-inpaint-demo.md)。
- Transformers 5.x 把视觉塔命名为 `model.visual.*`，而 Unsloth checkpoint 的
  `llm_int8_skip_modules` 只有 `visual`；loader 会显式补 `model.visual`，
  否则视觉塔会被误换成 4-bit Linear 并在 forward 报 FP4 状态错误。
- 没有接入训练/评测，也不会自动调用；当前先作为独立服务验证。
- 不用于 repair 的直接 GT：生成图与 SyncFix 的一对一纹理烘焙/形变不是同一条
  数据链，后续只作为源 UV 的未观测区域颜色 prior。
