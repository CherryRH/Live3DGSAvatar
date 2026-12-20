# Qwen-Image-Edit-2511 本地补全部署（2026-12-20）

## 1. 结果

在 4090 24GB 上部署了 Qwen-Image-Edit-2511：

- Transformer：[unsloth/Qwen-Image-Edit-2511-GGUF](https://huggingface.co/unsloth/Qwen-Image-Edit-2511-GGUF)
  的 **Q4_K_M**，12.84 GB，Apache 2.0。
- 文本编码器：[Qwen2.5-VL-7B-Instruct-bnb-4bit](https://huggingface.co/unsloth/Qwen2.5-VL-7B-Instruct-bnb-4bit)，
  6.9 GB，Apache 2.0。
- 官方 VAE / scheduler / tokenizer / processor 来自
  [Qwen/Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511)。
- 推理环境与训练环境分开：`~/.venvs/qwen-image`，diffusers 0.43 +
  transformers 5.22（qwen-serve 的 torch/transformers 作为基础）。
- 项目入口：`./qwen_inpaint.sh`；实现 `src/live3dgsavatar/inpaint/` + 薄命令
  `commands/qwen_inpaint.py`。

权重大小 19 GB；SHA256 校验通过：

```text
GGUF        07951f61941a81e236cbd4a9b6f250d49626b3ba518f260135bf2e01a87cf1c8
text enc.   a357c4a6a35954c373817bbe98da7829e9d931b9ee643991ff7a2504f531f05a
```

## 2. 显存与耗时

约 44 万像素（550×802）图像、20 步、`enable_model_cpu_offload` + VAE tiling：

| 模式 | mask | refs | 生成时间 | max allocated | max reserved | 进程 peak RSS | mask 外最大差 |
|---|---:|---:|---:|---:|---:|---:|---:|
| native | 有 | 0 | 99.7 s | 13.15 GiB | 14.43 GiB | 24.28 GiB | 0 |
| native（auto） | 有 | 2 | 93.5 s | 13.19 GiB | 14.49 GiB | 24.97 GiB | 0 |
| edit | 有 | 2 | 164.8 s | 13.85 GiB | 15.55 GiB | 24.97 GiB | 0 |
| edit（30 步） | 有 | 2 | 242.9 s | 13.85 GiB | 15.55 GiB | 24.97 GiB | 0 |

完整进程含约 28–34 s 模型加载；GPU 峰值约 **13–14 GiB 分配 / 14–16 GiB 预留**，
对 24GB 4090 不构成压力。代价是 CPU 峰值约 **25 GiB**，运行补全时不要同时跑
占内存的训练/评测。

## 3. 两种模式

- `native`：`QwenImageEditInpaintPipeline`，mask 进入 latent。无参考图用官方单图
  模板；有参考图时把 `[refs, target]` 一起送入 Qwen2.5-VL，计算多图 prompt
  embeddings 后交给同一个 native 管线。mask/去噪仍在原生 inpaint 域，参考图只
  作为视觉语义条件。
- `edit`：`QwenImageEditPlusPipeline`，官方多图编辑路径；mask 只用于输出端
  合成。当前不建议把它当补洞主路径。

`auto` 的优先级：有 mask → `native`（带或不带参考图）；无 mask、有参考图 →
`edit`。

`native + refs` 是本次额外的关键实现：diffusers 内置 native inpaint 管线只接受
单张 source；这里没有改上游文件，而是用 Plus 的多图模板预先编码 VLM prompt，
再把 embeddings 传给 native 管线。实测生成结果与 native 无参考基本一致，说明
mask/生成链路没有被参考图破坏；参考图实际影响较弱，因为本次 smoke 的 target
本身已经包含后脑（真正无观测区域的参考图收益仍需下一步 UV 实验验证）。

## 4. 发现与限制

1. **`edit` 路径会漂移**：20/30 步时把头发整体压黑；带 mask 合成后后脑出现
   明显暗区。外部原因可能是多图编辑管线在无 mask 条件下重绘整张图，低步数/量化
   下颜色不稳定。不要用 `edit` 输出当补洞结果。
2. **Transformers 5.x / Unsloth bnb 4bit 兼容性**：视觉塔在 5.x 叫
   `model.visual.*`，checkpoint 的 `llm_int8_skip_modules` 只有 `visual`，
   导致视觉塔被错误替换成无 quant_state 的 4-bit Linear，forward 抛
   `FP4 quantization state not initialized`。`inpaint/loader.py` 已在加载前补上
   `model.visual`（保留旧 `visual`）。
3. **原生 inpaint 参考图只进 VLM**，不进入 transformer 的额外参考 latent；
   多图 edit 才会拼接参考图 latent。当前用 native 优先是因为 mask 保真和颜色稳定
   更重要。
4.  smoke 使用的是 074 camera 0 真实帧 + 人工 mask，不是 fit 渲染的未观测区域；
   fit 相机、mask 投影和 UV 融合尚未验证。

## 5. 验证

- `python tests/run_tests.py tests/unit`：**613 passed, 2 skipped**。
- mask 外逐像素等于 source（`outside_max=0`）。
- 输出 JSON 记录 mode / references / prompt / steps / seed / peak VRAM / 耗时；
  命令支持 `--save-generated` 保存未合成的原生成图。
- 输出证据：
  - `tmp/inspect/qwen_smoke/native.png`（无参考）
  - `tmp/inspect/qwen_smoke/native_ref_auto.png`（2 参考，auto→native）
  - `tmp/inspect/qwen_smoke/edit.png`（2 参考，edit，用于发现漂移）
  - `tmp/inspect/qwen_smoke/compare.jpg`
  - 运行日志：`tmp/qwen_native.log`、`tmp/qwen_native_ref_auto.log`、
    `tmp/qwen_edit.log`、`tmp/qwen_edit30.log`
