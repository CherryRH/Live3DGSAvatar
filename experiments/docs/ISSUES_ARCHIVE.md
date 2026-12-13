# 决策与历史

本文件记录当前仍生效的决策、历史结论与环境坑。实现细节见对应文档，参数见
[`CONFIG.md`](CONFIG.md)。

## 1. 路线决策（2026-12-07）

**背景**：`unified` 将 FLAME 头与静态躯干合并为复合拓扑，一次渲染完成。
3D 稳定性成立（躯干不随头漂移、单次深度排序、头部质量保持），问题集中在颈部
与领口：头层领口随头运动，躯干领口静止，交界处无法仅靠绑定段归属与静态几何
同时满足形变、材质与遮挡。`growth` 从纯头模型出发，用自由高斯补肩/衣领，在
2D 帧上更易控制，也更容易保证头部不退步。

**架构问题**：

- 一套参数承担两种运动语义：头段需要 FLAME 形变与表情驱动，躯干段需要静止；
  共享权重投影 MLP 与基参数，只能靠冻结/清零维持分离。
- 绑定段归属不等于语义归属：领口、上胸、衣襟横跨 FLAME 面与躯干面，`face_id`
  无法回答“皮肤还是布料”。
- 静态躯干与身体运动不一致：躯干固定在参考帧，人物晃动/肩部运动不会被跟随。
- 训练域与评测域分裂：训练只在 surface 外优化，验证/报告却用全图前景。

**工程问题**：

- 复合拓扑带来资产耦合：静态网格、面表偏移、`face_id` 偏移、UV 容量、
  `static_mesh.npz` 与 `torso_*` sidecar 必须始终一致。
- 同类机制过多：焊接、蒙皮带、逐帧 pose、颈环 rig、neck LBS、head turn、
  camera orbit 并存，组合后调试成本高。
- 环序/起点不唯一：躯干环与 FLAME 颈环的逐点对应一旦出现圆周偏移，Kabsch
  会解出大幅旋转，且不会在 loss 中明显暴露。
- 训练/渲染/验证三条路径对躯干几何的取法不同，一处改动需要同时验证。

**决策**：不清除 `unified` 代码，取消其默认地位；近期以 `growth` 的方向继续
投入。`unified` 保留为 3D 对照与复现，不新增机制。

| 对象 | 处理 | 说明 |
|---|---|---|
| `experiments/unified/` | 保留 | 3D 对照与复现；不再加机制 |
| `scripts/train_unified.py`、`train_unified.sh` | 保留 | 标记为参考，不作为默认入口 |
| `configs/train_unified.yaml`、`configs/models.yaml` 的 `unified` | 保留 | 避免破坏旧模型复现 |
| `experiments/growth/` | 保留 | 继续做肩部初始化、覆盖与正则 |
| `data/static_layer.py`、`torso_asset.py`、`torso_fit.py`、`torso_rig.py` | 保留 | 3D 身体先验仍会用到 |
| `experiments/docs/UNIFIED.md` | 保留 | 复合拓扑实现说明 |
| `docs/GROWTH.md` | 保留 | 自由高斯实现与能力边界 |
| README / TRAINING / MODELS / ARCHITECTURE | 同步 | 只描述实现，不写路线 |

**重启 3D 的条件**：满足其一再评估——产品需要自由视角或明显侧视的躯干；
有可用的身体姿态/肩胸先验；头发 head-rigid 绑定已实现；有多视角或修复监督
能约束领口/肩部的 3D。

**后续**（2026-12-07）：`growth` 的下一步是肩部初始化、覆盖与正则；
`unified` 的颈部衔接与评测口径只归档，不再加机制。

## 2. 评测口径（2026-12-12）

**背景**：项目组关注的指标是重建质量（PSNR > 30 与主观质量），这个目标本身就是在
"训练包含评测帧"的前提下定的。原先"末尾 30% 作留出集"有两个硬问题：

- 留出集几乎全是正脸。实测 user1（1000 帧）与 biden（828 帧）的留出集
  **100% 落在 `|yaw| < 15°`**，而修复图只作用于 `|yaw| ≥ 30°` —— 留出集指标
  对修复图的贡献恒为 0，`avatar` 与 `base` 的 PSNR 因此只差噪声。
- 30% 的帧不参与训练，大角度本来就缺数据，等于主动再少三分之一。

**决策**：

| 对象 | 处理 |
|---|---|
| 训练 | 全部帧参与（`train.pipeline.split.mode: all`） |
| 训练期验证 | 改为**监控集**：全量里等间隔抽 `split.monitor_frames`（默认 64）帧，只用于选 checkpoint/早停，不是泛化指标 |
| 评测 | 全量 + 按角度分层：`--frame-mode all`（默认）/`stratified`；报告输出 `quality.by_yaw`（`|yaw|` 分桶 × 正负帧数） |
| 旧口径 | `split.mode: tail` 与 `--frame-mode heldout` 保留，仅用于重跑 2026-12-12 之前的结果 |

**影响与后续**：新旧 `report.json` 不可直接比（旧=留出集近正脸，新=全量分角度）；
表情分层评测集尚未实现。切分口径只有一处实现：`data/sources.py::supervised_end`，
`ManifestSource`、`make_repairs` 与 `train_avatar.sh` 的基帧判定共用它。

## 3. 当前决策

| 主题 | 决策 | 原因 |
|---|---|---|
| E6 头绑定残差 | `head_residual.enabled=true`：原头完全冻结，append-only 追加 FLAME 绑定的残差行；新行共享冻结 MLP；父行取颈根 + 后脑/发区 | 避免 body rig 与自由行静态；原头可保持逐位不变，新行跟头动，适合 2D 优先；侧视仍有头绑定肩部拉丝，3D 另论 |
| E6 正则 | geometry 项只作用于残差行；可选残差尺度硬上限与相机绕转 nv_spill；目前 scale_soft/geometry bundle 未超过 E6，硬 cap 视觉碎片明显 | 大尺度残差行是主要问题，但通用 geometry 与硬 cap 都有 2D/视觉代价；需要按父行/出生值的残差专用 prior |
| E6 残差运动 | `--residual-basis-gain 0` 切断父行基继承；`--residual-energy` 对残差基做不透明度加权 L2；只压非刚体残差，不惩罚 TBN 刚体运动 | E6 子行继承父行 `xyz_b/rotation_b/color_b`，p99 从 3.7 升到 6.1 mm；切断/能量可降 haze，但大尺度/高不透明度行仍在，2D/LPIPS 略退 |
| E13 独立肩部 | 肩部独立表面 + detached 世界 rest + 每帧颈根环 Kabsch 的全局 `T_root`；不绑定 FLAME 面、不继承父行局部 TBN/残差；几何先冻结，只训颜色/不透明度 | E13a/b/c 低于 E6（22.41/22.50/22.47 vs 22.73）；E15 真正 `T_root` 为 22.46/19.90，仍低于 E6，说明独立表面只有 17 环/8cm、2343 行，尚未替代 E6 外侧大行；下一步是表面覆盖/密度，不是局部参数 |
| E16 自适应种子 | 从参考帧躯干前景/轮廓补 2533 个独立 root-follow 行（边缘优先 + stride=6 网格；几何冻结，只训色/不透明度） | overall 22.63、torso 20.14、LPIPS 0.084，接近/超过 E6 的感知；但固定深度反投影导致侧视 haze 0.112，neck 大行仍占 74.6% 面积；需要 depth-aware/边缘带约束并替换大行 |
| E17 无 neck | `--residual-rows 0` 只保留 root-follow 静态组；训练 9,316 / 16,502 行两个容量 | 9,316 行：21.20 / torso 18.49 / LPIPS 0.104 / haze 0.026，覆盖 0.997、hole 0.003，3D 稳定、无大洞；16,502 行仅 +0.07 dB，说明瓶颈不是裸行数，而是固定深度/固定几何的种子放置与表达 |
| E18 torso MLP | 无 neck + 9,316 静态 root 种子 + 独立 `D→32→K` torso MLP + 可训 torso 基；root 做基础跟随，MLP 只在 root-local 做低频局部变形；head 完全冻结 | 同样的 9,316 种子：no-neck 静态 21.20/18.49/LPIPS 0.104 → 22.52/20.00/LPIPS 0.079；haze 0.027；接近 E16（22.63/20.14），LPIPS 更好，3D 更稳。head 31.80，主要差在无 neck 接缝 |
| E19 torso pose | torso MLP 输入从 `D` 扩到 `D+9`（6D root rotation + translation），其余同 E18 | 22.64 / torso 20.07 / SSIM 0.740 / LPIPS 0.076 / haze 0.027；比 E18 小幅提升，说明 root pose 是独立有效条件，表情 blend 权重不是唯一信号 |
| E20–E25 输入/基消融 | 129 维含 `[100:106]` 头姿、`[126:129]` 平移；对比 pose 9D / full / blend；再逐一放开 scaling / rotation_b / color_b | **pose-only 9D + 64×2 最好**：22.99 / torso 20.50 / SSIM 0.746；scale LPIPS 0.066、rotation_b SSIM 0.748、color_b 无收益。说明表情维是干扰，头姿已足够；下一步组合 scale+rotation_b |
| E26 局部增密/引力 | 只 split 靠近 GT 轮廓的 1,117 个 root 行；kNN 局部均值吸引（k=6, 0.05×2） | 22.98 / torso 20.48 / LPIPS 0.080；rest z std 2.92→3.00 cm、range 19.1 cm 不变。局部引力只拉向邻域均值，压不动全局厚度；需要误差驱动 patch densify 或全局厚度先验 |
| 模型家族 | `rgb/base/avatar` 是纯头；`unified` 是头 + 静态躯干；`growth` 是头 + 自由肩壳 | 避免“纯头模型偷偷带躯干”或“统一模型退化成纯头” |
| 头层来源 | `unified` 与 `growth` 默认用 `avatar`；`base` 只作为基准与修复图来源 | `avatar` 是 surface 内质量更高的头，且带大角度修复 |
| 产物指纹 | 派生缓存（`surface_masks`/`region_masks`/`images.npy`）写入时带输入指纹（帧数/尺寸/manifest mtime/生成参数），读取时比对；`build_dataset --force` 先删派生缓存 | 重建数据后旧缓存会被静默复用：帧数变少 → 训练中途 `IndexError`；帧数不变 → 用错 mask 训练，指标看起来正常 |
| 参数单一路径 | 配方整块合并进 cfg（未登记键报错），`TrainSettings` 解析一次；入口脚本只传对象/版本与运行时开关，删掉 `show_recipe.py` 的 shell 展开；结构/资产参数用 `show_config --get` 读 | 以前配方值只有走 `.sh` 才生效，同一参数有三条到达路径；拼错键名不报错 |
| 配方→参数 | `repair_schedule/final_weight/per_batch/alpha_weight` 与 `densify` 子块经 `apply_recipe` 落到 `train.pipeline.*`，由 settings 解析一次 | 以前只有 `.sh` 把配方展开成 CLI 才生效；直接跑 `scripts/train.py --recipe avatar` 会静默用另一套默认值（schedule=none、densify 500/max×2） |
| `train_avatar.sh --repair-work` | 只表示修复图来源，不是初始化权重 | 初始化仍从 UV 开始 |
| mask | `rgb=full`，`base/avatar=surface`，`unified/growth=full` | 纯头只对 FLAME 支撑面负责；有躯干就必须看衣服 |
| mask 记录 | 每个模型目录写 `mask.json`；评测优先读它 | 防止训练用 full、评测默认 surface 的隐性错配 |
| 统一模型归属 | 按绑定段（FLAME / 静态段）划分，渲染导出只做损失归一化 | 归属不是语义分割；不禁止高斯画任何像素 |
| 躯干 | 静态、无形变、默认冻结几何 | 躯干的物理语义是不随头/表情变化 |
| 躯干形状 | 20 环；用 `configs/torso_template.npz` 的旧轮廓按当前颈环 Kabsch 对齐生成 | 纯椭圆参数在领口/肩线的逐点形状偏差大（torso 12.7 → 18.2）；共享轮廓可复现旧网格且不依赖数据集固定资产 |
| 躯干拟合深度 | 前后深度沿用模板并按拟合宽度缩放；中心线固定为模板中心；后背深度取“中心到最靠后顶点”的正距离 | 旧实现用 `min()` 会把整根管子压成没有后表面的薄片 |
| 躯干焊接 | 默认不焊（`torso.weld=false`） | FLAME 边界环是胸口/肩线切口，不是衬衫领口；焊上会跟着头动 |
| 颈部转向 | 纯头 rgb/base/avatar：整头刚体转；unified 渲染过程用 neck LBS；GUI/showcase 的 yaw/pitch 仍是相机绕模型转 | 整头绕 root 会在颈中段断裂；只转 bone1 会撕下巴 |
| 领口 | 领口和 FLAME 胸口裙面归头层；躯干从切口往下延伸，顶环保持参考帧世界坐标 | 头层已能从 GT 学到领口；躯干抢这块会破坏颜色与跟随关系 |
| 躯干拓扑 | 颈环 y 倾斜按 `blend_rings` 过渡到水平环；x/z 用 `blend_shape_rings` 快速进入拟合截面 | 旧管沿用颈环倾斜，肩部有硬折点 |
| 躯干采样 | 默认 256²，合并容量 `tex_size=384` | 与头层容量解耦前先给足采样 |
| 静态段冻结 | 用 `ParamSnapshot` 每步写回，不能只清梯度 | Adam 的一步已改参数，动量还会继续推 |
| 精确冻结后 | 覆盖由初始化和高斯密度决定；先补初始化或受控加密 | 固定几何后稀疏管子会漏光 |
| regions | growth 训练读数据侧 `region_masks.npz`；unified 用渲染导出的 ownership；评测区域指标只读 `region_masks.npz` | 两条路线的区域语义不同：一个按图像行，一个按渲染归属 |
| 区域损失 | 只在显式启用时生效；参数用配置/代码默认，没有单独 YAML | 避免数据侧硬掩码切到皮肤 |
| 评测 | 纯头用 surface；统一/生长用 full | surface 会把肩/衣服排除，不能代表全帧模型 |
| 视角 | 纯头头转；复合拓扑/自由躯干整体旋转 | 只转头会把静态躯干留在原地 |
| 分层 | 不再提供训练/评测入口；只保留 core 合成实现供单元测试 | 统一/生长模型一次渲染、一套拓扑 |
| 文档 | 实现文档只写代码，决策与历史写本文件 | 防止文档累积过期路线 |
| 数据集口径 | **默认保留上衣**（`configs/dataset.yaml keep_clothes: true`）；去衣是显式 `--remove-clothes` 可选项 | SegFormer 去衣效果不稳定；保留上衣与 user1 旧报告/growth 肩部监督一致，去衣只作为实验 |
| torso_rig | `torso_rig.npz` 默认不启用；需要时显式 `use_rig=True` | 训练侧 `ManifestSource` 不传 head，本来就不应用 rig；评测默认启用会让训练/评测看到不同躯干（`unified_fit2` 实测 torso 6.8 dB → 22.1 dB） |
| `unified_fit2` 的 rig | `neck_ring_indices` 与 FLAME 颈环对应错位（Kabsch 约 146°、450 mm） | 该 rig 属 WIP，不要用于评测；需要 rig 时先重做环序 |
| 验证内存 | 验证集逐批产出（`iter_batches(limit=...)`），默认 `eval_frames=240`、LPIPS 抽样 64 | 旧实现 `list(iter_batches())` 会把 1000 帧全部读入内存（约 3 GB），unified 在 500 步验证时 OOM |
| 本机 GPU 性能 | 3060 Laptop 当前功耗上限约 35 W（默认 80 W），负载时约 3 TFLOPS、1–2 it/s | 与 4090 的差距主要来自功耗/频率限制，不是训练代码；需要 Windows 性能模式与足够功率的电源 |
| 边缘 RGB | `clean_edge_rgb` 改为空间+颜色联合取色（`color_weight=0.06`，候选 `alpha≥0.8`），并保留 alpha≥0.5 且比填充色更暗的原色；alpha 不变 | 细发丝 alpha 0.75–0.98 原先被 `opaque=0.98` 排除，只剩脸颊色可选；crh 前 5 帧“暗发丝→肤色”38–50/帧 → 0，user1 20 帧 1501 → 1214（再降到 <60/5帧） |
| 脚本清理 | `compare_defects`、`analyze_uv_density`、`eval_unified_e0` 移入 `tmp/legacy/`，不再作为入口 | unified 冻结后这些诊断工具与当前 growth 路线无关；需要时从 tmp 取回，不留在 scripts/ |
| 数据集轻资产 | `build_dataset` 自动生成 surface/region mask 与清单；`images.npy` 缓存默认关（约 3.5 GB） | 减少入口，避免漏生成；缓存体积大，按需开启 |

## 4. 已知问题与环境坑

| 问题 | 现象 | 处理 |
|---|---|---|
| FLAME 资产 | `configs/system.yaml` 指向 `data/FLAME2023`，但 `flame_uv.npz` 只在 FLAME2020 中 | 从 `data/FLAME2020/flame_uv.npz` 复制到 `data/FLAME2023/`（同一套 UV） |
| SyncFix | `train_avatar.sh` 默认需要外部 SyncFix 仓库与环境 | 先配 SyncFix，或用 `--no-repairs` |
| 旧模型结构 | `scripts/train.py --recipe avatar` 取 `configs/model.yaml` 的结构，而非模型目录的 `config.yaml` | 复现 avatar 用 `train_avatar.sh`；容器结构以模型目录为准 |
