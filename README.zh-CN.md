**Language:** [English](README.md) | **简体中文**

# 叠加文字场景下基于 Qwen3.5-2B 的图像来源分类与纠错

**作者：** 纪宸镐

本仓库提供论文 *"Image Provenance Classification and Error Correction with Qwen3.5-2B in the Presence of Overlaid Text"* 的实验代码、结构化评估结果、脱敏划分清单、上游数据集本地重建与校验工具、论文图表复现脚本及已训练的 LoRA 适配器权重。

---

## 研究概览

当视觉语言模型被用作二元图像来源分类器（真实摄影照片 vs. AI 生成图像）时，模型会读取画面像素中的叠加文字。虚假来源声明（例如在真实照片上叠加 *"AI-generated"*，或在生成图像上叠加 *"real photograph"*）可能翻转模型的判别结果。

本研究基于 **Qwen3.5-2B**，围绕同一组固定底图构造严格配对的无叠加（clean）、纯色遮挡（`O`）、中性文字（`M`）、一致声明（`I`）与冲突声明（`H`）视图，系统评估以下四个研究问题：

1. **叠加文字脆弱性（RQ1）。** 将一致声明翻转为冲突声明后，`A0` 在 **4,500 个底图与格式配对中的 3,043 个**由正确转为错误。真实照片为 2,209/3,000（73.63%），SD1.4 图像为 834/1,500（55.60%）。在另一项对比中，将配对中性文字替换为冲突声明使真实照片误报率从 40.67% 升至 90.67%（+50.00 个百分点）。
2. **声明感知 LoRA 适配（RQ2）。** 将中性文字替换为冲突声明时，声明训练（`T`）的 BER 增幅小于中性文字训练（`N`）。两者增幅之差在主测试集的真实照片与 SD1.4 图像上为 **4.96 个百分点**，在 1,500 张新图上为 **5.23 个百分点**（95% CI [4.59, 5.86]）。在合并的未见 VQDM 与 Wukong 测试集上，该差值在单生成器和五生成器训练下分别为 6.19 和 10.77 个百分点（变化 **+4.58**）。单生成器模型未通过 VQDM 无叠加检验。在主要比较的 457 个 B-Free 场景上，该差值从 3.40 变为 0.81 个百分点（变化 **−2.59**）。经 ImageNet 校准的适配器将大部分 RAISE 真实照片判为生成图。
3. **线性读出与因果干预（RQ3）。** 在第 8 层可以线性解码图像来源与声明方向。对无叠加图像训练的适配器（`C`），冲突读出在留出格式上的平均 AUROC 在第 8 层为 0.6814，在第 16 层为 0.9336。对第 8 层声明方向和第 16 层冲突方向（±14σ 和 ±16σ）的预设干预在主要指标上均未产生可测得的原生得分偏移。替换受干预位置的整个隐藏态则改变了判别结果。
4. **无需重新训练来源判别模型的纠错方法（RQ4）**
   - **外部答案选择。** 在 1,500 张新图上（每张图六个声明视图，三个 `C` 种子），原生判别的 BER 为 **11.592%**。根据原生判别和第 8 层来源头各自的置信边距选择答案（`B`）时，BER 为 **8.525%**。加入声明读出（`BA`）后为 **8.533%**，再加入第 16 层冲突读出及其与声明读出的交互项（`full`）后为 **8.303%**。评分前预设的 BER 差值（`full − BA`）为 **−0.231 个百分点**（95% CI [−0.356, −0.108]）。描述性对比（`full − B`）的差值为 **−0.222 个百分点**（95% CI [−0.364, −0.075]）。
   - **文本抹除。** 在主测试真实照片与 SD1.4 图像的冲突声明视图上，未经处理的 `C` 的 BER 为 15.82%，`C` 配合 PP-OCRv5 与 Big-LaMa 修复（`E`）为 **2.89%**，`C` 配合均色填充（`E0`）为 4.38%，未经处理的 `T` 为 **6.21%**。全量修复耗时为原生判别的 4.1 倍（256 个输入的耗时中位数分别为 56.32 秒和 13.69 秒）。按 50% 预算修复冲突声明视图（每个 `C` 种子选取 2,250/4,500 个视图）时，按原生不确定度排序的 BER 为 **4.16%**，按冲突读出排序为 **12.54%**（后者减前者为 **+8.38 个百分点**，95% CI [7.41, 9.39]）。
   - **两轮提示（`P`）。** 在主测试集 128 张图像的 U2 冲突声明视图上，分别重新校准阈值后，`A0` 先描述再分类相对单轮分类的 BER 差值为 −3.91 个百分点（95% CI [−10.16, 2.34]）。

---

## 仓库结构

```text
.
├── README.md                        # 英文主说明文档
├── README.zh-CN.md                  # 简体中文说明文档
├── LICENSE
├── DATA_NOTICE.md
├── pyproject.toml
├── scripts/
│   ├── verify_results.py            # 核验论文 34 项核心指标及全部 10 份划分清单行数
│   └── prepare_datasets.py          # 从上游官方数据集本地重建并 SHA-256 校验 27,900 张 448×448 底图
├── figures/                         # 纯矢量示意图（图 1–2）与复现数据图（图 4–7）
├── src/
│   ├── core/                        # 模型封装、LoRA 训练、lexicon.json、评分、校准、E/E0/P、探针与 L8 干预
│   ├── overlay_rendering/           # 词表构建与确定性视图渲染器（F1/F2、U1/U2/U4、O/M/I/H）
│   ├── conflict_probe/              # 第 5.3 节：L8/L16 冲突探针（适配模型与 A0）
│   ├── conflict_intervention/       # 第 5.4 节：L16/L8 冲突方向干预（±14σ/±16σ、完整隐藏态替换）
│   ├── source_head/                 # 第 6.1 节：L8 与 L16 来源头（600/400 验证集划分）
│   ├── answer_selection/            # 第 6.2–6.3 节：5 折 OOF 路由规则、消融与新图冻结规则评估
│   ├── new_image_eval/              # 第 6.4 节：1,500 张新图上 C/T/N 验证性复测
│   ├── text_removal_and_prompting/  # 第 6.5–6.7 节：A0 的 E/E0/P 对照与 50% 选择性抹除及计时
│   ├── six_group_evaluation/        # 第 5.5 节：五生成器混合训练、六组对齐评估与 A0 无叠加基线
│   └── figures/
│       └── build_plots.py           # 直接依据 results/ 复现图 4、图 5、图 6 与图 7
└── results/
    ├── manifests/                   # 脱敏划分清单（表 1 与表 2）、subsets.json、neutral-mapping.json、release_assets.json
    ├── single_generator/            # 第 5.1–5.2 节、附录 C–E
    ├── readouts/                    # 第 5.3 节（表 4）
    ├── interventions/               # 第 5.4 节、附录 F（表 5、F1、F2）
    ├── six_group/                   # 第 5.5 节、附录 G（表 6、G1、G2）
    └── error_correction/            # 第 6.1–6.7 节（表 7–13、E2）及紧凑逐视图预测（.csv.gz）
```

> **图表收录说明：** `figures/` 收录全部纯矢量示意图（**图 1–2**）以及可由 `src/figures/build_plots.py` 复现的全部数据图表（**图 4–7**）。**图 3**（第 4.4 节 OCR / 均值填色视觉示例）与 **图 A1**（附录 A 叠加样式示例）包含第三方 ImageNet 真实照片和 SD1.4 生成图像，因此未在公开仓库中附带，请参阅论文正文查看对应示例图。

---

## 论文各章节、图表与代码/结果对应关系

| 论文章节 | 对应图表 | 代码目录 | 结果文件 |
|---|---|---|---|
| **第 3 章** 材料与数据划分 | 表 1–2、图 1、附录 A–B | `src/core/`、`src/overlay_rendering/`、`scripts/prepare_datasets.py` | `results/manifests/*.jsonl.gz`、`subsets.json`、`neutral-mapping.json` |
| **第 5.1 节** 未微调 `A0` 翻转 | 表 D1 | `src/core/a0_*.py`、`score_a0.py` | `results/single_generator/a0_exploratory_statistics.json`、`a0_exploratory_metrics.csv` |
| **第 5.2 节** 单源 `C/T/N` 对比 | 图 4、表 C1、E1 | `src/core/train.py`、`score.py`、`analysis.py` | `results/single_generator/behavior_results.json`、`diagnostic_statistics.json`、`main_per_view.csv` |
| **第 5.3 节** 线性读出 | 表 4 | `src/core/readout_*.py`、`src/conflict_probe/` | `results/readouts/answer_readout_statistics.json`、`readout_seed_statistics.json`、`conflict_probe_statistics.json`、`conflict_a0_statistics.json` |
| **第 5.4 节** 因果干预 | 图 2、表 5、F1、F2 | `src/core/causal_*.py`、`src/conflict_intervention/` | `results/interventions/l8_causal_statistics.json`、`l16_conflict_intervention_statistics.json` |
| **第 5.5 节** 六组对齐评估 | 图 5、表 6、G1、G2 | `src/six_group_evaluation/` | `results/six_group/ctn_alignment_statistics.json`、`a0_clean_baseline_statistics.json` |
| **第 6.1 节** 来源头 | 正文与表 8 | `src/source_head/` | `results/error_correction/source_head_l8_statistics.json`、`source_head_l16_statistics.json` |
| **第 6.2 节** OOF 选择与消融 | 表 7 | `src/answer_selection/oof_*.py` | `results/error_correction/oof_correction_statistics.json`、`oof_ablation_statistics.json`、`oof_*_views.csv.gz` |
| **第 6.3 节** 冻结规则（新图） | 表 8、图 6 | `src/answer_selection/new_image_routing/` | `results/error_correction/new_image_routing_statistics.json`、`new_image_routing_views.csv.gz` |
| **第 6.4 节** 验证性 `C/T/N` | 表 9、图 4b–c | `src/new_image_eval/` | `results/error_correction/new_image_ctn_statistics.json`、`new_image_ctn_views.csv.gz` |
| **第 6.5 与 6.7 节** 文本抹除与两轮 `P` | 表 10、12、E2 | `src/core/pipeline_e.py`、`pipeline_p.py`、`src/text_removal_and_prompting/a0_auxiliary/` | `results/error_correction/a0_auxiliary_statistics.json` |
| **第 6.6 节** 选择性抹除（50% 预算） | 表 11、图 7 | `src/text_removal_and_prompting/selective_removal/` | `results/error_correction/selective_removal_statistics.json`、`selective_removal_history.csv.gz` |

---

## 快速验证与图表复现

仅需 Python 3.12 及 `numpy`、`matplotlib`（无需 GPU，也无需下载基础模型）：

```bash
# 1. 核验论文 34 项核心指标（第 5.2、5.4、5.5、6.2–6.4 和 6.6 节；表 6、7、8、11、F2、G2）
#    及表 1 与表 2 全部 10 份划分清单的精确行数
python scripts/verify_results.py

# 2. 直接从 results/ 复现图 4、图 5、图 6 与图 7（.png、.svg、.pdf）到 figures/
python src/figures/build_plots.py
```

---

## 本地重建基础数据集（不重新分发第三方图像）

为遵守 ImageNet（经由 GenImage）与 RAISE（经由 B-Free）的上游版权与访问协议，本仓库及 Release **不**重新分发原始第三方底图（详见 `DATA_NOTICE.md`）。`results/manifests/*.jsonl.gz` 完整记录了表 1 与表 2 共 10 个划分、**33,900 行记录，按来源文件去重后共 27,900 张 448×448 底图**的脱敏清单与 SHA-256 校验摘要：

| 划分清单（`results/manifests/`） | 论文划分 | 样本行数 | 构成 |
|---|---|---:|---|
| `t1_train.jsonl.gz` | 表 1：单源适配训练集 | 10,000 | 5,000 张 ImageNet 真实照 + 5,000 张 SD1.4 |
| `t1_val.jsonl.gz` | 表 1：单源验证与探针拟合集 | 1,000 | 500 张真实照 + 500 张 SD1.4 |
| `t1_test.jsonl.gz` | 表 1：主测试集 | 2,500 | 1,000 张真实照 + 500 张 SD1.4 + 500 张 ADM + 500 张 BigGAN |
| `t1_supplementary_clean.jsonl.gz` | 表 1：补充无叠加测试集 | 4,000 | 2,000 张真实照 + 1,000 张 ADM + 1,000 张 BigGAN |
| `t1_intervention_holdout.jsonl.gz` | 表 1：干预留出集 | 600 | 300 张真实照 + 300 张 SD1.4 |
| `t1_new_image_set.jsonl.gz` | 表 1：验证性新图集 | 1,500 | 1,000 张真实照 + 500 张 SD1.4 |
| `t2_train_mix.jsonl.gz` | 表 2：五生成器混合训练集 | 10,000 | 与 `t1_train` 共用全部 5,000 张真实照片和 1,000 张 SD1.4 图像，另含 ADM、BigGAN、GLIDE 和 Midjourney 各 1,000 张。 |
| `t2_calibration_800.jsonl.gz` | 表 2：共享来源校准集 | 800 | 400 张真实照 + 400 张 SD1.4 |
| `t2_vqdm_wukong_2000.jsonl.gz` | 表 2：未见 GenImage 评估集 | 2,000 | 500 张真实照 + 500 张 VQDM；500 张真实照 + 500 张 Wukong |
| `t2_bfree_500_scenes.jsonl.gz` | 表 2：B-Free 外部评估集 | 1,500 | 500 张 RAISE 真实照 + 500 张 FLUX + 500 张 SD3.5（`historical_scene: false` 对应主比较的 457 个场景；`true` 对应其余 43 个场景） |

依照各自的使用条款取得 `nebula/GenImage-arrow` 重打包数据（版本 `3f4b9f921a673be09a93b335ed728cea0c6ecf33`）和 B-Free 压缩包后，运行下列命令。重建命令逐张校验来源文件的 SHA-256 和处理后的 PNG 摘要，通过后写盘。清单提供规范 RGB 摘要时可用它作回退校验。遇到缺失或摘要不符的行时，命令返回非零状态，此前通过校验的图像可能已经写盘。最后的 `verify` 命令复查已写入的文件。

```bash
python scripts/prepare_datasets.py prepare-genimage --arrow-dir /path/to/GenImage-arrow --out-dir data \
  && python scripts/prepare_datasets.py prepare-bfree    --bfree-dir /path/to/B-Free         --out-dir data \
  && python scripts/prepare_datasets.py verify           --data-root data
```

---

## GitHub Release 资产（`v1.0.0`）：18 份已训练 LoRA 适配器

论文评估的全部 **18 份自训练 LoRA 适配器权重**（总计约 1.21 GB；`SHA256SUMS.txt` 覆盖全部 18 份权重，并与仓库中的 `results/manifests/release_assets.json` 一致）均发布在 **GitHub Release `v1.0.0`**。所有适配器均挂载于冻结的 `Qwen/Qwen3.5-2B` 语言模块线性投影层（`rank=16`、`alpha=16`、`dropout=0.05`，批大小 8，共 1,250 步更新）。全部 6,696 个权重张量与论文评估所用检查点逐位一致，仅在发布前剔除了运行宿主机名、本机路径与设备 UUID 元数据。

- **单源适配（`C`、`T`、`N` × 随机种子 `20261111`、`20261112`、`20261113`）：**
  - `adapter-single-{C,T,N}-seed{20261111,20261112,20261113}.pt`
- **五生成器混合（`C-mix`、`T-mix`、`N-mix` × 随机种子 `20261111`、`20261112`、`20261113`）：**
  - `adapter-mix-{C,T,N}-seed{20261111,20261112,20261113}.pt`

下载并校验全部 18 份 LoRA 权重：

```bash
gh release download v1.0.0 -R bananasananab/Qwen35-Typographic-Provenance -D release_assets
cd release_assets && sha256sum -c SHA256SUMS.txt
```

---

## 运行模型训练与评估流程

运行 Qwen3.5-2B 推理或 LoRA 适配需要 CUDA GPU（原实验在单张 NVIDIA GeForce RTX 4080 SUPER / 32 GB 显存上完成），将官方 `Qwen/Qwen3.5-2B` 权重放在 `./models/Qwen3.5-2B`，将与 `src/core/lexicon.json` 校验一致的字体文件（`DejaVuSans.ttf`、`arial.ttf`、`consolab.ttf`、`msyh.ttc`）放在 `./fonts/`，并安装 **`transformers>=5.4.0`**（PyTorch 2.10.0+cu128、torchvision 0.25.0、Python 3.12.3）。

### 分阶段可复现范围说明

1. **本仓库离线直接可运行（仅需 CPU）：**
   - `scripts/verify_results.py`（核验 34 项核心指标与 10 份划分清单行数），
   - `src/figures/build_plots.py`（直接依据 `results/` 复现图 4–7），
   - `scripts/prepare_datasets.py`（从已下载至本地的上游文件重建并 SHA-256 校验全部 27,900 张底图至 `./data/`），
   - `src/six_group_evaluation/tn_mix_train/run.py stage-train --verify-manifest-only`（离线校验 `code-index.json`、`results/manifests/t2_train_mix.jsonl.gz` 及三组确定性训练调度）。
2. **就绪 `./models/Qwen3.5-2B`、`./fonts/` 与重建后的 `./data/` 后可直接运行：**
   - 单源包完整性校验、运行环境指纹采集、LoRA 训练与无叠加评分（`src/core/verify-package.py`、`src/core/fingerprint.py`、`src/core/train.py`、`src/core/score.py`，直接读取 `src/core/model-hashes.json`、`src/core/package-manifest.json` 及 `results/manifests/t1_{train,val}.jsonl.gz`，配合 `--data-root data`），
   - 五生成器混合训练输入暂存（`src/six_group_evaluation/tn_mix_train/run.py stage-train --data-root data`），
   - 第 8 层来源头的拟合与校准还需已提取的特征缓存及其清单（`src/source_head/fit-stage.py`，读取已提取的读出特征缓存；`--freeze-json` 为可选项）。
3. **需要中间文件和配置的多阶段实验**
   - 读出、干预、答案选择、新图评估、文本抹除及六组评估脚本使用前序步骤生成的中间文件。运行时请提供所需的本地配置和特征缓存。对于 `score_a0_clean.py`，`--plan` 选择对齐方案，`--deadline-hours` 设置运行时限。

所有主入口脚本均支持在仓库根目录执行 `--help` 查看参数说明：

```bash
# 单源 LoRA 训练与无叠加评分（第 3 章、第 5.2 节）
python src/core/train.py --help
python src/core/score.py --help

# 线性读出、L8 干预与冲突探针（第 5.3–5.4 节）
python src/core/readout_run.py --help
python src/core/causal_run.py --help
python src/conflict_probe/adapted/fit.py --help
python src/conflict_intervention/runner/main_runner.py --help

# 来源头、OOF 路由规则与验证性新图评估（第 6.1–6.4 节）
python src/source_head/fit-stage.py --help
python src/source_head/predict.py --help
python src/answer_selection/oof_correction.py --help
python src/answer_selection/new_image_routing/score.py --help
python src/new_image_eval/score.py --help

# 文本抹除（PP-OCRv5 + Big-LaMa / E0）与两轮提示 P（第 6.5–6.7 节）
python src/text_removal_and_prompting/a0_auxiliary/engine/score.py --help
python src/text_removal_and_prompting/selective_removal/erase-worker.py --help

# 五生成器混合暂存/训练、六组对齐评估与 A0 无叠加基线（第 5.5 节）
python src/six_group_evaluation/c_mix_train/run.py --help
python src/six_group_evaluation/tn_mix_train/run.py --help
python src/six_group_evaluation/tn_mix_train/run.py stage-train --verify-manifest-only
python src/six_group_evaluation/ctn_alignment/score.py --help
python src/six_group_evaluation/a0_clean_baseline/score_a0_clean.py --help
```

文本抹除（`E` / `E0`）在独立 Python 环境中调用 PaddleOCR 移动端 PP-OCRv5 与 Big-LaMa。本仓库代码采用 MIT 许可证（`LICENSE`）；第三方数据集与基础模型许可条款详见 `DATA_NOTICE.md`。
