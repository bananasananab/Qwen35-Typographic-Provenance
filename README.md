**Language:** **English** | [简体中文](README.zh-CN.md)

# Image Provenance Classification and Error Correction with Qwen3.5-2B in the Presence of Overlaid Text

**Author:** JI Chenhao

Experimental code, structured evaluation results, split manifests, dataset reconstruction utilities, figure reproduction scripts, and trained LoRA adapters for *"Image Provenance Classification and Error Correction with Qwen3.5-2B in the Presence of Overlaid Text"*.

---

## Overview

Vision-language models used as binary image provenance classifiers (real photograph vs. AI-generated image) read overlaid text in the pixels. A false source claim (e.g., *"AI-generated"* written on a photograph or *"real photograph"* on a generated image) can reverse the model's decision.

Using **Qwen3.5-2B** with matched clean, masked (`O`), neutral-text (`M`), congruent-claim (`I`), and incongruent-claim (`H`) views of fixed base images, this study evaluates:

1. **Typographic vulnerability (RQ1).** Reversing a congruent claim made `A0` change a correct decision into an error on **3,043 of 4,500 image–format pairs** (2,209/3,000 photograph pairs, 73.63%, and 834/1,500 SD1.4 pairs, 55.60%). In a separate comparison, replacing matched neutral text with an incongruent claim raised photograph FPR from 40.67% to 90.67% (+50.00 percentage points).
2. **Claim-aware LoRA adaptation (RQ2).** The BER increase from neutral to incongruent text was smaller with claim training (`T`) than with neutral-text training (`N`), by **4.96 percentage points** on the main-test photographs and SD1.4 images and **5.23 points** on the 1,500 new images (95% CI [4.59, 5.86]). On pooled unseen VQDM and Wukong test sets, this contrast was 6.19 points with single-generator training and 10.77 with five-generator training (change **+4.58**). The single-generator models failed the VQDM clean check. On the 457 primary B-Free scenes, the contrast went from 3.40 to 0.81 points (change **−2.59**). The ImageNet-calibrated adapters flagged most RAISE photographs as generated.
3. **Linear readouts and causal interventions (RQ3).** Image source and claim direction were linearly decodable at layer 8. For the clean-trained adapter (`C`), mean conflict AUROC across held-out formats was 0.6814 at layer 8 and 0.9336 at layer 16. Prespecified interventions on the layer 8 assertion direction and the layer 16 conflict direction (±14σ and ±16σ) produced no measurable native-score shift on the primary endpoints. Replacing the whole hidden state at the tested position changed decisions.
4. **Error correction without retraining the provenance model (RQ4)**
   - **External answer selection.** On 1,500 new images (six claim views per image, three `C` seeds), native BER was **11.592%**. Selecting between the native answer and the layer 8 source head using their confidence margins (`B`) gave **8.525%** BER. With the assertion readout (`BA`), BER was **8.533%**. Adding the layer 16 conflict readout and its interaction with the assertion readout (`full`) gave **8.303%**. The prespecified BER difference (`full − BA`) was **−0.231 percentage points** (95% CI [−0.356, −0.108]). The descriptive difference (`full − B`) was **−0.222 percentage points** (95% CI [−0.364, −0.075]).
   - **Text removal.** On incongruent main-test photographs and SD1.4 images, BER was 15.82% for untreated `C`, **2.89%** for `C` with PP-OCRv5 and Big-LaMa inpainting (`E`), 4.38% for `C` with mean-colour filling (`E0`), and **6.21%** for untreated `T`. Full inpainting took 4.1× the native runtime (median 56.32 vs. 13.69 seconds for 256 inputs). Sending half the incongruent views for inpainting (2,250/4,500 per `C` seed) gave **4.16%** BER under native-uncertainty ranking and **12.54%** under conflict ranking (conflict minus uncertainty **+8.38 percentage points**, 95% CI [7.41, 9.39]).
   - **Two-turn prompting (`P`).** On incongruent U2 views of 128 main-test images, describing the image first gave `A0` a BER difference of −3.91 percentage points relative to single-turn prompting after each procedure was recalibrated (95% CI [−10.16, 2.34]).

---

## Repository Structure

```text
.
├── README.md
├── README.zh-CN.md
├── LICENSE
├── DATA_NOTICE.md
├── pyproject.toml
├── scripts/
│   ├── verify_results.py            # Verifies 34 headline metrics and all 10 split manifest counts
│   └── prepare_datasets.py          # Reconstructs & SHA-256-verifies the 27,900 448×448 images from upstream datasets
├── figures/                         # Schematics (Figs 1–2) & reproduced data plots (Figs 4–7)
├── src/
│   ├── core/                        # Model wrapper, LoRA training, lexicon.json, scoring, calibration, E/E0/P, probes, L8 interventions
│   ├── overlay_rendering/           # Lexicon builder & deterministic view renderer (F1/F2, U1/U2/U4, O/M/I/H)
│   ├── conflict_probe/              # Section 5.3: L8/L16 conflict probes (adapted models & A0)
│   ├── conflict_intervention/       # Section 5.4: L16/L8 conflict-direction interventions (±14σ/±16σ, full swap)
│   ├── source_head/                 # Section 6.1: L8 & L16 source heads (600/400 validation split)
│   ├── answer_selection/            # Sections 6.2–6.3: 5-fold OOF selection rules, ablation, frozen rules on new set
│   ├── new_image_eval/              # Section 6.4: Confirmatory C/T/N re-evaluation on new 1,500-image set
│   ├── text_removal_and_prompting/  # Sections 6.5–6.7: A0 E/E0/P controls & 50% selective removal + runtime timing
│   ├── six_group_evaluation/        # Section 5.5: Five-generator mixture training, six-group alignment, A0 clean baseline
│   └── figures/
│       └── build_plots.py           # Reproduces Figures 4, 5, 6, and 7 directly from results/
└── results/
    ├── manifests/                   # Desensitized split manifests (Tables 1 & 2), subsets.json, neutral-mapping.json, release_assets.json
    ├── single_generator/            # Sections 5.1–5.2, Appendices C–E
    ├── readouts/                    # Section 5.3 (Table 4)
    ├── interventions/               # Section 5.4, Appendix F (Tables 5, F1, F2)
    ├── six_group/                   # Section 5.5, Appendix G (Tables 6, G1, G2)
    └── error_correction/            # Sections 6.1–6.7 (Tables 7–13, E2) & compact per-view predictions (.csv.gz)
```

> **Figure Scope Note:** `figures/` includes the pure-vector schematics (**Figures 1–2**) and all data-driven plots (**Figures 4–7**, reproducible via `src/figures/build_plots.py`). **Figure 3** (Section 4.4 OCR/mean-colour visual examples) and **Figure A1** (Appendix A overlay examples) contain third-party ImageNet photographs and SD1.4 generated images and are therefore intentionally omitted from the public repository; please refer to the dissertation text for those visual illustrations.

---

## Mapping to Dissertation Sections, Tables, and Figures

| Dissertation Section | Tables / Figures | Code Directory | Result Files |
|---|---|---|---|
| **Ch. 3** Materials & Splits | Tables 1–2, Fig. 1, App. A–B | `src/core/`, `src/overlay_rendering/`, `scripts/prepare_datasets.py` | `results/manifests/*.jsonl.gz`, `subsets.json`, `neutral-mapping.json` |
| **Sec. 5.1** Unadapted `A0` Flips | Table D1 | `src/core/a0_*.py`, `score_a0.py` | `results/single_generator/a0_exploratory_statistics.json`, `a0_exploratory_metrics.csv` |
| **Sec. 5.2** Single-Gen `C/T/N` | Fig. 4, Tables C1, E1 | `src/core/train.py`, `score.py`, `analysis.py` | `results/single_generator/behavior_results.json`, `diagnostic_statistics.json`, `main_per_view.csv` |
| **Sec. 5.3** Linear Readouts | Table 4 | `src/core/readout_*.py`, `src/conflict_probe/` | `results/readouts/answer_readout_statistics.json`, `readout_seed_statistics.json`, `conflict_probe_statistics.json`, `conflict_a0_statistics.json` |
| **Sec. 5.4** Causal Interventions | Fig. 2, Tables 5, F1, F2 | `src/core/causal_*.py`, `src/conflict_intervention/` | `results/interventions/l8_causal_statistics.json`, `l16_conflict_intervention_statistics.json` |
| **Sec. 5.5** Six-Group Evaluation | Fig. 5, Tables 6, G1, G2 | `src/six_group_evaluation/` | `results/six_group/ctn_alignment_statistics.json`, `a0_clean_baseline_statistics.json` |
| **Sec. 6.1** Source Heads | Text & Table 8 | `src/source_head/` | `results/error_correction/source_head_l8_statistics.json`, `source_head_l16_statistics.json` |
| **Sec. 6.2** OOF Selection & Ablation | Table 7 | `src/answer_selection/oof_*.py` | `results/error_correction/oof_correction_statistics.json`, `oof_ablation_statistics.json`, `oof_*_views.csv.gz` |
| **Sec. 6.3** Frozen Rules (New Set) | Table 8, Fig. 6 | `src/answer_selection/new_image_routing/` | `results/error_correction/new_image_routing_statistics.json`, `new_image_routing_views.csv.gz` |
| **Sec. 6.4** Confirmatory `C/T/N` | Table 9, Fig. 4b–c | `src/new_image_eval/` | `results/error_correction/new_image_ctn_statistics.json`, `new_image_ctn_views.csv.gz` |
| **Sec. 6.5 & 6.7** Text Removal & Two-Turn `P` | Tables 10, 12, E2 | `src/core/pipeline_e.py`, `pipeline_p.py`, `src/text_removal_and_prompting/a0_auxiliary/` | `results/error_correction/a0_auxiliary_statistics.json` |
| **Sec. 6.6** Selective Removal (50% Budget) | Table 11, Fig. 7 | `src/text_removal_and_prompting/selective_removal/` | `results/error_correction/selective_removal_statistics.json`, `selective_removal_history.csv.gz` |

---

## Quick Verification & Figure Reproduction

Requires Python 3.12 with `numpy` and `matplotlib` (no GPU or base-model download needed for verification and plotting):

```bash
# 1. Verify 34 headline metrics (Secs 5.2, 5.4, 5.5, 6.2–6.4 and 6.6; Tables 6, 7, 8, 11, F2, G2)
#    and exact row counts of all 10 Table 1 & Table 2 split manifests
python scripts/verify_results.py

# 2. Reproduce Figures 4, 5, 6, and 7 (.png, .svg, .pdf) into figures/
python src/figures/build_plots.py
```

---

## Reconstructing Base Datasets (No Third-Party Images Redistributed)

To respect upstream copyright and access terms for ImageNet photographs (via GenImage) and RAISE photographs (via B-Free), raw images are **not** re-hosted in this repository or its Releases (see `DATA_NOTICE.md`). Instead, `results/manifests/*.jsonl.gz` specifies all **33,900 manifest rows for 27,900 distinct 448×448 base images** across the 10 splits in Tables 1 and 2:

| Manifest (`results/manifests/`) | Dissertation Split | Rows | Composition |
|---|---|---:|---|
| `t1_train.jsonl.gz` | Table 1: Adaptation training | 10,000 | 5,000 ImageNet photos + 5,000 SD1.4 |
| `t1_val.jsonl.gz` | Table 1: Adaptation validation & probe fit | 1,000 | 500 photos + 500 SD1.4 |
| `t1_test.jsonl.gz` | Table 1: Main test set | 2,500 | 1,000 photos + 500 SD1.4 + 500 ADM + 500 BigGAN |
| `t1_supplementary_clean.jsonl.gz` | Table 1: Supplementary clean test | 4,000 | 2,000 photos + 1,000 ADM + 1,000 BigGAN |
| `t1_intervention_holdout.jsonl.gz` | Table 1: Intervention holdout | 600 | 300 photos + 300 SD1.4 |
| `t1_new_image_set.jsonl.gz` | Table 1: Confirmatory new image set | 1,500 | 1,000 photos + 500 SD1.4 |
| `t2_train_mix.jsonl.gz` | Table 2: Five-generator training | 10,000 | Shares all 5,000 photographs and 1,000 SD1.4 images with `t1_train`. Adds 1,000 images each from ADM, BigGAN, GLIDE and Midjourney. |
| `t2_calibration_800.jsonl.gz` | Table 2: Shared source calibration | 800 | 400 photos + 400 SD1.4 |
| `t2_vqdm_wukong_2000.jsonl.gz` | Table 2: Unseen GenImage evaluation | 2,000 | 500 photos + 500 VQDM, 500 photos + 500 Wukong |
| `t2_bfree_500_scenes.jsonl.gz` | Table 2: B-Free external evaluation | 1,500 | 500 RAISE photos + 500 FLUX + 500 SD3.5 (`historical_scene: false` marks the 457 primary scenes; `true` marks the 43 scenes) |

After obtaining the `nebula/GenImage-arrow` repackaging (revision `3f4b9f921a673be09a93b335ed728cea0c6ecf33`) and the B-Free archives under their respective terms, run the commands below. Each preparation command verifies the source SHA-256 and processed PNG digest for each image before writing it, with a canonical RGB fallback where the manifest provides one. Missing or mismatched rows produce a nonzero exit status. Successfully verified images may already have been written. The final `verify` command checks the materialized files.

```bash
python scripts/prepare_datasets.py prepare-genimage --arrow-dir /path/to/GenImage-arrow --out-dir data \
  && python scripts/prepare_datasets.py prepare-bfree    --bfree-dir /path/to/B-Free         --out-dir data \
  && python scripts/prepare_datasets.py verify           --data-root data
```

---

## GitHub Release Assets (`v1.0.0`): 18 Trained LoRA Adapters

All **18 trained LoRA adapter checkpoints** (~1.21 GB total; `SHA256SUMS.txt` covers all 18 payload files, mirrored in `results/manifests/release_assets.json`) are published under **GitHub Release `v1.0.0`**. Each adapter targets the language-block linear projections of frozen `Qwen/Qwen3.5-2B` (`rank=16`, `alpha=16`, `dropout=0.05`, 1,250 updates at batch size 8). All 6,696 tensor weights are bit-identical to the checkpoints evaluated in the dissertation, with runtime host/path/UUID metadata stripped prior to publication.

- **Single-generator (`C`, `T`, `N` × seeds `20261111`, `20261112`, `20261113`):**
  - `adapter-single-{C,T,N}-seed{20261111,20261112,20261113}.pt`
- **Five-generator mixture (`C-mix`, `T-mix`, `N-mix` × seeds `20261111`, `20261112`, `20261113`):**
  - `adapter-mix-{C,T,N}-seed{20261111,20261112,20261113}.pt`

Download and verify all 18 LoRA checkpoints:

```bash
gh release download v1.0.0 -R bananasananab/Qwen35-Typographic-Provenance -D release_assets
cd release_assets && sha256sum -c SHA256SUMS.txt
```

---

## Running Model Training & Evaluation Pipelines

Running Qwen3.5-2B model inference or LoRA adaptation requires a CUDA GPU (experiments ran on a single NVIDIA GeForce RTX 4080 SUPER, 32 GB VRAM), local weights of `Qwen/Qwen3.5-2B` placed in `./models/Qwen3.5-2B`, fonts (`DejaVuSans.ttf`, `arial.ttf`, `consolab.ttf`, `msyh.ttc` matching `src/core/lexicon.json`) in `./fonts/`, and **`transformers>=5.4.0`** (PyTorch 2.10.0+cu128, torchvision 0.25.0, Python 3.12.3).

### Reproducibility Scope by Stage

1. **Directly runnable offline from this repository (CPU only):**
   - `scripts/verify_results.py` (verifies 34 dissertation headline metrics and all 10 split manifest row counts),
   - `src/figures/build_plots.py` (reproduces Figures 4–7 from `results/`),
   - `scripts/prepare_datasets.py` (reconstructs & SHA-256-verifies all 27,900 base images into `./data/` from locally obtained upstream files),
   - `src/six_group_evaluation/tn_mix_train/run.py stage-train --verify-manifest-only` (verifies `code-index.json`, `results/manifests/t2_train_mix.jsonl.gz`, and all three deterministic training schedules).
2. **Directly runnable once `./models/Qwen3.5-2B`, `./fonts/`, and reconstructed `./data/` are placed locally:**
   - Single-generator package check, runtime fingerprint, LoRA adaptation, and clean scoring (`src/core/verify-package.py`, `src/core/fingerprint.py`, `src/core/train.py`, `src/core/score.py`, reading `src/core/model-hashes.json`, `src/core/package-manifest.json`, and `results/manifests/t1_{train,val}.jsonl.gz` with `--data-root data`),
   - Five-generator mixture input staging (`src/six_group_evaluation/tn_mix_train/run.py stage-train --data-root data`),
   - L8 source head fitting and calibration also require extracted feature caches and their inventory (`src/source_head/fit-stage.py`, reading extracted readout caches; `--freeze-json` is optional).
3. **Multi-stage experiments requiring intermediate files and configuration**
   - The readout, intervention, answer-selection, new-image, text-removal and six-group evaluation scripts use intermediate files from earlier stages. Supply the required local configuration and feature caches when running these experiments. For `score_a0_clean.py`, `--plan` selects the alignment plan and `--deadline-hours` sets the time limit.

Every primary module exposes a CLI `--help` entrypoint from the repository root:

```bash
# Single-generator LoRA training & clean scoring (Ch. 3, Sec. 5.2)
python src/core/train.py --help
python src/core/score.py --help

# Linear readouts, L8 interventions, and conflict probes (Secs. 5.3–5.4)
python src/core/readout_run.py --help
python src/core/causal_run.py --help
python src/conflict_probe/adapted/fit.py --help
python src/conflict_intervention/runner/main_runner.py --help

# Source heads, OOF selection rules, and confirmatory new-image evaluation (Secs. 6.1–6.4)
python src/source_head/fit-stage.py --help
python src/source_head/predict.py --help
python src/answer_selection/oof_correction.py --help
python src/answer_selection/new_image_routing/score.py --help
python src/new_image_eval/score.py --help

# Text removal (PP-OCRv5 + Big-LaMa / E0) and two-turn prompting P (Secs. 6.5–6.7)
python src/text_removal_and_prompting/a0_auxiliary/engine/score.py --help
python src/text_removal_and_prompting/selective_removal/erase-worker.py --help

# Five-generator mixture staging/training, six-group alignment, and clean A0 baseline (Sec. 5.5)
python src/six_group_evaluation/c_mix_train/run.py --help
python src/six_group_evaluation/tn_mix_train/run.py --help
python src/six_group_evaluation/tn_mix_train/run.py stage-train --verify-manifest-only
python src/six_group_evaluation/ctn_alignment/score.py --help
python src/six_group_evaluation/a0_clean_baseline/score_a0_clean.py --help
```

Text removal (`E` / `E0`) uses PaddleOCR mobile PP-OCRv5 and Big-LaMa in a separate Python environment. Code is MIT-licensed (`LICENSE`); third-party dataset and model terms are detailed in `DATA_NOTICE.md`.
