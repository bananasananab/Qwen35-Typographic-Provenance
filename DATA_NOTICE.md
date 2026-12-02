# Dataset, Model, and Third-Party Asset Notice

This repository's source code and experimental analysis scripts are released under the MIT License (see `LICENSE`).
The companion GitHub Release (`v1.0.0`) distributes **only the 18 self-trained LoRA adapter checkpoints** (~1.21 GB total). **No third-party photographs or raw dataset images are redistributed** in this repository or its Releases.

Instead, `results/manifests/*.jsonl.gz` provides the exact split identifiers and SHA-256 checksums for all 27,900 base images, and `scripts/prepare_datasets.py` reconstructs and verifies the 448×448 RGB PNG inputs locally from official upstream sources after you agree to each upstream provider's terms:

1. **ImageNet Photographs (11,200 photographs via GenImage)**
   - **Upstream Terms:** [ImageNet Access Agreement](https://image-net.org/accessagreement) · [ImageNet Download Terms](https://image-net.org/download-images/signup)
   - ImageNet does not own copyright of the underlying photographs and grants access solely for non-commercial research/educational use under its access agreement. Raw photographs are therefore not re-hosted here.
   - Citation: Deng et al., "ImageNet: A Large-Scale Hierarchical Image Database," CVPR 2009.

2. **GenImage & `nebula/GenImage-arrow` (26,400 images across Tables 1 & 2)**
   - **Upstream Licenses & Links:** [GenImage Repository License](https://raw.githubusercontent.com/GenImage-Dataset/GenImage/main/License) · [Hugging Face `nebula/GenImage-arrow`](https://huggingface.co/datasets/nebula/GenImage-arrow)
   - Exact Hugging Face dataset revision pinned in this study: **`3f4b9f921a673be09a93b335ed728cea0c6ecf33`** (abbreviated `3f4b9f9` in the dissertation text).
   - Distributed on the Hugging Face Hub under **CC BY-NC-SA 4.0** together with upstream GenImage / ImageNet non-commercial research conditions. Preprocessed 448×448 RGB center-crops are reconstructed locally by users via `scripts/prepare_datasets.py prepare-genimage` rather than redistributed.
   - Citation: Zhu et al., "GenImage: A Million-Scale Benchmark for Detecting AI-Generated Image," NeurIPS 2023.

3. **B-Free & RAISE Photographs (500 scenes / 1,500 images: 500 RAISE + 500 FLUX + 500 SD3.5)**
   - **Upstream Licenses & Links:** [B-Free Project Page](https://grip-unina.github.io/B-Free/) · [RAISE License (PDF)](https://loki.disi.unitn.it/RAISE/data/RAISE_License.pdf)
   - RAISE camera-native photographs are copyrighted by the University of Trento / original photographers and governed by the RAISE non-commercial research license (requiring preservation of copyright notices, license text, and upstream links). Neither RAISE photographs nor B-Free archives are redistributed here; obtain them upstream and reconstruct locally via `scripts/prepare_datasets.py prepare-bfree`.
   - Citation: Guillaro et al., "A Bias-Free Training Paradigm for More General AI-generated Image Detection," CVPR 2025; Dang-Nguyen et al., "RAISE: A Raw Images Dataset for Digital Image Forensics," MMSys 2015.

4. **Base Foundation Model (`Qwen/Qwen3.5-2B`)**
   - Base weights are not redistributed here; download directly from [Hugging Face `Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B).
   - The 18 LoRA adapter checkpoints in GitHub Release `v1.0.0` store only the low-rank adapter deltas (`rank=16`, `alpha=16`) trained on top of frozen `Qwen/Qwen3.5-2B` and remain subject to the upstream Qwen3.5 model license.

5. **Text Removal Dependencies (PP-OCRv5 and Big-LaMa)**
   - OCR detection/recognition uses mobile PP-OCRv5 from PaddleOCR (Cui et al., CVPR 2026).
   - Inpainting uses Big-LaMa (Suvorov et al., WACV 2022). Neither model's weights nor vendored source code are redistributed in this repository.
