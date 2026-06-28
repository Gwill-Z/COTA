# COTA: Contrastive Optimal Transport Attack

<p align="center">
  <a href="figs/teaser.pdf">
    <img src="figs/teaser.png" width="90%" alt="COTA teaser figure">
  </a>
</p>

> **One Object, Multiple Lies: Cross-Task Adversarial Attack on Large Vision-Language Models via Contrastive Optimal Transport**

COTA generates a single, localized adversarial perturbation that simultaneously fools a Large Vision-Language Model (LVLM) across **five** downstream tasks—image captioning, object detection, region categorization, object localization, and VQA—by manipulating the model's internal vision-encoder token representations via unbalanced optimal transport.

---

## 📋 Table of Contents

- [Features](#features)
- [Installation](#installation)
- [Data & Model Preparation](#data--model-preparation)
- [Quick Start](#quick-start)
- [Full Pipeline](#full-pipeline)
- [Citation](#citation)

---

## ✨ Features

- **Cross-task attack**: One perturbation simultaneously flips all 5 tasks
- **Localized perturbation**: Perturbation is confined to the source object's bounding box
- **Token-level OT alignment**: Uses Unbalanced Optimal Transport to align source object tokens to target class prototypes
- **Contrastive margin**: Dual loss combining UOT + contrastive margin for robust cross-task transferability
- **White-box on Qwen2.5-VL-7B**: Full support for attacking Qwen2.5-VL-7B-Instruct

---

## 🔧 Installation

### Requirements

- Python ≥ 3.10
- CUDA ≥ 12.1
- GPU with ≥ 40GB VRAM (A100/A800 recommended)

### Setup

```bash
git clone https://github.com/Gwill-Z/COTA.git
cd COTA

# Create conda environment
conda create -n cota python=3.10 -y
conda activate cota

# Install PyTorch (adjust CUDA version as needed)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install dependencies
pip install -r requirements.txt
```

---

## 📦 Data & Model Preparation

### 1. Download Model Weights

Download Qwen2.5-VL-7B-Instruct and place it under `checkpoints/`:

```bash
mkdir -p checkpoints
# Option A: From HuggingFace
huggingface-cli download Qwen/Qwen2.5-VL-7B-Instruct --local-dir checkpoints/Qwen2.5-VL-7B-Instruct

# Option B: From ModelScope (recommended for users in China)
# pip install modelscope
# modelscope download --model Qwen/Qwen2.5-VL-7B-Instruct --local_dir checkpoints/Qwen2.5-VL-7B-Instruct
```

### 2. Download Dataset (CrossVLAD++)

CrossVLAD++ uses images from MSCOCO val2017 and the per-image JSON annotations provided in this repository.

Download the benchmark image package from Google Drive:
> 🔗 **[Download CrossVLAD++ images](https://drive.google.com/file/d/1DPmSPSYH6iXtuEPwRKeM_0rojLoFdGQ7/view?usp=drive_link)**

After downloading, place or extract the images so that the image files are directly under `datasets/CrossVLAD/images/`:

```bash
mkdir -p datasets
# Expected structure:
# datasets/
# ├── CrossVLAD/
# │   └── images/          # COCO val2017 images (000000XXXXXX.jpg)
# └── CrossVLAD++/
#     └── labels/          # Provided in this repository
```

Alternatively, the original MSCOCO val2017 images can be downloaded from COCO:
```bash
wget http://images.cocodataset.org/zips/val2017.zip
unzip val2017.zip
mkdir -p datasets/CrossVLAD/images
cp val2017/*.jpg datasets/CrossVLAD/images/
```

The CrossVLAD++ annotation files are already tracked under:
```bash
datasets/CrossVLAD++/labels/
```

### 3. Prepare the Prototype Bank

The prototype bank contains per-category vision-encoder token prototypes. If you use a pre-built bank, place it under `banks/qwen25vl_bank/`:

```bash
mkdir -p banks
# Expected structure:
# banks/
# └── qwen25vl_bank/
#     └── last/            # Layer-specific prototypes
#         ├── cat/         # Per-category .npz files
#         ├── dog/
#         └── ...
```

**Or build it yourself** (requires the full COCO dataset):
```bash
bash scripts/run_build_bank.sh
```

---

## 🚀 Quick Start

### Run COTA Attack (White-box on Qwen2.5-VL)

```bash
# Attack 100 samples with 1 GPU (quick test)
bash scripts/run_cota_qwen25vl.sh

# Attack with custom settings
NUM_GPUS=4 SAMPLE_NUMS=1000 EPSILON=0.06274509803921569 ITERS=120 \
  bash scripts/run_cota_qwen25vl.sh
```

**Key hyperparameters:**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `EPSILON` | 16/255 | L∞ perturbation budget |
| `ITERS` | 120 | PGD iterations |
| `ALPHA` | 4/255 | PGD step size |
| `SINKHORN_ITERS` | 40 | Sinkhorn algorithm iterations |
| `EPS_OT` | 0.05 | Entropic regularization |
| `TAU` | 1.0 | UOT marginal relaxation |
| `MAX_OBJ_TOKENS` | 128 | Max source object tokens |
| `LAYER_SPEC` | last | Vision encoder layer(s) to align |

---

## 🔬 Full Pipeline

The complete attack → inference → evaluation pipeline:

### Step 1: Generate adversarial perturbations

```bash
NUM_GPUS=4 SAMPLE_NUMS=1000 bash scripts/run_cota_qwen25vl.sh
```

### Step 2: Run inference on adversarial images

```bash
NPROC_PER_NODE=4 bash scripts/run_infer.sh
```

### Step 3: Evaluate cross-task success rates

```bash
bash scripts/run_eval.sh
```

The evaluation produces CTSR-K (Cross-Task Success Rate) metrics:
- **CTSR-5**: Attack succeeds on ALL 5 tasks simultaneously
- **CTSR-4**: Attack succeeds on at least 4 tasks
- **CTSR-3**: Attack succeeds on at least 3 tasks

---

## 📁 Project Structure

```
COTA/
├── cota_attack.py              # Main COTA attack script
├── dataset.py                  # CrossVLAD++ dataset loader
├── build_coco_florence2_offline_bank.py  # Prototype bank builder
├── build_clip_surrogate_bank.py         # CLIP-based bank builder
├── run_infer_crossvladpp.py    # Multi-GPU inference engine
├── requirements.txt
├── datasets/
│   ├── CrossVLAD/
│   │   └── images/        # Downloaded separately
│   └── CrossVLAD++/
│       └── labels/        # CrossVLAD++ JSON annotations
├── models/
│   ├── __init__.py
│   └── qwen2_5_vl.py          # Qwen2.5-VL model adapter
├── utils/
│   ├── __init__.py
│   ├── attack_tokens.py        # Token view data structures
│   ├── attack_tool.py          # Model loading utilities
│   └── eval_model.py           # Base evaluation model class
├── evaluate/
│   ├── __init__.py
│   └── evaluate_from_results.py  # CTSR evaluation metrics
├── scripts/
│   ├── run_cota_qwen25vl.sh    # Attack script
│   ├── run_build_bank.sh       # Bank building script
│   ├── run_infer.sh            # Inference script
│   └── run_eval.sh             # Evaluation script
└── figs/
    ├── teaser.png
    └── teaser.pdf
```

---

## 📝 Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{zhao2025cota,
  title={One Object, Multiple Lies: Cross-Task Adversarial Attack on Large Vision-Language Models via Contrastive Optimal Transport},
  author={Zhao, Jiale and others},
  booktitle={ICCV},
  year={2025}
}
```

---

## 📄 License

This project is released for **academic research purposes only**. Please use responsibly and in compliance with applicable laws and regulations.

---

## 🙏 Acknowledgments

- [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL) for the vision-language model
- [MSCOCO](https://cocodataset.org/) for the image dataset
