# Grid-Preserving Knowledge Distillation

### Transferring Convolutional Inductive Bias to Vision Transformers under Data Scarcity

<p align="center">
  <img src="assets/figures/ibkd-overview.jpg" alt="Overview of iBKD and the Inductive Bias Attention Module" width="100%">
</p>

## Abstract

Vision Transformers underperform convolutional networks when training data is scarce, and distilling convolutional inductive biases from a CNN teacher is an effective remedy that leaves the deployed model unchanged. General-purpose feature distillation, however, transfers little in this setting. The pooling, flattening, and logit-space projections it inherits from CNN-to-CNN pipelines discard the spatial grid in which locality and translation equivariance are encoded, and unlike a convolutional student, a ViT cannot rebuild that structure on its own. In this paper, we propose **iBKD**, a distillation framework that preserves the grid along the entire transfer path. Its core module, the **Inductive Bias Attention Module (IBAM)**, aggregates every student layer onto the teacher grid with learned weights, sharpens structural cues with channel and deformable spatial attention, and injects them through convolutional cross-attention that operates between grids rather than between token sets. The module is used only during training, so the deployed model is an unmodified ViT with no inference overhead. Across seven Transformer backbones and six data-scarce benchmarks, iBKD outperforms both locality-guidance methods and general knowledge distillation baselines, and its margin widens as training data shrinks.

## Why Preserve the Grid?

<p align="center">
  <img src="assets/figures/transfer-regimes.jpg" alt="Comparison of Generic KD, LG/ALG, and iBKD transfer regimes" width="78%">
</p>

- **Generic KD** pools or flattens features and loses positional correspondence.
- **LG/ALG** retain the grid but fix the layer pairing and target shape in advance.
- **iBKD** preserves the grid, learns cross-architecture alignment from all student layers, enhances structural cues, and transfers them through convolutional cross-attention.
- IBAM and the CNN teacher are discarded after training, leaving the original ViT unchanged at inference.

## Experimental Setup

The paper evaluates six data-scarce benchmarks: CIFAR-10, CIFAR-100, Flowers-102, Chaoyang, CUB-200, and Tiny-ImageNet. ResNet-56 is used as the teacher for CIFAR, Flowers-102, Chaoyang, and CUB-200; Tiny-ImageNet uses ResNet-50 with a `3x3` stem and no initial max-pooling. All teachers and students are trained from scratch without external pretraining.

The student set contains DeiT-Ti, T2T-ViT-7/14, PiT, PVTv2, CvT, and ConViT. Student training uses AdamW with learning rate `5e-4`, weight decay `0.05`, cosine scheduling, label smoothing `0.1`, mixed precision, `224x224` student inputs, and `32x32` teacher inputs. The main iBKD loss uses `lambda=0.25`, a four-head fusion module, and `5x5` deformable spatial attention. Unless otherwise noted, paper results are means over seeds `{1, 2, 3}` on one NVIDIA H200 GPU.

This repository currently releases the compact **CIFAR-100 / ResNet-56 -> DeiT-Ti** execution path. See [Reproducibility Notes](docs/REPRODUCIBILITY.md) for the exact release scope and checkpoint provenance.

## Quick Start

### 1. Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Reference environment: Python 3.10.12, PyTorch 2.11.0, torchvision 0.26.0, and timm 1.0.27.

### 2. Verify the Fixed Teacher

```bash
python teachers/verify_checkpoints.py
```

### 3. Smoke Test

```bash
bash scripts/smoke_test.sh
```

The smoke test uses a small CIFAR-100 subset and writes temporary artifacts under `outputs/smoke/`.

### 4. Main CIFAR-100 Run

```bash
bash scripts/train_cifar100.sh 1
```

The argument is the random seed. To run all three paper seeds sequentially:

```bash
bash scripts/reproduce_cifar100_3seeds.sh
```

Generated directories contain `student_best.pt`, `student_latest.pt`, and `summary.json`. Data and generated checkpoints are excluded from Git.

## Results

The following values are transcribed from the paper. Machine-readable copies are available in [`results/table1.csv`](results/table1.csv) and [`results/table2.csv`](results/table2.csv).

### Table 1. Comparison with Locality-Guidance Methods

Top-1 accuracy (%) with a ResNet-56 teacher. Bold indicates the best result.

| Student | C100 Van. | C100 LG | C100 ALG | C100 iBKD | Flowers Van. | Flowers LG | Flowers ALG | Flowers iBKD | Chaoyang Van. | Chaoyang LG | Chaoyang ALG | Chaoyang iBKD | CUB Van. | CUB LG | CUB ALG | CUB iBKD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DeiT-Ti | 65.08 | 77.38 | 81.98 | **82.42** | 50.06 | 67.02 | 68.54 | **70.31** | 82.00 | 83.26 | 83.50 | **86.35** | 17.69 | 44.51 | 47.70 | **48.36** |
| ConViT | 74.87 | 76.35 | 81.84 | **82.16** | 57.45 | 65.31 | 68.02 | **71.33** | 80.93 | 82.00 | 83.03 | **85.04** | 22.94 | 45.55 | 51.05 | **53.18** |
| CvT | 74.29 | 76.78 | 76.81 | **77.29** | 60.82 | 67.13 | 69.07 | **69.85** | 80.04 | 82.42 | 83.74 | **84.02** | 29.19 | 43.01 | 46.63 | **47.98** |
| PiT | 73.16 | 76.98 | 77.67 | **78.19** | 56.12 | 66.78 | 68.00 | **68.31** | 81.53 | 83.45 | 83.69 | **84.48** | 20.16 | 42.37 | 43.63 | **44.44** |
| PVTv2 | 77.21 | 75.90 | 79.19 | **79.22** | 67.89 | 65.70 | 68.34 | **75.89** | 82.52 | 82.84 | 83.50 | **84.30** | 47.15 | 45.43 | 50.05 | **52.73** |
| T2T-7 | 68.00 | 76.48 | 79.56 | **80.43** | 66.14 | 67.57 | 71.06 | **72.52** | 78.78 | 81.44 | 81.81 | **86.45** | 26.73 | 46.63 | 50.57 | **54.59** |
| T2T-14 | 69.93 | 78.18 | 80.75 | **81.62** | 64.95 | 71.15 | 71.30 | **74.11** | 75.04 | 82.00 | 83.50 | **86.21** | 19.90 | 46.05 | 48.45 | **49.00** |

Teacher Top-1: CIFAR-100 `70.43`, Flowers-102 `66.33`, Chaoyang `77.20`, and CUB-200 `36.40`.

### Table 2. General Knowledge Distillation under the CNN-to-ViT Protocol

Top-1 accuracy (%) with the same ResNet-56 teacher and DeiT-Ti student. Underlined values fall below the vanilla baseline; bold indicates the best result.

| Grid handling | Method | Transfer operator | CIFAR-100 | Flowers-102 | Chaoyang |
|---|---|---|---:|---:|---:|
| Baseline | Vanilla DeiT-Ti | - | 65.08 | 50.06 | 82.00 |
| Discard | KD | Logits | 69.10 | <u>48.95</u> | <u>74.05</u> |
| Discard | CRD | Pooled contrastive | 68.59 | <u>49.06</u> | <u>79.85</u> |
| Discard | OFA | Logit-space projection | 67.73 | <u>46.41</u> | <u>78.03</u> |
| Partial | ReviewKD | Convolutional projector | 75.65 | 61.88 | 82.75 |
| Partial | MGD | Masked convolutional projector | 75.68 | 54.66 | <u>81.81</u> |
| Preserve | LG | Direct match (static) | 77.38 | 67.02 | 83.26 |
| Preserve | ALG | Scheduled match (static) | 81.98 | 68.54 | 83.50 |
| Preserve | **iBKD (Ours)** | **Grid-space, learnable** | **82.42** | **70.31** | **86.35** |

## Repository Layout

```text
.
├── assets/figures/          # Paper overview and motivation figures
├── ibkd/                    # IBAM and CIFAR-100 training runtime
├── teachers/                # Teacher training and checkpoint verification
├── scripts/                 # Smoke, single-seed, and three-seed entry points
├── results/                 # Paper Table 1 and Table 2 as CSV
├── docs/                    # Dataset and reproducibility notes
├── tests/                   # Lightweight IBAM regression checks
├── train.py                 # Main released experiment entry point
└── requirements.txt
```

## Citation

If iBKD is useful or relevant to your research, please kindly recognize our contributions by citing our paper:

```bibtex
@article{choi2026grid,
  title={Grid-Preserving Knowledge Distillation: Transferring Convolutional Inductive Bias to Vision Transformers under Data Scarcity},
  author={Choi, Junyong and Park, Cheolhyeon and Cho, Jaehoon},
  journal={arXiv preprint arXiv:2608.10723},
  year={2026}
}
```
