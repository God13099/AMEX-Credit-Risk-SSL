# Self-Supervised Transformer for Credit Risk Assessment under Extreme Label Scarcity

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

A deep sequence modeling framework utilizing Self-Supervised Learning (SSL) to predict credit default risk using the massive American Express dataset.

---

## Table of Contents
- [Overview](#overview)
- [Highlights](#highlights)
- [Methodology](#methodology)
- [Dataset & Data Access](#dataset--data-access)
- [Repository Structure](#repository-structure)
- [Environment](#environment)
- [How to Run](#how-to-run)
- [Experimental Results](#experimental-results)
- [Visualizations](#visualizations)

---

## Overview
This repository contains the **source code, dataset metadata, pre-trained model weights, academic report, and visualization artifacts** for predicting credit default risk. 

Traditional tabular models (like XGBoost) often struggle when labeled data is extremely scarce. To address this, we propose a **Contrastive Transformer Framework** that pre-trains on unlabeled sequential financial data using **InfoNCE loss**. The workflow covers massive data chunking, memory-mapped feature extraction, SSL pre-training, and downstream binary risk classification.

---

## Highlights
- **Zero-RAM Overhead**: Capable of streaming a **5.7 GB** 3D feature tensor (`458913, 13, 239`) directly from disk using `numpy.memmap`, enabling training on consumer-grade hardware.
- **Extreme Label Scarcity (0.1%)**: The SSL pre-trained model achieves highly competitive AUC scores using only 0.1% of the available labels, demonstrating powerful robust representation learning.
- **Surpassing Tree Ensembles**: On the full dataset, the fine-tuned Transformer out-performs heavily tuned XGBoost and Random Forest baselines.
- **Safe Temporal Augmentation**: Implements a custom mask-aware augmentation strategy that prevents the corruption of zero-padded temporal regions during contrastive learning.

---

## Methodology

### Framework
The proposed framework consists of the following stages:
1. **Rigorous Data Cleaning**: Dropping >90% sparse features, generating missing value flags, and temporal alignment.
2. **Memory-Mapped Serialization**: Converting flat Parquet files into a 3D sequential binary format.
3. **Self-Supervised Pre-training**: Utilizing temporal masking and contrastive agreement.
4. **Downstream Fine-tuning**: Attaching an MLP head for binary default prediction.

### ContrastiveTransformer
The backbone model includes three major components:
- **Pre-LayerNorm Transformer Encoder**: Enhances gradient flow across deep temporal interactions.
- **Masked Mean Pooling**: Safely aggregates temporal features by explicitly ignoring padded timesteps, preventing representation dilution.
- **Projection Head**: A non-linear MLP mapping the 128-D representations to a 64-D latent space for InfoNCE optimization.

---

## Dataset & Data Access

The dataset originates from the **American Express Default Prediction** challenge. It contains **458,913 customer records** modeled as multivariate time-series (up to 13 months, 239 engineered features).

### 📥 Download Instructions

Due to GitHub storage constraints, the large processed files are hosted externally on Kaggle. 
1. Download the processed files from: **[Kaggle Dataset: AMEX Rigorous SSL Features](https://www.kaggle.com/datasets/jasmincao/amex-rigorous-ssl-features)**
2. Place the following three downloaded files into the `data/processed/` directory of this repository:
   - `train_final_clean_rigorous.parquet` (Cleaned tabular data)
   - `train_sequence_grouped_rigorous.parquet` (Time-series grouped data)
   - `train_data_rigorous.bin` (5.7GB 3D tensor for Transformer)

---

## Repository Structure

```text
AMEX-Credit-Risk-SSL/
├── README.md
├── requirements.txt
├── data/
│   ├── missing_vs_dr_full_table.csv    # Feature missingness vs Default Rate analysis
│   ├── meta/
│   │   ├── train_meta_rigorous.json    # Tensor shape & dtype metadata
│   │   ├── train_seq_len_rigorous.npy  # True sequence lengths
│   │   └── train_targets_rigorous.npy  # Binary classification targets
│   └── processed/                      # ⬇️ Mount the Kaggle files here
│       ├── train_data_rigorous.bin
│       ├── train_final_clean_rigorous.parquet
│       └── train_sequence_grouped_rigorous.parquet
├── notebooks/
│   ├── 01_EDA.ipynb                    # EDA, missing value imputation, Parquet chunking
│   └── 02_tSNE_Vis.ipynb               # Latent space visualization notebook
├── src/
│   ├── models.py                       # Core Transformer & Memmap Dataset architectures
│   ├── train_ssl.py                    # SSL contrastive pre-training script
│   ├── evaluate_scarcity.py            # 0.1% label scarcity evaluation
│   └── evaluate_full.py                # 100% label benchmark vs Traditional ML
├── weights/
│   ├── pretrained_epoch_10.pth         # 🌟 Pre-trained Transformer weights
│   └── pretraining_loss.png            # Convergence curve
└── report/
    └── thesis.pdf                      # Full academic thesis / detailed report
```
## Environment

Install dependencies with:

```bash

pip install -r requirements.txt
```

## How to Run

Execute the scripts from the root directory in the following order:

1. Self-Supervised Pre-training (Optional if using provided weights)

```bash

python src/train_ssl.py
```

2. Evaluate under Extreme Label Scarcity (0.1%)

```bash

python src/evaluate_scarcity.py
```

3. Benchmark against Traditional ML (100% Data)

```bash

python src/evaluate_full.py
```

## Experimental Results

1. Full Dataset Comparison (100% Labels)
The bar-chart comparison shows that our Self-Supervised Transformer achieves the best overall performance, surpassing strong tree-based models like XGBoost.

| Model | ROC-AUC Score |
| :--- | :---: |
| **Ours (Transformer)** | **0.9562** |
| XGBoost (GPU Accelerated) | 0.9553 |
| Random Forest | 0.9440 |
| Logistic Regression | 0.9415 |

2. Extreme Label Scarcity (0.1% Labels)
To demonstrate the power of SSL, we restricted the training set to only ~450 samples. The pre-trained model dramatically outperforms a randomly initialized baseline.

| Strategy | ROC-AUC (Mean ± Std) |
| :--- | :---: |
| Baseline (Random Init) | 0.8036 ± 0.0092 |
| Ours (Linear Probing) | 0.9096 ± 0.0045 |
| **Ours (Fine-tuning)** | **0.9197 ± 0.0033** |

## Visualizations

### Latent Space Representation (t-SNE)

The t-SNE visualization extracts the 128-D representations from the frozen pre-trained backbone. It clearly shows that **without ever seeing the default labels**, the SSL framework successfully clusters potential defaulters (Red) away from healthy customers (Blue) purely based on their temporal transaction behaviors.

![t-SNE Representation](notebooks/tsne_representations.jpg)