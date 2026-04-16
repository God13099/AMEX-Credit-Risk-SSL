"""
Evaluation Script: Extreme Label Scarcity (0.1%)
Tests the performance of the Self-Supervised pre-trained model against baselines
using only 0.1% of the available labels.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import roc_auc_score
import numpy as np
import os
import random


from models import AmexMemmapDataset, ContrastiveTransformer, FineTuneModel

# ==========================================
# 1. Global Configuration
# ==========================================

CONFIG = {
    "bin_file": "../data/processed/train_data_rigorous.bin",
    "meta_file": "../data/meta/train_meta_rigorous.json",
    "len_file": "../data/meta/train_seq_len_rigorous.npy",
    "target_file": "../data/meta/train_targets_rigorous.npy",
    "pretrained_weight": "../weights/pretrained_epoch_10.pth",

    "label_ratio": 0.001,   # 0.1%
    "batch_size": 32,
    "epochs": 15,
    "lr": 1e-4,
    "device": "cuda" if torch.cuda.is_available() else "cpu",

    "seeds": [42, 52, 62]   
}

# ==========================================
# 2. Fixed Random Seed
# ==========================================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# ==========================================
# 3. Single Experiment Runner
# ==========================================
def run_experiment(exp_name, use_pretrained, freeze_backbone, seed):
    set_seed(seed)
    print(f"\n⚡ {exp_name} | Seed={seed}")

    dataset = AmexMemmapDataset(
        CONFIG['bin_file'],
        CONFIG['meta_file'],
        CONFIG['len_file'],
        CONFIG['target_file']
    )

    total_samples = len(dataset)
    train_size = int(total_samples * CONFIG['label_ratio'])
    test_size = int(total_samples * 0.2)

    indices = np.random.permutation(total_samples)
    train_idx = indices[:train_size]
    test_idx = indices[-test_size:]

    train_loader = DataLoader(
        Subset(dataset, train_idx),
        batch_size=CONFIG['batch_size'],
        shuffle=True
    )
    test_loader = DataLoader(
        Subset(dataset, test_idx),
        batch_size=512,
        shuffle=False
    )

    # 从 dataset 中自动读取特征维度，无需硬编码
    backbone = ContrastiveTransformer(input_dim=dataset.num_features)

    if use_pretrained and os.path.exists(CONFIG['pretrained_weight']):
        state_dict = torch.load(CONFIG['pretrained_weight'], map_location="cpu")
        backbone.load_state_dict(state_dict, strict=False)

    if freeze_backbone:
        for p in backbone.parameters():
            p.requires_grad = False

    model = FineTuneModel(backbone).to(CONFIG['device'])

    # 处理类别不平衡
    y_train = dataset.targets[train_idx]
    pos_weight = torch.tensor(
        (len(y_train) - y_train.sum()) / max(y_train.sum(), 1),
        device=CONFIG['device']
    )

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=CONFIG['lr'])

    # 训练循环
    for _ in range(CONFIG['epochs']):
        model.train()
        for x, y, mask in train_loader:
            x, y, mask = x.to(CONFIG['device']), y.to(CONFIG['device']), mask.to(CONFIG['device'])
            optimizer.zero_grad()
            loss = criterion(model(x, mask), y)
            loss.backward()
            optimizer.step()

    # 评估循环
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for x, y, mask in test_loader:
            x, mask = x.to(CONFIG['device']), mask.to(CONFIG['device'])
            preds.extend(torch.sigmoid(model(x, mask)).cpu().numpy())
            trues.extend(y.numpy())

    auc = roc_auc_score(trues, preds)
    print(f"🏆 AUC: {auc:.4f}")
    return auc

# ==========================================
# 4. Main Execution
# ==========================================
if __name__ == "__main__":
    print("\n=== Extreme Label Scarcity (0.1%) Experiment ===")

    results = {
        "Baseline": [],
        "Ours-Linear": [],
        "Ours-Finetune": []
    }

    # 执行 3 个 Seed 的全套对比实验
    for seed in CONFIG['seeds']:
        results["Baseline"].append(
            run_experiment("Baseline (Random Init)", False, True, seed)
        )
        results["Ours-Linear"].append(
            run_experiment("Ours (Linear Probing)", True, True, seed)
        )
        results["Ours-Finetune"].append(
            run_experiment("Ours (Fine-tuning)", True, False, seed)
        )

    print("\n========== FINAL RESULTS ==========")
    for k, v in results.items():
        print(f"{k:15s}: {np.mean(v):.4f} ± {np.std(v):.4f}")