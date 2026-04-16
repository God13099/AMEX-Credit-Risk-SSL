"""
Evaluation Script: Full Dataset Comparison
Pits the Self-Supervised Transformer against traditional ML heavyweights
(LR, RF, XGBoost) on the 100% label dataset.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import numpy as np
import json
import os
import random
import gc
from tqdm.auto import tqdm

# 💡 核心操作：一键召唤我们预先写好的神装！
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

    "batch_size": 512,
    "epochs": 3,
    "lr": 1e-4,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "seed": 42
}

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(CONFIG["seed"])

# ==========================================
# 2. Extract 2D Features for Traditional ML
# ==========================================
if __name__ == "__main__":
    print("⚡ Extracting 2D features for traditional ML models (Masked Mean Pooling)...")
    with open(CONFIG['meta_file'], 'r') as f:
        meta = json.load(f)

    shape = tuple(meta['shape'])
    num_samples, _, num_features = shape

    data_3d = np.memmap(CONFIG['bin_file'], dtype=meta['dtype'], mode='r', shape=shape)
    lengths = np.load(CONFIG['len_file'])
    targets = np.load(CONFIG['target_file'])

    # Allocate 2D memory space
    X_2d = np.zeros((num_samples, num_features), dtype=np.float32)

    chunk_size = 10000
    for i in tqdm(range(0, num_samples, chunk_size), desc="Flattening"):
        end = min(i + chunk_size, num_samples)
        batch = data_3d[i:end] 
        
        for j in range(end - i):
            l = lengths[i + j]
            if l == 0:
                X_2d[i + j] = 0.0
            else:
                valid_start = 13 - min(l, 13)
                X_2d[i + j] = batch[j, valid_start:].mean(axis=0)

    # Train/Test Split (80% / 20%)
    indices = np.random.permutation(num_samples)
    train_size = int(num_samples * 0.8)
    train_idx, test_idx = indices[:train_size], indices[train_size:]

    X_train, y_train = X_2d[train_idx], targets[train_idx]
    X_test, y_test = X_2d[test_idx], targets[test_idx]

    del data_3d, X_2d
    gc.collect()

    final_results = {}

    # ==========================================
    # 3. Traditional ML Models
    # ==========================================
    print("\n========== 1. Logistic Regression ==========")
    lr = LogisticRegression(max_iter=1000, n_jobs=-1)
    lr.fit(X_train, y_train)
    lr_preds = lr.predict_proba(X_test)[:, 1]
    final_results["Logistic Regression"] = roc_auc_score(y_test, lr_preds)
    print(f"🏆 LR AUC: {final_results['Logistic Regression']:.4f}")

    print("\n========== 2. Random Forest ==========")
    rf = RandomForestClassifier(n_estimators=100, max_depth=10, n_jobs=-1, random_state=CONFIG["seed"])
    rf.fit(X_train, y_train)
    rf_preds = rf.predict_proba(X_test)[:, 1]
    final_results["Random Forest"] = roc_auc_score(y_test, rf_preds)
    print(f"🏆 RF AUC: {final_results['Random Forest']:.4f}")

    print("\n========== 3. XGBoost (GPU Accelerated) ==========")
    xgb_model = xgb.XGBClassifier(
        n_estimators=500, 
        learning_rate=0.05, 
        max_depth=6, 
        tree_method='hist', 
        device='cuda' if torch.cuda.is_available() else 'cpu',
        eval_metric='auc',
        random_state=CONFIG["seed"]
    )
    xgb_model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=50)
    xgb_preds = xgb_model.predict_proba(X_test)[:, 1]
    final_results["XGBoost"] = roc_auc_score(y_test, xgb_preds)
    print(f"🏆 XGBoost AUC: {final_results['XGBoost']:.4f}")

    # ==========================================
    # 4. Our Self-Supervised Transformer
    # ==========================================
    print("\n========== 4. Ours (Self-Supervised Transformer) ==========")
    
    # 💡 极其优雅的数据集加载：直接复用 models.py 里的类，配合 Subset
    full_dataset = AmexMemmapDataset(CONFIG['bin_file'], CONFIG['meta_file'], CONFIG['len_file'], CONFIG['target_file'])
    
    train_loader = DataLoader(Subset(full_dataset, train_idx), batch_size=CONFIG['batch_size'], shuffle=True, num_workers=2, pin_memory=True)
    test_loader = DataLoader(Subset(full_dataset, test_idx), batch_size=1024, shuffle=False, num_workers=2, pin_memory=True)

    # 💡 极简的模型初始化
    backbone = ContrastiveTransformer(input_dim=num_features)
    if os.path.exists(CONFIG['pretrained_weight']):
        print("✅ Pre-trained weights loaded successfully!")
        backbone.load_state_dict(torch.load(CONFIG['pretrained_weight'], map_location="cpu"), strict=False)

    model = FineTuneModel(backbone).to(CONFIG['device'])
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=CONFIG['lr'])

    # Training Loop (3 Epochs)
    for epoch in range(CONFIG['epochs']):
        model.train()
        for x, y, mask in tqdm(train_loader, desc=f"Transformer Epoch {epoch+1}"):
            x, y, mask = x.to(CONFIG['device']), y.to(CONFIG['device']), mask.to(CONFIG['device'])
            optimizer.zero_grad()
            loss = criterion(model(x, mask), y)
            loss.backward()
            optimizer.step()

    # Evaluation
    model.eval()
    transformer_preds, transformer_trues = [], []
    with torch.no_grad():
        for x, y, mask in test_loader:
            x, mask = x.to(CONFIG['device']), mask.to(CONFIG['device'])
            transformer_preds.extend(torch.sigmoid(model(x, mask)).cpu().numpy())
            transformer_trues.extend(y.numpy())

    final_results["Ours (Transformer)"] = roc_auc_score(transformer_trues, transformer_preds)
    print(f"🏆 Transformer AUC: {final_results['Ours (Transformer)']:.4f}")

    print("\n==========================================")
    print("👑 FINAL LEADERBOARD 👑")
    print("==========================================")
    for name, auc in sorted(final_results.items(), key=lambda item: item[1], reverse=True):
        print(f"{name:25s} : {auc:.4f}")
    print("==========================================")