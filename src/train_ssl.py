"""
Self-Supervised Pre-training Script for AMEX Credit Risk Transformer.
Executes contrastive learning using InfoNCE loss and Mixed Precision.
"""

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
import os

from models import (
    AmexMemmapDataset,
    SafeTemporalAugmentator,
    ContrastiveTransformer,
    InfoNCELoss
)

# ==========================================
# 1. Global Configuration
# ==========================================

CONFIG = {
    "bin_file": "../data/processed/train_data_rigorous.bin",
    "meta_file": "../data/meta/train_meta_rigorous.json",
    "len_file": "../data/meta/train_seq_len_rigorous.npy",
    
    "batch_size": 512,
    "epochs": 10,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "d_model": 128,
    "temp": 0.07,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "save_dir": "../weights/" # 专门建一个文件夹存权重
}

if __name__ == "__main__":
    print(f"🔥 Device: {CONFIG['device']} | Mixed Precision: Enabled")
    
    # 确保权重保存文件夹存在
    os.makedirs(CONFIG['save_dir'], exist_ok=True)

    # --- Initialize dataset ---
    dataset = AmexMemmapDataset(CONFIG['bin_file'], CONFIG['meta_file'], CONFIG['len_file'])
    
    dataloader = DataLoader(
        dataset, 
        batch_size=CONFIG['batch_size'], 
        shuffle=True, 
        num_workers=2,
        pin_memory=True, 
        drop_last=True
    )
    
    print(f"✅ Data loaded | Feature dim: {dataset.num_features} (including missing flags)")
    
    # --- Build model ---
    model = ContrastiveTransformer(input_dim=dataset.num_features, d_model=CONFIG['d_model']).to(CONFIG['device'])
    criterion = InfoNCELoss(temperature=CONFIG['temp']).to(CONFIG['device'])
    optimizer = optim.AdamW(model.parameters(), lr=CONFIG['lr'], weight_decay=CONFIG['weight_decay'])
    scaler = GradScaler()
    augmentator = SafeTemporalAugmentator(mask_ratio=0.3)
    
    # --- Training loop ---
    loss_history = []
    print(f"🚀 Training start (Total Epochs: {CONFIG['epochs']})")
    
    for epoch in range(CONFIG['epochs']):
        model.train()
        total_loss = 0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{CONFIG['epochs']}")
        
        for x, padding_mask in pbar:
            x = x.to(CONFIG['device'], non_blocking=True)
            padding_mask = padding_mask.to(CONFIG['device'], non_blocking=True)
            
            with autocast():
                # 1. Augmentation (mask aware)
                with torch.no_grad():
                    x_i = augmentator(x, padding_mask)
                    x_j = augmentator(x, padding_mask)
                
                # 2. Forward pass
                # 💡 注意这里，预训练时我们默认需要 projection head
                z_i = model(x_i, padding_mask)
                z_j = model(x_j, padding_mask)
                
                loss = criterion(z_i, z_j)
            
            # 3. Backward pass
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            total_loss += loss.item()
            pbar.set_postfix({"Loss": f"{loss.item():.4f}"})
        
        # --- Epoch end ---
        avg_loss = total_loss / len(dataloader)
        loss_history.append(avg_loss)
        print(f"🌟 Epoch {epoch+1} Done | Loss: {avg_loss:.4f}")
        
        # Save checkpoint 到专门的文件夹
        weight_path = os.path.join(CONFIG['save_dir'], f"pretrained_epoch_{epoch+1}.pth")
        torch.save(model.state_dict(), weight_path)

    # --- Plot Loss Curve ---
    print("Training finished! Plotting Loss curve...")
    plt.figure(figsize=(10, 5))
    plt.plot(loss_history, marker='o', linestyle='-')
    plt.title("Self-Supervised Pre-training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("InfoNCE Loss")
    plt.grid(True)
    plt.savefig("../pretraining_loss.png")
    print("✅ All done! Check 'pretraining_loss.png' and the weights folder.")