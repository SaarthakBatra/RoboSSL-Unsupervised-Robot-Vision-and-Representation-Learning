import os
import csv
import json
import logging
import dataclasses
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from modules.ssl.byol_vit import BYOLViT, BYOLViTConfig
from modules.data.config import DataConfig
from modules.data.dataloader import get_dataloaders
from scripts.viz_utils import plot_embeddings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

def set_seed(seed: int = 42) -> None:
    """Set all random seeds for reproducibility."""
    import numpy as np
    import random
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def byol_loss_fn(q: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Compute MSE loss on L2-normalized embeddings.
    
    Args:
        q: Online predictor output.
        z: Target projector output.
        
    Returns:
        Scalar loss tensor.
    """
    q = F.normalize(q, dim=-1, p=2)
    z = F.normalize(z, dim=-1, p=2)
    return F.mse_loss(q, z)

@torch.no_grad()
def extract_features(encoder, loader, device, max_batches=None):
    """Extract backbone features (before projection head) and labels."""
    encoder.eval()
    features = []
    labels_dict = {'motion': [], 'depth': [], 'exposure': []}
    
    for i, (x, y) in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        x = x.to(device)
        h = encoder(x)
        features.append(h.cpu())
        for task in labels_dict:
            labels_dict[task].append(y[task])
            
    features = torch.cat(features, dim=0)
    for task in labels_dict:
        labels_dict[task] = torch.cat(labels_dict[task], dim=0)
        
    return features, labels_dict

def knn_probe(train_features, train_labels, val_features, val_labels, k=5):
    """Simple KNN evaluator using cosine similarity."""
    train_features = F.normalize(train_features, dim=1)
    val_features = F.normalize(val_features, dim=1)
    
    sim = torch.matmul(val_features, train_features.T)
    topk_sim, topk_idx = sim.topk(k, dim=1)
    topk_labels = train_labels[topk_idx]
    preds, _ = torch.mode(topk_labels, dim=1)
    
    acc = (preds == val_labels).float().mean().item()
    return acc

def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)
    
    config = BYOLViTConfig()
    data_config = DataConfig(batch_size=config.batch_size)
    
    # Dataloaders
    unlabeled_loader, train_loader, val_loader = get_dataloaders(data_config)
    
    # Model
    model = BYOLViT(config).to(device)
    
    # Optimizer and Scheduler
    optimizer = AdamW(
        model.parameters(), 
        lr=config.learning_rate, 
        weight_decay=config.weight_decay
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=config.epochs)
    
    logger.info("🔄 [BYOL-ViT] Starting training...")
    training_logs = []
    
    # Training Loop
    for epoch in range(config.epochs):
        model.train()
        epoch_loss = 0.0
        
        for batch_idx, batch in enumerate(unlabeled_loader):
            if len(batch) == 2 and isinstance(batch, (list, tuple)):
                x_i, x_j = batch
            else:
                x_i, x_j = batch[0], batch[1]
                
            x_i, x_j = x_i.to(device), x_j.to(device)
            
            optimizer.zero_grad()
            q1, q2, z1, z2 = model(x_i, x_j)
            
            # Symmetric BYOL Loss
            loss = byol_loss_fn(q1, z2) + byol_loss_fn(q2, z1)
            loss.backward()
            optimizer.step()
            
            # Update target network
            model.update_target_network()
            
            epoch_loss += loss.item()
            
        avg_loss = epoch_loss / len(unlabeled_loader)
        current_lr = scheduler.get_last_lr()[0]
        scheduler.step()
        
        training_logs.append({
            "epoch": epoch + 1,
            "loss": avg_loss,
            "lr": current_lr
        })
        
        if (epoch + 1) % 10 == 0 or epoch == 0:
            logger.info(f"Epoch [{epoch+1}/{config.epochs}] Loss: {avg_loss:.4f} | LR: {current_lr:.6f}")
            
    logger.info("✅ [BYOL-ViT] Training done.")
    
    # Save training logs to JSON
    os.makedirs("logs", exist_ok=True)
    with open("logs/ssl_training_byol_vit.json", "w") as f:
        json.dump(training_logs, f, indent=4)
    logger.info("✅ Training logs saved to logs/ssl_training_byol_vit.json")
    
    # Save checkpoint
    os.makedirs("checkpoints", exist_ok=True)
    checkpoint_path = f"checkpoints/byol_vit_tiny_epoch_{config.epochs}.pt"
    torch.save({
        "backbone_state_dict": model.online_encoder.state_dict(),
        "config": dataclasses.asdict(config),
        "epoch": config.epochs,
        "val_loss": avg_loss,
    }, checkpoint_path)
    logger.info(f"✅ Checkpoint saved to {checkpoint_path}")
    
    # Evaluation and visualization
    logger.info("🔄 [BYOL-ViT] Evaluating and generating visualization...")
    train_features, train_labels = extract_features(model.online_encoder, train_loader, device)
    val_features, val_labels = extract_features(model.online_encoder, val_loader, device)
    
    # Visualization
    os.makedirs("logs/figures", exist_ok=True)
    plot_embeddings(val_features.numpy(), val_labels['motion'].numpy(), method='tsne', save_path="logs/figures/byol_vit_smoke_tsne.png")
    
    # KNN Probes
    results_path = "logs/results_table_vit_byol.csv"
    
    results = []
    for task in ['motion', 'depth', 'exposure']:
        acc = knn_probe(train_features, train_labels[task], val_features, val_labels[task])
        results.append({
            'Model': 'BYOL_ViT_Tiny',
            'Task': task,
            'Protocol': 'knn',
            'Accuracy': acc
        })
        logger.info(f"KNN Accuracy for {task}: {acc:.4f}")
        
    with open(results_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['Model', 'Task', 'Protocol', 'Accuracy'])
        writer.writeheader()
        writer.writerows(results)
        
    logger.info(f"✅ Results saved to {results_path}")

if __name__ == "__main__":
    main()
