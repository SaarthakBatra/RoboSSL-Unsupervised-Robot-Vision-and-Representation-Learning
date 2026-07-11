import os
import csv
import json
import logging
import dataclasses
import torch
import torch.nn.functional as F
from torch.optim import Adam
import torch.nn as nn

from modules.ssl.mocov2_vit import MoCoV2ViT, MoCoV2ViTConfig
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
        h = encoder(x) # Getting embeddings from backbone directly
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
    
    # Compute similarity
    sim = torch.matmul(val_features, train_features.T)
    
    # Get top-k similarities
    topk_sim, topk_idx = sim.topk(k, dim=1)
    
    # Gather labels
    topk_labels = train_labels[topk_idx]
    
    # Majority vote
    preds, _ = torch.mode(topk_labels, dim=1)
    
    # Compute accuracy
    acc = (preds == val_labels).float().mean().item()
    return acc

def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)
    
    config = MoCoV2ViTConfig()
    data_config = DataConfig(batch_size=config.batch_size)
    
    unlabeled_loader, train_loader, val_loader = get_dataloaders(data_config)
    
    model = MoCoV2ViT(config).to(device)
    optimizer = Adam(model.parameters(), lr=config.learning_rate)
    criterion = nn.CrossEntropyLoss()
    
    os.makedirs("checkpoints", exist_ok=True)
    checkpoint_path = f"checkpoints/mocov2_{config.backbone}_epoch_{config.epochs}.pt"
    
    training_logs = []
    os.makedirs("logs", exist_ok=True)
    
    if os.path.exists(checkpoint_path):
        logger.info(f"Found existing checkpoint at {checkpoint_path}. Loading weights and skipping training.")
        checkpoint = torch.load(checkpoint_path)
        model.encoder_q.load_state_dict(checkpoint["backbone_state_dict"])
    else:
        logger.info("🔄 [MoCoV2ViT] Starting training...")
        for epoch in range(config.epochs):
            model.train()
            epoch_loss = 0.0
            
            for batch_idx, batch in enumerate(unlabeled_loader):
                if len(batch) == 2 and isinstance(batch, (list, tuple)):
                    x_q, x_k = batch
                else:
                    x_q, x_k = batch[0], batch[1]
                    
                x_q, x_k = x_q.to(device), x_k.to(device)
                
                optimizer.zero_grad()
                logits, labels = model(x_q, x_k)
                
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
                
            avg_loss = epoch_loss / max(1, len(unlabeled_loader))
            training_logs.append({"epoch": epoch + 1, "loss": avg_loss})
            
            if (epoch + 1) % 10 == 0 or epoch == 0:
                logger.info(f"Epoch [{epoch+1}/{config.epochs}] Loss: {avg_loss:.4f}")
                
        logger.info("✅ [MoCoV2ViT] Training done.")
        
        # CRITICAL CHECKPOINT RULE: save backbone state dict ONLY
        torch.save({
            "backbone_state_dict": model.encoder_q.state_dict(),
            "config": dataclasses.asdict(config),
            "epoch": config.epochs,
            "val_loss": avg_loss,
        }, checkpoint_path)
        logger.info(f"✅ Checkpoint saved to {checkpoint_path}")
        
        # Save training logs to json
        with open("logs/ssl_training_mocov2_vit.json", "w") as f:
            json.dump(training_logs, f, indent=4)
        logger.info("✅ Training logs saved to logs/ssl_training_mocov2_vit.json")
    
    logger.info("🔄 [MoCoV2ViT] Evaluating and generating visualization...")
    train_features, train_labels = extract_features(model.encoder_q, train_loader, device)
    val_features, val_labels = extract_features(model.encoder_q, val_loader, device)
    
    os.makedirs("logs/figures", exist_ok=True)
    plot_embeddings(val_features.numpy(), val_labels['motion'].numpy(), method='tsne', save_path="logs/figures/mocov2_vit_smoke_tsne.png")
    
    results_path = "logs/results_table_vit_mocov2.csv"
    
    results = []
    for task in ['motion', 'depth', 'exposure']:
        acc = knn_probe(train_features, train_labels[task], val_features, val_labels[task])
        results.append({
            'Model': 'MoCoV2_ViT_Tiny',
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
