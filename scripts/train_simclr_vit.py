import os
import sys
import json
import csv
import logging
import dataclasses
import torch
import torch.nn.functional as F
from torch.optim import Adam

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.ssl.simclr_vit import SimCLRViT, SimCLRViTConfig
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

def nt_xent_loss(z_i: torch.Tensor, z_j: torch.Tensor, temperature: float) -> torch.Tensor:
    """Compute NT-Xent loss for a batch of pairs."""
    logger.info("🔄 [SSL] nt_xent_loss: Starting...")
    try:
        batch_size = z_i.shape[0]
        z_i = F.normalize(z_i, dim=1)
        z_j = F.normalize(z_j, dim=1)
        
        z = torch.cat([z_i, z_j], dim=0) 
        sim_matrix = torch.matmul(z, z.T) / temperature 
        
        sim_matrix.fill_diagonal_(-float('inf'))
        labels = torch.cat([torch.arange(batch_size) + batch_size, torch.arange(batch_size)], dim=0).to(z.device)
        
        loss = F.cross_entropy(sim_matrix, labels)
        logger.info("✅ [SSL] nt_xent_loss: Done.")
        return loss
    except Exception as e:
        logger.error("❌ [SSL] nt_xent_loss: Failed — %s", e, exc_info=True)
        return None

@torch.no_grad()
def extract_features(encoder, loader, device, max_batches=None):
    """Extract backbone features (before projection head) and labels."""
    logger.info("🔄 [SSL] extract_features: Starting...")
    try:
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
            
        logger.info("✅ [SSL] extract_features: Done.")
        return features, labels_dict
    except Exception as e:
        logger.error("❌ [SSL] extract_features: Failed — %s", e, exc_info=True)
        return None

def knn_probe(train_features, train_labels, val_features, val_labels, k=5):
    """Simple KNN evaluator using cosine similarity."""
    logger.info("🔄 [SSL] knn_probe: Starting...")
    try:
        train_features = F.normalize(train_features, dim=1)
        val_features = F.normalize(val_features, dim=1)
        
        sim = torch.matmul(val_features, train_features.T)
        topk_sim, topk_idx = sim.topk(k, dim=1)
        
        topk_labels = train_labels[topk_idx]
        preds, _ = torch.mode(topk_labels, dim=1)
        
        acc = (preds == val_labels).float().mean().item()
        logger.info("✅ [SSL] knn_probe: Done.")
        return acc
    except Exception as e:
        logger.error("❌ [SSL] knn_probe: Failed — %s", e, exc_info=True)
        return None

def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)
    
    config = SimCLRViTConfig()
    data_config = DataConfig(batch_size=config.batch_size)
    
    unlabeled_loader, train_loader, val_loader = get_dataloaders(data_config)
    
    model = SimCLRViT(config).to(device)
    optimizer = Adam(model.parameters(), lr=config.learning_rate)
    
    logger.info("🔄 [SimCLR ViT] Starting training...")
    training_logs = []
    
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
            z_i = model(x_i)
            z_j = model(x_j)
            
            loss = nt_xent_loss(z_i, z_j, config.temperature)
            if loss is None:
                continue
                
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
        avg_loss = epoch_loss / max(len(unlabeled_loader), 1)
        training_logs.append({"epoch": epoch + 1, "loss": avg_loss})
        
        if (epoch + 1) % 10 == 0 or epoch == 0:
            logger.info(f"Epoch [{epoch+1}/{config.epochs}] Loss: {avg_loss:.4f}")
            
    logger.info("✅ [SimCLR ViT] Training done.")
    
    os.makedirs("logs", exist_ok=True)
    with open("logs/ssl_training_simclr_vit.json", "w") as f:
        json.dump(training_logs, f, indent=4)
    
    os.makedirs("checkpoints", exist_ok=True)
    checkpoint_path = f"checkpoints/simclr_vit_tiny_epoch_{config.epochs}.pt"
    torch.save({
        "backbone_state_dict": model.backbone.state_dict(),
        "config": dataclasses.asdict(config),
        "epoch": config.epochs,
        "val_loss": avg_loss,
    }, checkpoint_path)
    logger.info(f"✅ Checkpoint saved to {checkpoint_path}")
    
    logger.info("🔄 [SimCLR ViT] Evaluating and generating visualization...")
    train_out = extract_features(model.backbone, train_loader, device)
    val_out = extract_features(model.backbone, val_loader, device)
    
    if train_out is not None and val_out is not None:
        train_features, train_labels = train_out
        val_features, val_labels = val_out
        
        os.makedirs("logs/figures", exist_ok=True)
        plot_embeddings(val_features.numpy(), val_labels['motion'].numpy(), method='tsne', save_path="logs/figures/simclr_vit_smoke_tsne.png")
        
        results_path = "logs/results_table_vit_simclr.csv"
        results = []
        for task in ['motion', 'depth', 'exposure']:
            acc = knn_probe(train_features, train_labels[task], val_features, val_labels[task])
            if acc is not None:
                results.append({
                    'Model': 'SimCLR-ViT',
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
    else:
        logger.error("❌ [SimCLR ViT] Evaluation failed due to feature extraction error.")

if __name__ == "__main__":
    main()
