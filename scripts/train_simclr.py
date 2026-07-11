import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import csv
import logging
import dataclasses
import torch
import torch.nn.functional as F
from torch.optim import Adam

from modules.ssl.simclr import SimCLR, SimCLRConfig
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
    batch_size = z_i.shape[0]
    # L2 normalize
    z_i = F.normalize(z_i, dim=1)
    z_j = F.normalize(z_j, dim=1)
    
    # Concatenate representations
    z = torch.cat([z_i, z_j], dim=0) # Shape: (2B, projection_dim)
    
    # Cosine similarity matrix
    sim_matrix = torch.matmul(z, z.T) / temperature # Shape: (2B, 2B)
    
    # Remove self similarity
    sim_matrix.fill_diagonal_(-float('inf'))
    
    # Create labels for cross entropy
    # For z_i, positive is z_j (at index i + B)
    # For z_j, positive is z_i (at index j - B)
    labels = torch.cat([torch.arange(batch_size) + batch_size, torch.arange(batch_size)], dim=0).to(z.device)
    
    loss = F.cross_entropy(sim_matrix, labels)
    return loss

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
    
    # Compute similarity: val_features (N_val, D) x train_features (N_train, D)^T
    sim = torch.matmul(val_features, train_features.T)
    
    # Get top-k similarities
    topk_sim, topk_idx = sim.topk(k, dim=1)
    
    # Gather labels
    topk_labels = train_labels[topk_idx]
    
    # Majority vote (assuming labels are 0-indexed integers)
    # Using mode over k dimension
    preds, _ = torch.mode(topk_labels, dim=1)
    
    # Compute accuracy
    acc = (preds == val_labels).float().mean().item()
    return acc

def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)
    
    config = SimCLRConfig()
    data_config = DataConfig(batch_size=config.batch_size)
    
    # Dataloaders
    unlabeled_loader, train_loader, val_loader = get_dataloaders(data_config)
    
    # Model
    model = SimCLR(config).to(device)
    optimizer = Adam(model.parameters(), lr=config.learning_rate)
    
    logger.info("🔄 [SimCLR] Starting training...")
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
            z_i = model(x_i)
            z_j = model(x_j)
            
            loss = nt_xent_loss(z_i, z_j, config.temperature)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
        avg_loss = epoch_loss / len(unlabeled_loader)
        if (epoch + 1) % 10 == 0 or epoch == 0:
            logger.info(f"Epoch [{epoch+1}/{config.epochs}] Loss: {avg_loss:.4f}")
            
    logger.info("✅ [SimCLR] Training done.")
    
    # Save checkpoint
    os.makedirs("checkpoints", exist_ok=True)
    checkpoint_path = f"checkpoints/simclr_{config.backbone}_epoch_{config.epochs}.pt"
    torch.save({
        "backbone_state_dict": model.backbone.state_dict(),
        "config": dataclasses.asdict(config),
        "epoch": config.epochs,
        "val_loss": avg_loss,
    }, checkpoint_path)
    logger.info(f"✅ Checkpoint saved to {checkpoint_path}")
    
    # Evaluation and visualization
    logger.info("🔄 [SimCLR] Evaluating and generating visualization...")
    train_features, train_labels = extract_features(model.backbone, train_loader, device)
    val_features, val_labels = extract_features(model.backbone, val_loader, device)
    
    # Visualization (use val_features and motion labels for plot)
    os.makedirs("logs/figures", exist_ok=True)
    plot_embeddings(val_features.numpy(), val_labels['motion'].numpy(), method='tsne', save_path="logs/figures/simclr_smoke_tsne.png")
    plot_embeddings(val_features.numpy(), val_labels['depth'].numpy(), method='tsne', save_path="logs/figures/simclr_smoke_tsne_depth.png")
    plot_embeddings(val_features.numpy(), val_labels['exposure'].numpy(), method='tsne', save_path="logs/figures/simclr_smoke_tsne_exposure.png")
    
    # KNN Probes
    os.makedirs("logs", exist_ok=True)
    results_path = "logs/results_table_simclr.csv"
    
    results = []
    for task in ['motion', 'depth', 'exposure']:
        acc = knn_probe(train_features, train_labels[task], val_features, val_labels[task])
        results.append({
            'Model': 'SimCLR',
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
