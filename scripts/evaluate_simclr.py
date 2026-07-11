import os
import sys
import json
import torch
import torch.nn as nn
import pandas as pd
import logging
import optuna
from optuna.pruners import MedianPruner
from torch.optim import Adam

# Add repository root to python path to allow importing modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.ssl import get_encoder
from modules.data import get_dataloaders, DataConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(name)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)

def set_seed(seed: int = 42) -> None:
    """Set all random seeds for reproducibility."""
    import numpy as np
    import random
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

class FinetuneHead(nn.Module):
    def __init__(self, embed_dim: int, num_classes: int):
        super().__init__()
        self.fc = nn.Linear(embed_dim, num_classes)
        
    def forward(self, x):
        return self.fc(x)

def objective(trial, train_loader, val_loader, task, protocol, device, checkpoint_path):
    head_lr = trial.suggest_float("head_lr", 1e-4, 1e-1, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
    epochs = trial.suggest_categorical("epochs", [10, 30, 50])
    
    NUM_CLASSES_MAP = {"motion": 5, "depth": 3, "exposure": 2}
    num_classes = NUM_CLASSES_MAP.get(task, 5)
    
    # Reload fresh encoder for each trial
    encoder = get_encoder("simclr", checkpoint_path).to(device)
    embed_dim = encoder.embed_dim if hasattr(encoder, 'embed_dim') else 512
    head = FinetuneHead(embed_dim, num_classes=num_classes).to(device)
    
    criterion = nn.CrossEntropyLoss()
    
    if protocol == "linear":
        encoder.eval()
        for param in encoder.parameters():
            param.requires_grad = False
        optimizer = Adam(head.parameters(), lr=head_lr, weight_decay=weight_decay)
    else:
        backbone_lr = trial.suggest_float("backbone_lr", 1e-5, 1e-3, log=True)
        encoder.train()
        for param in encoder.parameters():
            param.requires_grad = True
        optimizer = Adam([
            {'params': encoder.parameters(), 'lr': backbone_lr},
            {'params': head.parameters(), 'lr': head_lr}
        ], weight_decay=weight_decay)
        
    for epoch in range(epochs):
        head.train()
        if protocol == "finetune":
            encoder.train()
            
        for x, y_dict in train_loader:
            x = x.to(device)
            y = y_dict[task].to(device)
            
            optimizer.zero_grad()
            features = encoder(x)
            logits = head(features)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            
        head.eval()
        encoder.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for x, y_dict in val_loader:
                x = x.to(device)
                y = y_dict[task].to(device)
                features = encoder(x)
                logits = head(features)
                preds = logits.argmax(dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)
                
        accuracy = correct / max(total, 1)
        
        # Report accuracy for MedianPruner
        trial.report(accuracy, epoch)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()
            
    return accuracy

def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)
    
    config = DataConfig()
    dataloaders = get_dataloaders(config)
    if dataloaders is None or dataloaders[1] is None:
        logger.error("Failed to get dataloaders or labeled data is empty.")
        return
        
    _, train_loader, val_loader = dataloaders
    
    checkpoint_path = "checkpoints/simclr_resnet18_epoch_100.pt"
    if not os.path.exists(checkpoint_path):
        logger.warning("Checkpoint not found at %s. Ensure Phase 2 is complete.", checkpoint_path)
        return
        
    tasks = ["motion", "depth", "exposure"]
    protocols = ["linear", "finetune"]
    
    results = []
    best_params = {}
    
    for protocol in protocols:
        best_params[protocol] = {}
        for task in tasks:
            logger.info("🔄 [Optuna] Starting sweep for task: %s, protocol: %s", task, protocol)
            study = optuna.create_study(direction="maximize", pruner=MedianPruner())
            study.optimize(
                lambda t: objective(t, train_loader, val_loader, task, protocol, device, checkpoint_path),
                n_trials=20
            )
            
            best_acc = study.best_value
            logger.info("✅ [Optuna] Best Acc for %s (%s): %.4f", task, protocol, best_acc)
            
            best_params[protocol][task] = study.best_params
            results.append({
                "Model": "SimCLR",
                "Task": task,
                "Protocol": protocol,
                "Accuracy": best_acc
            })
            
    os.makedirs("logs", exist_ok=True)
    df = pd.DataFrame(results)
    df.to_csv("logs/results_table_finetune_simclr.csv", index=False)
    
    with open("logs/optuna_best_params_simclr.json", "w") as f:
        json.dump(best_params, f, indent=4)
        
    logger.info("Saved results and best params to logs/")

if __name__ == "__main__":
    main()
