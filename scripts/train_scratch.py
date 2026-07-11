import os
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import csv
import json
import logging
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import optuna
from optuna.pruners import MedianPruner

from modules.data.config import DataConfig
from modules.data import get_dataloaders
from modules.backbone import get_backbone

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)

def set_seed(seed: int = 42) -> None:
    """Set all random seeds for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def get_num_classes(train_loader, task: str) -> int:
    num_classes = 0
    for _, y_dict in train_loader:
        max_label = y_dict[task].max().item()
        if max_label + 1 > num_classes:
            num_classes = max_label + 1
    return max(num_classes, 2)

def objective(trial, protocol: str, task: str, train_loader, val_loader, device, num_classes: int) -> float:
    # 1. Sample hyperparameters
    head_lr = trial.suggest_float("head_lr", 1e-4, 1e-1, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
    epochs = trial.suggest_categorical("epochs", [10, 30, 50])
    
    backbone_lr = None
    if protocol == "finetune":
        backbone_lr = trial.suggest_float("backbone_lr", 1e-5, 1e-3, log=True)

    # 2. Setup model
    backbone = get_backbone("resnet18", pretrained=False).to(device)
    head = nn.Linear(backbone.embed_dim, num_classes).to(device)
    
    if protocol == "linear":
        for p in backbone.parameters():
            p.requires_grad = False
        optimizer = optim.Adam(head.parameters(), lr=head_lr, weight_decay=weight_decay)
    else:
        for p in backbone.parameters():
            p.requires_grad = True
        optimizer = optim.Adam([
            {"params": backbone.parameters(), "lr": backbone_lr, "weight_decay": weight_decay},
            {"params": head.parameters(), "lr": head_lr, "weight_decay": weight_decay}
        ])
        
    criterion = nn.CrossEntropyLoss()
    
    # 3. Train and Prune
    for epoch in range(epochs):
        if protocol == "finetune":
            backbone.train()
        else:
            backbone.eval()
        head.train()
        
        for x, y_dict in train_loader:
            x = x.to(device)
            y = y_dict[task].to(device)
            
            optimizer.zero_grad()
            if protocol == "linear":
                with torch.no_grad():
                    features = backbone(x)
            else:
                features = backbone(x)
                
            logits = head(features)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            
        # Eval
        backbone.eval()
        head.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for x, y_dict in val_loader:
                x = x.to(device)
                y = y_dict[task].to(device)
                features = backbone(x)
                logits = head(features)
                preds = logits.argmax(dim=-1)
                
                correct += (preds == y).sum().item()
                total += y.size(0)
                
        val_acc = correct / total if total > 0 else 0.0
        
        # Report for pruning
        trial.report(val_acc, epoch)
        if trial.should_prune():
            raise optuna.TrialPruned()

    return val_acc

def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)
    
    # Make optuna less verbose
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    
    config = DataConfig()
    try:
        _, train_l, val_l = get_dataloaders(config)
    except Exception as e:
        logger.error("Failed to load dataloaders: %s", e)
        return
        
    protocols = ["linear", "finetune"]
    tasks = ["motion", "depth", "exposure"]
    
    results = []
    best_params_all = {}
    
    for protocol in protocols:
        best_params_all[protocol] = {}
        for task in tasks:
            logger.info("🔍 [Optuna] Starting sweep for %s | %s...", protocol, task)
            num_classes = get_num_classes(train_l, task)
            
            study = optuna.create_study(
                direction="maximize", 
                pruner=MedianPruner()
            )
            
            study.optimize(
                lambda trial: objective(trial, protocol, task, train_l, val_l, device, num_classes),
                n_trials=20
            )
            
            best_acc = study.best_value
            best_params = study.best_params
            
            results.append(("Scratch", task, protocol, best_acc))
            best_params_all[protocol][task] = best_params
            
            logger.info("✅ [Optuna] Best Acc for %s | %s: %.4f", protocol, task, best_acc)
            
    os.makedirs("logs", exist_ok=True)
    
    # Write JSON
    json_path = "logs/optuna_best_params_scratch.json"
    with open(json_path, "w") as f:
        json.dump(best_params_all, f, indent=4)
        
    # Write CSV
    csv_path = "logs/results_table_finetune_scratch.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Model", "Task", "Protocol", "Accuracy"])
        for row in results:
            writer.writerow(row)
            
    logger.info("Saved Optuna results to %s and %s", json_path, csv_path)

if __name__ == "__main__":
    main()
