import os
import json
import logging
import csv
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
import optuna
from optuna.pruners import MedianPruner

from modules.data.config import DataConfig
from modules.data import get_dataloaders
from modules.backbone import get_backbone

# Configure optuna logger
optuna.logging.set_verbosity(optuna.logging.WARNING)

class ExactFormatter(logging.Formatter):
    def format(self, record):
        dt = datetime.fromtimestamp(record.created).strftime('%Y-%m-%d %H:%M:%S')
        return f"[{dt}] {record.levelname}: {record.getMessage()}"

logger = logging.getLogger("train_scratch_vit")
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
handler.setFormatter(ExactFormatter())
# prevent duplicate logs
if not logger.handlers:
    logger.addHandler(handler)
logger.propagate = False

def set_seed(seed: int = 42) -> None:
    """Set all random seeds for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    import numpy as np
    import random
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

class ViTFinetuneHead(nn.Module):
    def __init__(self, encoder: nn.Module, num_classes: int, dropout_prob: float):
        super().__init__()
        self.encoder = encoder
        self.embed_dim = getattr(encoder, 'embed_dim', 192)
        self.head = nn.Sequential(
            nn.Dropout(dropout_prob),
            nn.Linear(self.embed_dim, num_classes)
        )

    def forward(self, x):
        features = self.encoder(x)
        return self.head(features)

def get_parameter_groups(model: nn.Module, backbone_lr: float, weight_decay: float, llrd_decay: float, head_lr: float, protocol: str):
    num_layers = len(model.encoder.blocks) if hasattr(model.encoder, 'blocks') else 12
    max_layer = num_layers + 1
    
    parameter_groups = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
            
        if name.startswith('head'):
            lr = head_lr
        else:
            if protocol == "linear":
                continue 
            
            if name.startswith('encoder.cls_token') or name.startswith('encoder.pos_embed') or name.startswith('encoder.patch_embed'):
                depth = 0
            elif name.startswith('encoder.blocks.'):
                try:
                    depth = int(name.split('.')[2]) + 1
                except ValueError:
                    depth = 0
            elif name.startswith('encoder.norm.'):
                depth = max_layer
            else:
                depth = 0
            
            lr = backbone_lr * (llrd_decay ** (max_layer - depth))
            
        # No weight decay for biases and norm parameters
        if len(param.shape) == 1 or name.endswith('.bias'):
            wd = 0.0
        else:
            wd = weight_decay
            
        parameter_groups.append({
            'params': [param],
            'lr': lr,
            'weight_decay': wd
        })
        
    return parameter_groups

def objective(trial: optuna.Trial, protocol: str, task: str, train_loader, val_loader, device, num_classes: int, trial_num: int):
    # Search space per the spec
    head_lr = trial.suggest_float("head_lr", 1e-4, 1e-1, log=True)
    backbone_lr = trial.suggest_float("backbone_lr", 1e-6, 5e-4, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-4, 1e-1, log=True)
    dropout = trial.suggest_float("dropout", 0.2, 0.6)
    label_smoothing = trial.suggest_float("label_smoothing", 0.0, 0.2)
    llrd_decay = trial.suggest_float("llrd_decay", 0.6, 0.9)
    epochs = trial.suggest_categorical("epochs", [10, 30, 50])
    
    params_dict = {
        "head_lr": f"{head_lr:.2e}",
        "backbone_lr": f"{backbone_lr:.2e}",
        "weight_decay": f"{weight_decay:.2e}",
        "dropout": f"{dropout:.2f}",
        "label_smoothing": f"{label_smoothing:.2f}",
        "llrd_decay": f"{llrd_decay:.2f}",
        "epochs": epochs
    }
    logger.info(f"[Trial {trial_num}/20] Testing params: {params_dict}")

    # For Scratch-ViT, initialized with random weights
    encoder = get_backbone("vit_tiny", pretrained=False)
        
    if protocol == "linear":
        for param in encoder.parameters():
            param.requires_grad = False
    
    model = ViTFinetuneHead(encoder, num_classes, dropout).to(device)
    
    param_groups = get_parameter_groups(model, backbone_lr, weight_decay, llrd_decay, head_lr, protocol)
    optimizer = optim.AdamW(param_groups)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    
    best_val_acc = 0.0
    for epoch in range(1, epochs + 1):
        if protocol == "finetune":
            model.encoder.train()
        else:
            model.encoder.eval()
        model.head.train()
        
        total_loss = 0.0
        for x, y_dict in train_loader:
            x = x.to(device)
            y = y_dict[task].to(device)
            
            optimizer.zero_grad()
            if protocol == "linear":
                with torch.no_grad():
                    features = model.encoder(x)
                logits = model.head(features)
            else:
                logits = model(x)
                
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x.size(0)
            
        train_loss = total_loss / len(train_loader.dataset)
        
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for x, y_dict in val_loader:
                x = x.to(device)
                y = y_dict[task].to(device)
                out = model(x)
                preds = out.argmax(dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)
                
        val_acc = correct / total if total > 0 else 0.0
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            
        logger.info(f"[Trial {trial_num}] Epoch {epoch:02d}/{epochs:02d} | Train Loss: {train_loss:.2f} | Val Acc: {val_acc*100:.1f}%")
        
        trial.report(val_acc, epoch)
        if trial.should_prune():
            raise optuna.TrialPruned()
            
    return best_val_acc

def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)
    
    os.makedirs("logs", exist_ok=True)
    
    config = DataConfig()
    _, train_loader, val_loader = get_dataloaders(config)
    
    tasks = {
        "motion": 5,
        "depth": 3,
        "exposure": 2
    }
    protocols = ["linear", "finetune"]
    
    best_params_all = {"linear": {}, "finetune": {}}
    results = []
    
    for protocol in protocols:
        logger.info(f"=== Starting Evaluation Phase: {protocol} ===")
        for task, num_classes in tasks.items():
            logger.info(f"--- Task: {task} ---")
            
            pruner = MedianPruner(n_warmup_steps=5)
            study = optuna.create_study(direction="maximize", pruner=pruner)
            
            trial_counter = [1]
            def objective_wrapper(trial):
                acc = objective(trial, protocol, task, train_loader, val_loader, device, num_classes, trial_counter[0])
                trial_counter[0] += 1
                return acc
                
            study.optimize(objective_wrapper, n_trials=20)
            
            best_acc = study.best_value
            best_params = study.best_params
            best_params_all[protocol][task] = best_params
            
            logger.info(f"--- Best {task} {protocol} Accuracy: {best_acc*100:.1f}% ---")
            
            results.append(["Scratch-ViT", protocol, task, best_acc])
            
    with open("logs/optuna_best_params_vit_scratch.json", "w") as f:
        json.dump(best_params_all, f, indent=4)
        
    csv_path = "logs/results_table_finetune_vit_scratch.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model_name", "protocol", "task", "validation_accuracy"])
        writer.writerows(results)
    
    logger.info("Saved Optuna results to JSON and CSV.")

if __name__ == "__main__":
    main()
