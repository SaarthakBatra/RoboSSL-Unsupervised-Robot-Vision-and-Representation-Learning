import os
import sys

# Ensure the root directory is in sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import logging
from typing import Dict, Optional
import random
import numpy as np
from dataclasses import dataclass
from modules.data import DataConfig, get_dataloaders
from modules.ssl import get_encoder
import optuna
import json

# Setup strict logging format
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger()

# Disable optuna's default info logging so we only see our strictly formatted logs
optuna.logging.set_verbosity(optuna.logging.WARNING)

def set_seed(seed: int = 42) -> None:
    """Set all random seeds for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def get_num_classes(loader, task: str) -> int:
    """Determine the number of classes for a task from the dataloader."""
    max_label = 0
    for _, y_dict in loader:
        max_label = max(max_label, y_dict[task].max().item())
    return max_label + 1

def evaluate_trial(
    trial: optuna.Trial,
    encoder_state_dict: dict,
    backbone_name: str,
    embed_dim: int,
    num_classes: int,
    task: str,
    protocol: str,
    train_loader,
    val_loader,
    device: torch.device
) -> float:
    """Evaluate a specific task using linear probe or full finetuning for an Optuna trial."""
    trial_num = trial.number + 1
    
    # Common hyperparameters
    head_lr = trial.suggest_float("head_lr", 1e-4, 1e-1, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-4, 1e-1, log=True)
    dropout = trial.suggest_float("dropout", 0.2, 0.6)
    label_smoothing = trial.suggest_float("label_smoothing", 0.0, 0.2)
    epochs = trial.suggest_categorical("epochs", [10, 30, 50])
    
    logger.info(f"[Trial {trial_num}/20] Testing params: {trial.params}")

    # We must instantiate a fresh encoder for each trial to avoid state leakage
    from modules.backbone import get_backbone
    encoder = get_backbone(backbone_name, pretrained=False)
    encoder.load_state_dict(encoder_state_dict)
    encoder.to(device)

    head = nn.Linear(embed_dim, num_classes).to(device)
    dropout_layer = nn.Dropout(dropout).to(device)

    if protocol == "linear":
        encoder.eval()
        for p in encoder.parameters():
            p.requires_grad = False
        optimizer = optim.Adam(head.parameters(), lr=head_lr, weight_decay=weight_decay)
    elif protocol == "finetune":
        encoder.train()
        for p in encoder.parameters():
            p.requires_grad = True
            
        backbone_lr = trial.suggest_float("backbone_lr", 1e-6, 5e-4, log=True)
        llrd_decay = trial.suggest_float("llrd_decay", 0.6, 0.9)
        
        # Apply ViT Layer-wise Learning Rate Decay (LLRD)
        if hasattr(encoder, 'blocks'):
            num_layers = len(encoder.blocks)
            param_groups = [
                {"params": head.parameters(), "lr": head_lr, "weight_decay": weight_decay},
                {"params": [p for n, p in encoder.named_parameters() if "blocks" not in n and p.requires_grad],
                 "lr": backbone_lr * (llrd_decay ** (num_layers + 1)),
                 "weight_decay": weight_decay}
            ]
            for i in range(num_layers):
                layer_lr = backbone_lr * (llrd_decay ** (num_layers - i))
                param_groups.append({
                    "params": encoder.blocks[i].parameters(),
                    "lr": layer_lr,
                    "weight_decay": weight_decay
                })
        else:
            param_groups = [
                {"params": encoder.parameters(), "lr": backbone_lr, "weight_decay": weight_decay},
                {"params": head.parameters(), "lr": head_lr, "weight_decay": weight_decay}
            ]
            
        optimizer = optim.Adam(param_groups)
    else:
        raise ValueError(f"Unknown protocol: {protocol}")

    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    for epoch in range(1, epochs + 1):
        if protocol == "linear":
            encoder.eval()
        else:
            encoder.train()
            
        head.train()
        dropout_layer.train()
        
        total_loss = 0.0
        steps = 0
        for x, y_dict in train_loader:
            x = x.to(device)
            y = y_dict[task].to(device)
            
            optimizer.zero_grad()
            if protocol == "linear":
                with torch.no_grad():
                    features = encoder(x)
            else:
                features = encoder(x)
                
            features = dropout_layer(features)
            logits = head(features)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            steps += 1
            
        avg_train_loss = total_loss / steps if steps > 0 else 0.0

        # Validation per epoch for pruning
        encoder.eval()
        head.eval()
        dropout_layer.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for x, y_dict in val_loader:
                x = x.to(device)
                y = y_dict[task].to(device)
                features = encoder(x)
                logits = head(features)
                preds = torch.argmax(logits, dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)
                
        accuracy = correct / total if total > 0 else 0.0
        
        logger.info(f"[Trial {trial_num}] Epoch {epoch:02d}/{epochs:02d} | Train Loss: {avg_train_loss:.2f} | Val Acc: {accuracy*100:.1f}%")
        
        trial.report(accuracy, epoch)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

    return accuracy

def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_config = DataConfig(batch_size=32)
    _, train_loader, val_loader = get_dataloaders(data_config)

    checkpoint_path = "checkpoints/mocov2_vit_tiny_epoch_100.pt"
    
    # Load encoder once just to get properties and state dict
    try:
        base_encoder = get_encoder("mocov2", checkpoint_path)
        encoder_state_dict = base_encoder.state_dict()
        embed_dim = base_encoder.embed_dim
        backbone_name = "vit_tiny"
    except Exception as e:
        logger.error(f"❌ Failed to load encoder: {e}", exc_info=True)
        return

    tasks = ["motion", "depth", "exposure"]
    protocols = ["linear", "finetune"]
    
    results = []
    best_params = {}

    for protocol in protocols:
        logger.info(f"=== Starting Evaluation Phase: {protocol.upper()} ===")
        for task in tasks:
            logger.info(f"--- Task: {task.upper()} ---")
            
            try:
                num_classes = get_num_classes(train_loader, task)
            except Exception as e:
                logger.warning(f"Could not determine classes for {task}. Defaulting to 2.")
                num_classes = 2
                
            study_name = f"{task}_{protocol}"
            study = optuna.create_study(
                direction="maximize", 
                pruner=optuna.pruners.MedianPruner(n_warmup_steps=5)
            )
            
            def objective(trial):
                return evaluate_trial(
                    trial, encoder_state_dict, backbone_name, embed_dim, 
                    num_classes, task, protocol, train_loader, val_loader, device
                )
                
            study.optimize(objective, n_trials=20)
            
            best_trial = study.best_trial
            best_acc = best_trial.value * 100
            
            logger.info(f"--- Best {task.upper()} {protocol.upper()} Accuracy: {best_acc:.1f}% ---")
            
            best_params[study_name] = best_trial.params
            
            results.append({
                "model_name": "MoCoV2-ViT",
                "protocol": protocol,
                "task": task,
                "validation_accuracy": best_trial.value
            })

    os.makedirs("logs", exist_ok=True)
    
    # Save best params
    params_path = "logs/optuna_best_params_vit_mocov2.json"
    with open(params_path, "w") as f:
        json.dump(best_params, f, indent=4)
        
    # Save results
    df = pd.DataFrame(results)
    csv_path = "logs/results_table_finetune_vit_mocov2.csv"
    df.to_csv(csv_path, index=False)

if __name__ == "__main__":
    main()
