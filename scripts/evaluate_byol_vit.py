import os
import sys
import copy
import csv
import json
import logging
import optuna
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from modules.data.config import DataConfig
from modules.data.dataloader import get_dataloaders
from modules.ssl import get_encoder

NUM_CLASSES = {
    "motion": 5,
    "depth": 3,
    "exposure": 2
}

class OptunaLogger:
    def __init__(self):
        self.logger = logging.getLogger("evaluate_byol_vit")
        self.logger.setLevel(logging.INFO)
        if not self.logger.handlers:
            handler = logging.StreamHandler(sys.stdout)
            formatter = logging.Formatter("[%(asctime)s] %(levelname)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            
    def info(self, msg):
        self.logger.info(msg)

logger = OptunaLogger()

def set_seed(seed: int = 42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    import numpy as np
    import random
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

class ViTEvaluationHead(nn.Module):
    def __init__(self, embed_dim, num_classes, dropout_rate):
        super().__init__()
        self.dropout = nn.Dropout(dropout_rate)
        self.linear = nn.Linear(embed_dim, num_classes)
        
    def forward(self, x):
        x = self.dropout(x)
        return self.linear(x)

def get_vit_parameter_groups(model_encoder, head, backbone_lr, head_lr, weight_decay, llrd_decay):
    param_groups = []
    
    # Head parameters
    param_groups.append({
        "params": head.parameters(),
        "lr": head_lr,
        "weight_decay": weight_decay
    })
    
    if backbone_lr is None:
        return param_groups
        
    num_layers = 12
    for name, param in model_encoder.named_parameters():
        if not param.requires_grad:
            continue
            
        if "blocks" in name:
            try:
                layer_id = int(name.split("blocks.")[1].split(".")[0])
                layer_scale = llrd_decay ** (num_layers - layer_id)
            except:
                layer_scale = 1.0
        elif "pos_embed" in name or "cls_token" in name or "patch_embed" in name:
            layer_scale = llrd_decay ** num_layers
        else:
            layer_scale = 1.0
            
        param_groups.append({
            "params": [param],
            "lr": backbone_lr * layer_scale,
            "weight_decay": weight_decay
        })
    return param_groups

def evaluate_trial(trial, encoder, train_loader, val_loader, protocol, task, device):
    head_lr = trial.suggest_float("head_lr", 1e-4, 1e-1, log=True)
    if protocol == "finetune":
        backbone_lr = trial.suggest_float("backbone_lr", 1e-6, 5e-4, log=True)
    else:
        backbone_lr = None
        
    weight_decay = trial.suggest_float("weight_decay", 1e-4, 1e-1, log=True)
    dropout = trial.suggest_float("dropout", 0.2, 0.6)
    label_smoothing = trial.suggest_float("label_smoothing", 0.0, 0.2)
    llrd_decay = trial.suggest_float("llrd_decay", 0.6, 0.9)
    epochs = trial.suggest_categorical("epochs", [10, 30, 50])
    
    trial_params = {
        "head_lr": head_lr,
        "backbone_lr": backbone_lr,
        "weight_decay": weight_decay,
        "dropout": dropout,
        "label_smoothing": label_smoothing,
        "llrd_decay": llrd_decay,
        "epochs": epochs
    }
    
    trial_num = trial.number + 1
    logger.info(f"[Trial {trial_num}/20] Testing params: {trial_params}")
    
    model_encoder = copy.deepcopy(encoder).to(device)
    
    if protocol == "linear":
        for param in model_encoder.parameters():
            param.requires_grad = False
    elif protocol == "finetune":
        for param in model_encoder.parameters():
            param.requires_grad = True
            
    embed_dim = model_encoder.embed_dim if hasattr(model_encoder, 'embed_dim') else 192
    num_classes = NUM_CLASSES[task]
    
    head = ViTEvaluationHead(embed_dim, num_classes, dropout).to(device)
    
    param_groups = get_vit_parameter_groups(model_encoder, head, backbone_lr, head_lr, weight_decay, llrd_decay)
    optimizer = optim.AdamW(param_groups)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    
    best_val_acc = 0.0
    
    for epoch in range(epochs):
        model_encoder.train()
        head.train()
        total_loss = 0.0
        batches = 0
        
        for inputs, targets in train_loader:
            inputs = inputs.to(device)
            y = targets[task].to(device)
            
            optimizer.zero_grad()
            if protocol == "linear":
                with torch.no_grad():
                    features = model_encoder(inputs)
            else:
                features = model_encoder(inputs)
                
            outputs = head(features)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            batches += 1
            
        avg_train_loss = total_loss / max(1, batches)
        
        model_encoder.eval()
        head.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs = inputs.to(device)
                y = targets[task].to(device)
                
                features = model_encoder(inputs)
                outputs = head(features)
                
                _, predicted = outputs.max(1)
                total += y.size(0)
                correct += predicted.eq(y).sum().item()
                
        val_acc = correct / total if total > 0 else 0.0
        val_acc_percent = val_acc * 100.0
        
        logger.info(f"[Trial {trial_num}] Epoch {epoch+1:02d}/{epochs} | Train Loss: {avg_train_loss:.2f} | Val Acc: {val_acc_percent:.1f}%")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            
        trial.report(val_acc, epoch)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()
            
    return best_val_acc

def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    config = DataConfig(batch_size=32)
    _, train_loader, val_loader = get_dataloaders(config)
    
    checkpoint_path = "checkpoints/byol_vit_tiny_epoch_200.pt"
    encoder = get_encoder("byol", checkpoint_path)
    
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    
    protocols = ["linear", "finetune"]
    tasks = ["motion", "depth", "exposure"]
    
    results = []
    best_params = {"linear": {}, "finetune": {}}
    
    for protocol in protocols:
        logger.info(f"=== Starting Evaluation Phase: {protocol} ===")
        for task in tasks:
            logger.info(f"--- Task: {task} ---")
            
            study = optuna.create_study(direction="maximize", pruner=optuna.pruners.MedianPruner(n_warmup_steps=5))
            
            def objective(trial):
                return evaluate_trial(trial, encoder, train_loader, val_loader, protocol, task, device)
                
            study.optimize(objective, n_trials=20)
            
            best_acc = study.best_value
            best_acc_percent = best_acc * 100.0
            
            logger.info(f"--- Best {task} {protocol} Accuracy: {best_acc_percent:.1f}% ---")
            
            best_params[protocol][task] = study.best_params
            results.append(["BYOL-ViT", protocol, task, f"{best_acc:.4f}"])
            
    os.makedirs("logs", exist_ok=True)
    json_path = "logs/optuna_best_params_vit_byol.json"
    with open(json_path, 'w') as f:
        json.dump(best_params, f, indent=4)
        
    csv_path = "logs/results_table_finetune_vit_byol.csv"
    with open(csv_path, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["model_name", "protocol", "task", "validation_accuracy"])
        writer.writerows(results)

if __name__ == "__main__":
    main()
