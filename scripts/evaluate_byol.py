import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import csv
import json
import logging
import optuna
from modules.data.config import DataConfig
from modules.data.dataloader import get_dataloaders
from modules.ssl import get_encoder

# Configuration for evaluation
NUM_CLASSES = {
    "motion": 5,
    "depth": 3,
    "exposure": 2
}
DEFAULT_EPOCHS = 10
DEFAULT_BATCH_SIZE = 32
DEFAULT_LR = 1e-3

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(name)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

def evaluate(encoder: nn.Module, train_loader: DataLoader, val_loader: DataLoader, protocol: str, task: str, trial=None, head_lr=DEFAULT_LR, backbone_lr=None, weight_decay=0.0, epochs=DEFAULT_EPOCHS) -> float:
    """Evaluate encoder using linear probing or full finetuning."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Clone encoder to avoid modifying the original across protocols
    import copy
    model_encoder = copy.deepcopy(encoder).to(device)
    
    if protocol == "linear":
        for param in model_encoder.parameters():
            param.requires_grad = False
    elif protocol == "finetune":
        for param in model_encoder.parameters():
            param.requires_grad = True
    else:
        raise ValueError(f"Unknown protocol: {protocol}")
        
    embed_dim = model_encoder.embed_dim if hasattr(model_encoder, 'embed_dim') else 512
    num_classes = NUM_CLASSES[task]
    
    head = nn.Linear(embed_dim, num_classes).to(device)
    
    # Setup optimizer
    if protocol == "linear":
        optimizer = optim.Adam(head.parameters(), lr=head_lr, weight_decay=weight_decay)
    else:
        blr = backbone_lr if backbone_lr is not None else head_lr * 0.1
        optimizer = optim.Adam([
            {"params": model_encoder.parameters(), "lr": blr},
            {"params": head.parameters(), "lr": head_lr}
        ], weight_decay=weight_decay)
        
    criterion = nn.CrossEntropyLoss()
    
    logger.info(f"🔄 [Finetune] Starting {protocol} for task {task} on {device} (Epochs: {epochs}, Head LR: {head_lr})...")
    
    # Training loop
    for epoch in range(epochs):
        model_encoder.train()
        head.train()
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
            
        # Optional: Pruning eval loop if trial is provided
        if trial is not None:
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
            val_accuracy = correct / total if total > 0 else 0.0
            trial.report(val_accuracy, epoch)
            if trial.should_prune():
                logger.info(f"⚠️ [Finetune] Trial pruned at epoch {epoch}")
                raise optuna.exceptions.TrialPruned()
            
    # Final Evaluation loop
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
            
    accuracy = correct / total if total > 0 else 0.0
    logger.info(f"✅ [Finetune] {protocol} for task {task} completed. Accuracy: {accuracy:.4f}")
    return accuracy

def main():
    torch.manual_seed(42)
    
    # Load Dataloaders
    config = DataConfig(batch_size=DEFAULT_BATCH_SIZE)
    unlabeled_loader, train_loader, val_loader = get_dataloaders(config)
    
    if train_loader is None or val_loader is None:
        logger.error("❌ [Finetune] Could not load labeled dataloaders.")
        return
        
    checkpoint_path = "checkpoints/byol_resnet18_epoch_200.pt"
    if not os.path.exists(checkpoint_path):
        logger.error(f"❌ [Finetune] Checkpoint not found at {checkpoint_path}")
        return
        
    encoder = get_encoder("byol", checkpoint_path)
    
    results = []
    best_params = {}
    
    # Optional setup for Optuna logger if desired
    optuna.logging.set_verbosity(optuna.logging.INFO)
    
    for protocol in ["linear", "finetune"]:
        best_params[protocol] = {}
        for task in ["motion", "depth", "exposure"]:
            def objective(trial):
                head_lr = trial.suggest_float("head_lr", 1e-4, 1e-1, log=True)
                if protocol == "finetune":
                    backbone_lr = trial.suggest_float("backbone_lr", 1e-5, 1e-3, log=True)
                else:
                    backbone_lr = None
                weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
                epochs = trial.suggest_categorical("epochs", [10, 30, 50])
                
                return evaluate(
                    encoder=encoder, 
                    train_loader=train_loader, 
                    val_loader=val_loader, 
                    protocol=protocol, 
                    task=task, 
                    trial=trial, 
                    head_lr=head_lr, 
                    backbone_lr=backbone_lr, 
                    weight_decay=weight_decay, 
                    epochs=epochs
                )
            
            logger.info(f"🔄 [Finetune] Starting Optuna study for {protocol} on task {task}...")
            study = optuna.create_study(direction="maximize", pruner=optuna.pruners.MedianPruner())
            try:
                study.optimize(objective, n_trials=20)
                best_acc = study.best_value
                best_params[protocol][task] = study.best_params
                results.append(["BYOL", task, protocol, f"{best_acc:.4f}"])
            except Exception as e:
                logger.error(f"❌ [Finetune] Study failed for {protocol} {task} — {e}", exc_info=True)
                
    # Write to CSV
    os.makedirs("logs", exist_ok=True)
    csv_path = "logs/results_table_finetune_byol.csv"
    
    with open(csv_path, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["Model", "Task", "Protocol", "Accuracy"])
        writer.writerows(results)
        
    # Write best params to JSON
    json_path = "logs/optuna_best_params_byol.json"
    with open(json_path, 'w') as f:
        json.dump(best_params, f, indent=4)
        
    logger.info(f"✅ [Finetune] Evaluation complete. Results saved to {csv_path} and {json_path}")

if __name__ == "__main__":
    main()
