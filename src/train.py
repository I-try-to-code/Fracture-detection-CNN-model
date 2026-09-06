"""
Training and Validation Engine with Weights & Biases (W&B) Logging
"""
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import yaml
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from tqdm import tqdm
import wandb

from src.dataset import get_dataloaders
from src.models import get_baseline_cnn, get_transfer_model
from src.utils import set_seed, compute_medical_metrics, save_checkpoint

def load_config(config_path):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def train_one_epoch(model, dataloader, criterion, optimizer, scaler, device, use_amp=True, label_smoothing=0.0):
    model.train()
    running_loss = 0.0
    all_targets = []
    all_probs = []
    
    pbar = tqdm(dataloader, desc="Training", leave=False)
    for images, targets in pbar:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        
        # Apply label smoothing to training targets if enabled
        if label_smoothing > 0.0:
            loss_targets = targets * (1.0 - label_smoothing) + 0.5 * label_smoothing
        else:
            loss_targets = targets
        
        optimizer.zero_grad(set_to_none=True)
        
        if use_amp and device.type == "cuda":
            with torch.amp.autocast("cuda"):
                logits = model(images)
                loss = criterion(logits, loss_targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss = criterion(logits, loss_targets)
            loss.backward()
            optimizer.step()
            
        probs = torch.sigmoid(logits).detach().cpu().numpy()
        running_loss += loss.item() * images.size(0)
        
        all_targets.extend(targets.cpu().numpy().flatten())
        all_probs.extend(probs.flatten())
        
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})
        
    epoch_loss = running_loss / len(dataloader.dataset)
    metrics = compute_medical_metrics(all_targets, all_probs)
    metrics["loss"] = epoch_loss
    return metrics

def evaluate(model, dataloader, criterion, device, use_amp=True, desc="Validation"):
    model.eval()
    running_loss = 0.0
    all_targets = []
    all_probs = []
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc=desc, leave=False)
        for images, targets in pbar:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            
            if use_amp and device.type == "cuda":
                with torch.amp.autocast("cuda"):
                    logits = model(images)
                    loss = criterion(logits, targets)
            else:
                logits = model(images)
                loss = criterion(logits, targets)
                
            probs = torch.sigmoid(logits).cpu().numpy()
            running_loss += loss.item() * images.size(0)
            
            all_targets.extend(targets.cpu().numpy().flatten())
            all_probs.extend(probs.flatten())
            
    eval_loss = running_loss / len(dataloader.dataset)
    metrics = compute_medical_metrics(all_targets, all_probs)
    metrics["loss"] = eval_loss
    return metrics

def main(config_path="configs/baseline_cnn.yaml", use_wandb_offline=False):
    cfg_file = PROJECT_ROOT / config_path if not Path(config_path).is_absolute() else Path(config_path)
    cfg = load_config(cfg_file)
    
    seed = cfg["training"].get("seed", 42)
    set_seed(seed)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=======================================================")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU Multi-Core'})")
    print(f"Experiment: {cfg['experiment']['name']}")
    print(f"Model: {cfg['model']['architecture']} (Pretrained: {cfg['model'].get('pretrained', False)})")
    print(f"=======================================================\n", flush=True)
    
    # 3. Data Loaders (Dynamic Augmentation for Train, In-Memory RAM for Val/Test)
    proc_dir = PROJECT_ROOT / "data" / "processed"
    batch_size = cfg["data"]["batch_size"]
    image_size = cfg["data"]["image_size"]
    dynamic_train = cfg["data"].get("dynamic_train", True)
    
    dataset_prefix = cfg["data"].get("dataset_prefix", "")
    print(f"Loading datasets (Dynamic Augmentation: {dynamic_train}, Prefix: '{dataset_prefix}')...", flush=True)
    train_loader, val_loader, test_loader = get_dataloaders(
        processed_dir=proc_dir,
        batch_size=batch_size,
        num_workers=cfg["data"].get("num_workers", 0),
        image_size=image_size,
        dynamic_train=dynamic_train,
        prefix=dataset_prefix
    )
    print("Train, Validation, and Test loaders initialized successfully!\n", flush=True)
    
    # 4. Model Architecture (Baseline or Transfer Learning)
    model_arch = cfg["model"]["architecture"].lower()
    pretrained = cfg["model"].get("pretrained", False)
    freeze_backbone = cfg["model"].get("freeze_backbone", False)
    dropout = float(cfg["model"].get("dropout", 0.3))
    
    if model_arch == "baseline_cnn":
        model = get_baseline_cnn()
    elif "resnet" in model_arch or "efficientnet" in model_arch:
        model = get_transfer_model(
            architecture=model_arch,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
            dropout=dropout
        )
    else:
        raise ValueError(f"Unknown architecture: {model_arch}")
        
    model = model.to(device)
    
    # 5. Loss, Optimizer, Scheduler, Mixed Precision
    criterion = nn.BCEWithLogitsLoss()
    lr = float(cfg["training"]["learning_rate"])
    weight_decay = float(cfg["training"].get("weight_decay", 1e-4))
    
    # Filter for trainable parameters only (in case backbone is frozen)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    epochs = cfg["training"]["epochs"]
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    
    use_amp = cfg["training"].get("use_amp", True)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and device.type == "cuda"))
    
    # 6. Weights & Biases Initialization
    if use_wandb_offline or os.environ.get("WANDB_MODE") == "offline":
        os.environ["WANDB_MODE"] = "offline"
        
    try:
        run = wandb.init(
            project=cfg["experiment"]["project"],
            name=cfg["experiment"]["name"],
            tags=cfg["experiment"].get("tags", []),
            notes=cfg["experiment"].get("notes", ""),
            config={
                **cfg["data"],
                **cfg["model"],
                **cfg["training"],
                "device": str(device)
            },
            reinit=True
        )
        print(f"W&B initialized! Run: {cfg['experiment']['name']}", flush=True)
    except Exception as e:
        print(f"[W&B Note] Offline mode: {e}", flush=True)
        os.environ["WANDB_MODE"] = "offline"
        run = wandb.init(
            project=cfg["experiment"]["project"],
            name=cfg["experiment"]["name"],
            config={**cfg["data"], **cfg["model"], **cfg["training"]},
            reinit=True
        )
        
    # 7. Checkpointing setup
    checkpoint_dir = PROJECT_ROOT / "checkpoints" / cfg["experiment"]["name"]
    best_val_auc = 0.0
    
    print(f"\nStarting training for {epochs} epochs...\n", flush=True)
    print(f"{'Epoch':^7}|{'Train Loss':^12}|{'Train Sens':^12}|{'Val Loss':^12}|{'Val Sens':^12}|{'Val Spec':^12}|{'Val ROC-AUC':^13}|{'LR':^9}", flush=True)
    print("-" * 95, flush=True)
    
    # 8. Main Epoch Loop
    for epoch in range(1, epochs + 1):
        current_lr = optimizer.param_groups[0]["lr"]
        
        label_smoothing = float(cfg["training"].get("label_smoothing", 0.0))
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, use_amp=use_amp, label_smoothing=label_smoothing
        )
        val_metrics = evaluate(
            model, val_loader, criterion, device, use_amp=use_amp, desc="Validation"
        )
        
        scheduler.step()
        
        # Log to console
        print(f"{epoch:^7}|"
              f"{train_metrics['loss']:^12.4f}|"
              f"{train_metrics['sensitivity']:^12.4f}|"
              f"{val_metrics['loss']:^12.4f}|"
              f"{val_metrics['sensitivity']:^12.4f}|"
              f"{val_metrics['specificity']:^12.4f}|"
              f"{val_metrics['roc_auc']:^13.4f}|"
              f"{current_lr:^9.6f}", flush=True)
              
        # Log to W&B
        wandb.log({
            "epoch": epoch,
            "learning_rate": current_lr,
            "train/loss": train_metrics["loss"],
            "train/accuracy": train_metrics["accuracy"],
            "train/sensitivity": train_metrics["sensitivity"],
            "train/specificity": train_metrics["specificity"],
            "train/precision": train_metrics["precision"],
            "train/f1": train_metrics["f1"],
            "train/roc_auc": train_metrics["roc_auc"],
            "val/loss": val_metrics["loss"],
            "val/accuracy": val_metrics["accuracy"],
            "val/sensitivity": val_metrics["sensitivity"],
            "val/specificity": val_metrics["specificity"],
            "val/precision": val_metrics["precision"],
            "val/f1": val_metrics["f1"],
            "val/roc_auc": val_metrics["roc_auc"]
        })
        
        # Checkpoint Best Model based on Validation ROC-AUC
        is_best = val_metrics["roc_auc"] > best_val_auc
        if is_best:
            best_val_auc = val_metrics["roc_auc"]
            
        save_checkpoint({
            "epoch": epoch,
            "architecture": model_arch,
            "state_dict": model.state_dict(),
            "best_val_auc": best_val_auc,
            "optimizer": optimizer.state_dict(),
            "config": cfg
        }, is_best=is_best, checkpoint_dir=checkpoint_dir)
        
    print("\n" + "=" * 70, flush=True)
    print(f"Training completed! Best Validation ROC-AUC: {best_val_auc:.4f}", flush=True)
    
    # 9. Final Test Set Evaluation using the Best Checkpoint
    print("\nEvaluating Best Model Checkpoint on Unseen TEST SET...", flush=True)
    best_model_path = checkpoint_dir / "best_model.pth"
    if best_model_path.exists():
        checkpoint = torch.load(best_model_path, map_location=device)
        model.load_state_dict(checkpoint["state_dict"])
        
    test_metrics = evaluate(model, test_loader, criterion, device, use_amp=use_amp, desc="Testing")
    print("\n" + "=" * 70, flush=True)
    print(f"           FINAL TEST SET BENCHMARK: {cfg['experiment']['name'].upper()}        ", flush=True)
    print("=" * 70, flush=True)
    print(f"   Accuracy:            {test_metrics['accuracy'] * 100:.2f}%", flush=True)
    print(f"   Sensitivity (Recall): {test_metrics['sensitivity'] * 100:.2f}% (Fracture detection rate)", flush=True)
    print(f"   Specificity:         {test_metrics['specificity'] * 100:.2f}% (Normal detection rate)", flush=True)
    print(f"   Precision:           {test_metrics['precision'] * 100:.2f}%", flush=True)
    print(f"   F1-Score:            {test_metrics['f1']:.4f}", flush=True)
    print(f"   ROC-AUC:             {test_metrics['roc_auc']:.4f}", flush=True)
    print(f"   True Positives (TP): {test_metrics['tp']}", flush=True)
    print(f"   False Negatives (FN):{test_metrics['fn']} (Missed Fractures)", flush=True)
    print(f"   False Positives (FP):{test_metrics['fp']}", flush=True)
    print(f"   True Negatives (TN): {test_metrics['tn']}", flush=True)
    print("=" * 70, flush=True)
    
    wandb.summary["test/accuracy"] = test_metrics["accuracy"]
    wandb.summary["test/sensitivity"] = test_metrics["sensitivity"]
    wandb.summary["test/specificity"] = test_metrics["specificity"]
    wandb.summary["test/precision"] = test_metrics["precision"]
    wandb.summary["test/f1"] = test_metrics["f1"]
    wandb.summary["test/roc_auc"] = test_metrics["roc_auc"]
    wandb.summary["test/false_negatives"] = test_metrics["fn"]
    wandb.summary["test/false_positives"] = test_metrics["fp"]
    wandb.finish()
    
    return test_metrics

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Fracture Detection Model")
    parser.add_argument("--config", type=str, default="configs/baseline_cnn.yaml")
    parser.add_argument("--offline", action="store_true", help="Run W&B in offline mode")
    args = parser.parse_args()
    
    main(config_path=args.config, use_wandb_offline=args.offline)
