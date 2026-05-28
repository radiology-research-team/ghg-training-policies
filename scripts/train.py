"""
Train a CNN on CheXpert with per-epoch carbon emission tracking.

Usage:
    python scripts/train.py --config configs/config.yaml --model resnet --seed 42
"""

import argparse
import os
import sys
import time
import csv

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
from codecarbon import OfflineEmissionsTracker
import yaml

from dataset import load_and_split_chexpert, CheXpertDataset, get_transforms, CHEXPERT_LABELS


def set_seed(seed):
    """Set all random seeds for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def build_model(model_name, num_labels=14, pretrained=True):
    """Build a pretrained CNN with a custom classification head."""
    import torchvision.models as models

    if model_name == "resnet":
        weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_labels)
    elif model_name == "densenet":
        weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.densenet121(weights=weights)
        model.classifier = nn.Linear(model.classifier.in_features, num_labels)
    elif model_name == "efficientnet":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_labels)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    return model


def masked_bce_loss(outputs, targets, masks):
    """Binary cross-entropy with masking for uncertain labels."""
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    loss = loss_fn(outputs, targets)
    loss = loss * masks  # Zero out uncertain labels
    # Mean over known labels only
    return loss.sum() / masks.sum().clamp(min=1)


def evaluate(model, dataloader, device, labels):
    """
    Evaluate model on a dataset split.

    Returns
    -------
    dict with keys: loss, macro_roc_auc, weighted_roc_auc, macro_precision,
    macro_recall, macro_f1, per_label (dict of per-label metrics)
    """
    model.eval()
    all_outputs, all_targets, all_masks = [], [], []
    total_loss = 0.0
    n_batches = 0

    with torch.no_grad():
        for images, targets, masks in dataloader:
            images = images.to(device)
            targets = targets.to(device)
            masks = masks.to(device)

            with autocast():
                outputs = model(images)
                loss = masked_bce_loss(outputs, targets, masks)

            total_loss += loss.item()
            n_batches += 1

            probs = torch.sigmoid(outputs).cpu().numpy()
            all_outputs.append(probs)
            all_targets.append(targets.cpu().numpy())
            all_masks.append(masks.cpu().numpy())

    all_outputs = np.concatenate(all_outputs, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    all_masks = np.concatenate(all_masks, axis=0)

    avg_loss = total_loss / max(n_batches, 1)

    # Per-label metrics
    per_label = {}
    aucs, precisions, recalls, f1s = [], [], [], []
    prevalences, n_samples_list, n_pos_list = [], [], []

    for i, label in enumerate(labels):
        mask_i = all_masks[:, i] == 1
        if mask_i.sum() == 0:
            continue

        y_true = all_targets[mask_i, i]
        y_prob = all_outputs[mask_i, i]
        y_pred = (y_prob >= 0.5).astype(float)

        n_samples = int(mask_i.sum())
        n_pos = int(y_true.sum())
        prevalence = n_pos / n_samples if n_samples > 0 else 0.0

        try:
            auc = roc_auc_score(y_true, y_prob)
        except ValueError:
            auc = 0.5

        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        per_label[label] = {
            "roc_auc": auc, "precision": prec, "recall": rec, "f1": f1,
            "n_samples": n_samples, "n_pos": n_pos, "prevalence": prevalence,
        }

        aucs.append(auc)
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
        prevalences.append(prevalence)

    # Macro (unweighted) and weighted averages
    macro_auc = np.mean(aucs) if aucs else 0.0
    macro_prec = np.mean(precisions) if precisions else 0.0
    macro_rec = np.mean(recalls) if recalls else 0.0
    macro_f1 = np.mean(f1s) if f1s else 0.0

    weights = np.array(prevalences)
    weights = weights / weights.sum() if weights.sum() > 0 else weights
    weighted_auc = np.average(aucs, weights=weights) if aucs else 0.0

    return {
        "loss": avg_loss,
        "macro_roc_auc": macro_auc,
        "weighted_roc_auc": weighted_auc,
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        "macro_f1": macro_f1,
        "per_label": per_label,
    }


def train_one_epoch(model, dataloader, optimizer, scaler, device):
    """Train for one epoch, return average loss."""
    model.train()
    total_loss = 0.0
    n_batches = 0

    for images, targets, masks in dataloader:
        images = images.to(device)
        targets = targets.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()

        with autocast():
            outputs = model(images)
            loss = masked_bce_loss(outputs, targets, masks)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


def main():
    parser = argparse.ArgumentParser(description="Train CheXpert model with carbon tracking")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML")
    parser.add_argument("--model", type=str, required=True,
                        choices=["resnet", "densenet", "efficientnet"])
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    model_name = args.model
    seed = args.seed
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Output directory
    run_name = f"{model_name}_seed{seed}"
    log_dir = os.path.join(cfg["output"]["log_dir"], run_name)
    carbon_dir = os.path.join(log_dir, "codecarbon")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(carbon_dir, exist_ok=True)

    print(f"=== Training {model_name} with seed {seed} ===")
    print(f"Device: {device}")
    print(f"Log dir: {log_dir}")

    # Set seed
    set_seed(seed)

    # Load data
    train_df, val_df, test_df = load_and_split_chexpert(
        data_root=cfg["data"]["data_root"],
        split_seed=cfg["data"]["split_seed"],
        train_ratio=cfg["data"]["train_ratio"],
        val_ratio=cfg["data"]["val_ratio"],
        filter_frontal=cfg["data"]["filter_frontal"],
    )

    transform = get_transforms(cfg["data"]["image_size"])
    labels = cfg["data"]["labels"]

    train_dataset = CheXpertDataset(train_df, cfg["data"]["data_root"], labels, transform)
    val_dataset = CheXpertDataset(val_df, cfg["data"]["data_root"], labels, transform)
    test_dataset = CheXpertDataset(test_df, cfg["data"]["data_root"], labels, transform)

    train_loader = DataLoader(train_dataset, batch_size=cfg["training"]["batch_size"],
                              shuffle=True, num_workers=cfg["training"]["num_workers"],
                              pin_memory=True, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=cfg["training"]["batch_size"],
                            shuffle=False, num_workers=cfg["training"]["num_workers"],
                            pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=cfg["training"]["batch_size"],
                             shuffle=False, num_workers=cfg["training"]["num_workers"],
                             pin_memory=True)

    # Build model
    model = build_model(model_name, num_labels=len(labels), pretrained=True)
    model = model.to(device)

    # Optimizer and scaler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    scaler = GradScaler()

    # CSV loggers
    epoch_csv = os.path.join(log_dir, "epoch_metrics.csv")
    perlabel_csv = os.path.join(log_dir, "per_label_metrics.csv")

    epoch_fields = [
        "model", "seed", "epoch", "train_loss", "val_loss", "test_loss",
        "co2_kg_cum", "gpu_hours_cum",
    ]
    overall_fields = [
        "model", "seed", "epoch", "split",
        "macro_roc_auc", "weighted_roc_auc", "macro_pr_auc",
        "macro_f1", "macro_precision", "macro_recall", "macro_accuracy",
        "co2_kg_cum",
    ]
    perlabel_fields = [
        "label", "roc_auc", "pr_auc", "accuracy", "f1", "precision", "recall",
        "n_samples", "n_pos", "prevalence", "model", "seed", "epoch", "split",
    ]

    with open(epoch_csv, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=epoch_fields).writeheader()
    with open(perlabel_csv, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=perlabel_fields).writeheader()

    # Cumulative trackers
    co2_kg_cum = 0.0
    gpu_start_time = time.time()

    n_epochs = cfg["training"]["epochs"]  # 21 = epochs 0-20

    for epoch in range(n_epochs):
        print(f"\n--- Epoch {epoch}/{n_epochs - 1} ---")

        # Start carbon tracker for this epoch
        tracker = OfflineEmissionsTracker(
            country_iso_code=cfg["carbon"]["country_iso_code"],
            output_dir=carbon_dir,
            log_level="error",
        )
        tracker.start()

        if epoch == 0:
            # Epoch 0: pretrained baseline, no training
            train_loss = None
            print("  Epoch 0: pretrained baseline (no training)")
        else:
            # Train one epoch
            train_loss = train_one_epoch(model, train_loader, optimizer, scaler, device)
            print(f"  Train loss: {train_loss:.6f}")

        # Evaluate on val and test
        val_metrics = evaluate(model, val_loader, device, labels)
        test_metrics = evaluate(model, test_loader, device, labels)

        print(f"  Val loss: {val_metrics['loss']:.6f}, "
              f"Val AUC: {val_metrics['macro_roc_auc']:.4f}")
        print(f"  Test AUC: {test_metrics['macro_roc_auc']:.4f}")

        # Stop carbon tracker
        epoch_emissions = tracker.stop()
        if epoch_emissions is not None:
            co2_kg_cum += epoch_emissions
        gpu_hours_cum = (time.time() - gpu_start_time) / 3600.0

        print(f"  CO2 cumulative: {co2_kg_cum * 1000:.3f} g, "
              f"GPU hours: {gpu_hours_cum:.4f}")

        # Log epoch-level metrics
        with open(epoch_csv, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=epoch_fields)
            writer.writerow({
                "model": model_name,
                "seed": seed,
                "epoch": epoch,
                "train_loss": train_loss if train_loss is not None else "",
                "val_loss": val_metrics["loss"],
                "test_loss": test_metrics["loss"],
                "co2_kg_cum": co2_kg_cum,
                "gpu_hours_cum": gpu_hours_cum,
            })

        # Log per-label metrics for val and test
        with open(perlabel_csv, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=perlabel_fields)
            for split_name, metrics in [("val", val_metrics), ("test", test_metrics)]:
                for label, lm in metrics["per_label"].items():
                    writer.writerow({
                        "label": label,
                        "roc_auc": lm["roc_auc"],
                        "pr_auc": "",  # Can be added if needed
                        "accuracy": "",
                        "f1": lm["f1"],
                        "precision": lm["precision"],
                        "recall": lm["recall"],
                        "n_samples": lm["n_samples"],
                        "n_pos": lm["n_pos"],
                        "prevalence": lm["prevalence"],
                        "model": model_name,
                        "seed": seed,
                        "epoch": epoch,
                        "split": split_name,
                    })

        # Save checkpoint
        checkpoint_path = os.path.join(log_dir, f"checkpoint_epoch{epoch}.pt")
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": val_metrics["loss"],
            "test_macro_auc": test_metrics["macro_roc_auc"],
            "co2_kg_cum": co2_kg_cum,
        }, checkpoint_path)

    print(f"\n=== Training complete: {model_name}, seed {seed} ===")
    print(f"Total CO2: {co2_kg_cum * 1000:.3f} g")
    print(f"Total GPU hours: {gpu_hours_cum:.4f}")


if __name__ == "__main__":
    main()
