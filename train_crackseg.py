"""Train DMC-TopoNet. The test split is intentionally never loaded here."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from crackseg_research.data import CrackPolygonDataset, read_dataset_config
from crackseg_research.losses import CrackTopologyLoss, batch_metrics
from crackseg_research.model import build_model


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None, amp=False):
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    metric_sums = {k: 0.0 for k in ("dice", "iou", "precision", "recall", "cldice")}
    sample_count = 0
    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                outputs = model(images)
            # Keep morphology and loss reductions in FP32 for stable thin structures.
            loss, _ = criterion(outputs, masks)
            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
        n = images.shape[0]
        loss_sum += float(loss.detach()) * n
        metrics = batch_metrics(outputs["mask"].detach(), masks)
        for key, value in metrics.items():
            metric_sums[key] += float(value.sum())
        sample_count += n
    result = {"loss": loss_sum / max(sample_count, 1)}
    result.update({k: v / max(sample_count, 1) for k, v in metric_sums.items()})
    return result


def main():
    parser = argparse.ArgumentParser(description="Train topology-aware crack segmentation model")
    parser.add_argument("--data", default="datasets/crack-seg.yaml")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", default="runs/dmc_toponet")
    parser.add_argument("--skeleton-iterations", type=int, default=10)
    parser.add_argument("--variant", choices=("full", "unet", "no_direction", "no_attention", "no_topology"), default="full")
    args = parser.parse_args()

    seed_everything(args.seed)
    data_config = read_dataset_config(args.data)
    train_set = CrackPolygonDataset(data_config, "train", augment=True)
    val_set = CrackPolygonDataset(data_config, "val", augment=False)
    device = torch.device(args.device)
    use_amp = device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    pin_memory = device.type == "cuda"
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=pin_memory,
                              persistent_workers=args.workers > 0, drop_last=False)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=pin_memory,
                            persistent_workers=args.workers > 0)
    model = build_model(args.variant).to(device)
    criterion = CrackTopologyLoss(args.skeleton_iterations, args.variant)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    history_path = output_dir / "history.csv"
    best_score = -1.0
    stale_epochs = 0
    fields = ["epoch", "lr", "train_loss", "train_dice", "train_cldice", "val_loss", "val_dice", "val_iou", "val_precision", "val_recall", "val_cldice", "selection_score"]
    with history_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            train_metrics = run_epoch(model, train_loader, criterion, device, optimizer, scaler, use_amp)
            val_metrics = run_epoch(model, val_loader, criterion, device, amp=use_amp)
            scheduler.step()
            # Balance region overlap and skeleton continuity when selecting a checkpoint.
            selection_score = 0.5 * val_metrics["dice"] + 0.5 * val_metrics["cldice"]
            row = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"],
                   "train_loss": train_metrics["loss"], "train_dice": train_metrics["dice"],
                   "train_cldice": train_metrics["cldice"], "val_loss": val_metrics["loss"],
                   "val_dice": val_metrics["dice"], "val_iou": val_metrics["iou"],
                   "val_precision": val_metrics["precision"], "val_recall": val_metrics["recall"],
                   "val_cldice": val_metrics["cldice"], "selection_score": selection_score}
            writer.writerow(row)
            f.flush()
            state = {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "score": selection_score, "metrics": val_metrics, "args": vars(args)}
            torch.save(state, output_dir / "last.pt")
            if selection_score > best_score:
                best_score = selection_score
                stale_epochs = 0
                torch.save(state, output_dir / "best.pt")
            else:
                stale_epochs += 1
            print(f"[{epoch:03d}/{args.epochs}] train loss={train_metrics['loss']:.4f} "
                  f"val Dice={val_metrics['dice']:.4f} IoU={val_metrics['iou']:.4f} "
                  f"clDice={val_metrics['cldice']:.4f} score={selection_score:.4f}", flush=True)
            if stale_epochs >= args.patience:
                print(f"Early stopping at epoch {epoch}; best score={best_score:.4f}")
                break
    summary = {"best_selection_score": best_score, "train_images": len(train_set),
               "validation_images": len(val_set), "test_used_during_training": False,
               "data_yaml": str(data_config["_yaml_path"]), "arguments": vars(args)}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Training complete. Best checkpoint: {output_dir / 'best.pt'}")


if __name__ == "__main__":
    main()

