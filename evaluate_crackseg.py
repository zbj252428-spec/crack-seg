"""Evaluate a saved DMC-TopoNet checkpoint on one chosen data split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader

from crackseg_research.data import CrackPolygonDataset, read_dataset_config
from crackseg_research.losses import batch_metrics
from crackseg_research.model import build_model


def main():
    parser = argparse.ArgumentParser(description="Evaluate DMC-TopoNet without training")
    parser.add_argument("--data", default="datasets/crack-seg.yaml")
    parser.add_argument("--checkpoint", default="runs/dmc_toponet/best.pt")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--output", default="runs/dmc_toponet/evaluation")
    args = parser.parse_args()

    device = torch.device(args.device)
    config = read_dataset_config(args.data)
    dataset = CrackPolygonDataset(config, args.split, augment=False)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=device.type == "cuda",
                        persistent_workers=args.workers > 0)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    variant = checkpoint.get("args", {}).get("variant", "full")
    model = build_model(variant).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    sums = {k: 0.0 for k in ("dice", "iou", "precision", "recall", "cldice")}
    count = 0
    output_dir = Path(args.output)
    if args.save_predictions:
        pred_dir = output_dir / f"{args.split}_masks"
        pred_dir.mkdir(parents=True, exist_ok=True)
    image_index = 0
    with torch.inference_mode():
        for images, masks in loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(images)["mask"]
            metrics = batch_metrics(logits, masks, threshold=args.threshold)
            n = images.shape[0]
            for key, values in metrics.items():
                sums[key] += float(values.sum())
            count += n
            if args.save_predictions:
                predictions = (logits.sigmoid() >= args.threshold).cpu().numpy()[:, 0]
                for local_idx, binary_mask in enumerate(predictions):
                    source = dataset.images[image_index + local_idx]
                    Image.fromarray((binary_mask * 255).astype("uint8")).save(pred_dir / f"{source.stem}.png")
            image_index += n
    results = {"split": args.split, "images": count, "threshold": args.threshold,
               "checkpoint": str(Path(args.checkpoint)),
               "metrics": {key: value / max(count, 1) for key, value in sums.items()}}
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / f"{args.split}_metrics.json"
    result_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

