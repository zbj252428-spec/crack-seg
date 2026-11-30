"""Predict the test split and save crack masks plus visual comparisons.

Each comparison image contains three panels: the original image, the predicted
crack mask overlaid in red, and the binary prediction mask.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from crackseg_research.data import CrackPolygonDataset, read_dataset_config
from crackseg_research.model import build_model


def make_overlay(image: Image.Image, mask: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Blend red into predicted crack pixels while leaving the rest unchanged."""
    original = np.asarray(image.convert("RGB"), dtype=np.float32)
    overlay = original.copy()
    red = np.zeros_like(original)
    red[..., 0] = 255
    overlay[mask] = (1.0 - alpha) * original[mask] + alpha * red[mask]
    return Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))


def make_comparison(image: Image.Image, overlay: Image.Image,
                    mask: Image.Image) -> Image.Image:
    """Create a simple left-to-right three-panel visualization."""
    image = image.convert("RGB")
    overlay = overlay.convert("RGB")
    mask = mask.convert("RGB")
    width, height = image.size
    canvas = Image.new("RGB", (width * 3, height), (32, 32, 32))
    canvas.paste(image, (0, 0))
    canvas.paste(overlay, (width, 0))
    canvas.paste(mask, (width * 2, 0))
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict crack masks on the test split and save visualizations."
    )
    parser.add_argument("--data", default="datasets/crack-seg.yaml",
                        help="Dataset YAML file.")
    parser.add_argument("--checkpoint", default="runs/dmc_toponet/best.pt",
                        help="Trained checkpoint, usually best.pt.")
    parser.add_argument("--output", default="runs/dmc_toponet/test_predictions",
                        help="Directory for visualizations and binary masks.")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Probability threshold used to mark crack pixels.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Inference device, for example cuda or cpu.")
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not 0.0 <= args.threshold <= 1.0:
        raise ValueError("--threshold must be between 0 and 1.")

    device = torch.device(args.device)
    config = read_dataset_config(args.data)
    dataset = CrackPolygonDataset(config, split="test", augment=False)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    variant = checkpoint.get("args", {}).get("variant", "full")
    model = build_model(variant).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    output_dir = Path(args.output)
    comparison_dir = output_dir / "comparisons"
    mask_dir = output_dir / "masks"
    comparison_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    with torch.inference_mode():
        for index in range(len(dataset)):
            image_tensor, _ = dataset[index]
            image_path = dataset.images[index]
            input_tensor = image_tensor.unsqueeze(0).to(device)

            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=(device.type == "cuda")):
                logits = model(input_tensor)["mask"]

            probability = logits.float().sigmoid()[0, 0].cpu().numpy()
            binary_mask = probability >= args.threshold

            with Image.open(image_path) as source:
                original = source.convert("RGB")
            # Model input and source image normally have the same size. Resize
            # predictions if a checkpoint or preprocessing change altered it.
            if binary_mask.shape != (original.height, original.width):
                binary_mask_image = Image.fromarray(binary_mask.astype(np.uint8) * 255)
                binary_mask_image = binary_mask_image.resize(original.size, Image.Resampling.NEAREST)
                binary_mask = np.asarray(binary_mask_image) > 0

            mask_image = Image.fromarray(binary_mask.astype(np.uint8) * 255, mode="L")
            overlay_image = make_overlay(original, binary_mask)
            comparison = make_comparison(original, overlay_image, mask_image)

            stem = image_path.stem
            mask_image.save(mask_dir / f"{stem}.png")
            comparison.save(comparison_dir / f"{stem}_comparison.jpg", quality=95)

            if (index + 1) % 25 == 0 or index + 1 == len(dataset):
                print(f"Processed {index + 1}/{len(dataset)} test images")

    print(f"Done. Comparison images: {comparison_dir.resolve()}")
    print(f"Binary masks: {mask_dir.resolve()}")


if __name__ == "__main__":
    main()
