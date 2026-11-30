"""YOLO-seg polygon loader for the project's binary crack masks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw, ImageEnhance
from torch.utils.data import Dataset


def read_dataset_config(yaml_path: str | Path) -> dict[str, Any]:
    yaml_path = Path(yaml_path).expanduser().resolve()
    with yaml_path.open("r", encoding="utf-8-sig") as f:
        config = yaml.safe_load(f)
    # Dataset paths are interpreted relative to this YAML file, so launching from
    # another working directory does not silently point to a different dataset.
    configured_root = Path(str(config.get("path", ".")))
    root = configured_root if configured_root.is_absolute() else (yaml_path.parent / configured_root)
    # Colab uploads sometimes create a nested project directory while the data
    # remains one level above it. If the declared root is incomplete, search the
    # YAML's ancestors and their conventional `datasets/` child for a complete
    # train image/label pair. This avoids silently choosing an images-only folder.
    train_entry = Path(str(config.get("train", "images/train")))
    label_entry = Path(str(config.get("train", "images/train")).replace("images", "labels", 1))
    if not train_entry.is_absolute() and not label_entry.is_absolute():
        candidates: list[Path] = [root]
        for ancestor in (yaml_path.parent, *yaml_path.parent.parents):
            candidates.extend((ancestor, ancestor / "datasets"))
        seen: set[Path] = set()
        for candidate in candidates:
            candidate = candidate.resolve()
            if candidate in seen:
                continue
            seen.add(candidate)
            if (candidate / train_entry).is_dir() and (candidate / label_entry).is_dir():
                root = candidate
                break
    config["_yaml_path"] = yaml_path
    config["_root"] = root.resolve()
    return config


def _split_dir(config: dict[str, Any], split: str, kind: str) -> Path:
    configured = Path(str(config[split]))
    return configured if configured.is_absolute() else config["_root"] / configured


class CrackPolygonDataset(Dataset):
    def __init__(self, config: dict[str, Any], split: str, augment: bool = False):
        if split not in ("train", "val", "test"):
            raise ValueError(f"Unsupported split: {split}")
        self.image_dir = _split_dir(config, split, "images")
        label_value = str(config[split]).replace("images", "labels", 1)
        label_path = Path(label_value)
        self.label_dir = label_path if label_path.is_absolute() else config["_root"] / label_path
        if not self.image_dir.is_dir() or not self.label_dir.is_dir():
            raise FileNotFoundError(f"Missing split directories: {self.image_dir} / {self.label_dir}")
        self.images = sorted(p for p in self.image_dir.iterdir()
                             if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
        if not self.images:
            raise RuntimeError(f"No images found in {self.image_dir}")
        missing = [p.name for p in self.images if not (self.label_dir / f"{p.stem}.txt").exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} image(s) lack labels, e.g. {missing[:3]}")
        self.augment = augment

    def __len__(self) -> int:
        return len(self.images)

    def _mask(self, label_file: Path, width: int, height: int) -> Image.Image:
        mask = Image.new("L", (width, height), 0)
        draw = ImageDraw.Draw(mask)
        for line_no, line in enumerate(label_file.read_text(encoding="utf-8-sig").splitlines(), 1):
            fields = line.split()
            if not fields:
                continue
            try:
                class_id = int(float(fields[0]))
                values = [float(x) for x in fields[1:]]
            except ValueError as exc:
                raise ValueError(f"Invalid label at {label_file}:{line_no}") from exc
            if class_id != 0:
                continue
            if len(values) < 6 or len(values) % 2:
                raise ValueError(f"Expected >=3 polygon points at {label_file}:{line_no}")
            points = [(min(max(x, 0.0), 1.0) * (width - 1),
                       min(max(y, 0.0), 1.0) * (height - 1))
                      for x, y in zip(values[0::2], values[1::2])]
            draw.polygon(points, fill=255)
        return mask

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_path = self.images[index]
        image = Image.open(image_path).convert("RGB")
        mask = self._mask(self.label_dir / f"{image_path.stem}.txt", *image.size)
        if self.augment:
            rotations = (Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180,
                         Image.Transpose.ROTATE_270)
            if torch.rand(()) < 0.5:
                image, mask = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT), mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if torch.rand(()) < 0.5:
                image, mask = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM), mask.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            if torch.rand(()) < 0.5:
                transform = rotations[int(torch.randint(0, len(rotations), ()).item())]
                image, mask = image.transpose(transform), mask.transpose(transform)
            if torch.rand(()) < 0.7:
                image = ImageEnhance.Brightness(image).enhance(float(torch.empty(()).uniform_(0.8, 1.2)))
                image = ImageEnhance.Contrast(image).enhance(float(torch.empty(()).uniform_(0.8, 1.2)))
                image = ImageEnhance.Color(image).enhance(float(torch.empty(()).uniform_(0.9, 1.1)))
        image_array = np.asarray(image, dtype=np.float32).copy() / 255.0
        mask_array = (np.asarray(mask, dtype=np.uint8).copy() > 0).astype(np.float32)
        image_tensor = torch.from_numpy(image_array).permute(2, 0, 1)
        image_tensor = (image_tensor - 0.5) / 0.5
        mask_tensor = torch.from_numpy(mask_array).unsqueeze(0)
        return image_tensor, mask_tensor

