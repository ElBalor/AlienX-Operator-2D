"""Manifest-backed image dataset for Oracle experiments."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from .features import forensic_features, jpeg_error_level


class OracleImageDataset(Dataset):
    """CSV columns: path,label. Labels are 0=real and 1=fake."""

    def __init__(self, manifest: str | Path, image_size: int = 224,
                 training: bool = False, input_mode: str = "forensic"):
        if input_mode not in {"forensic", "rgb", "hybrid"}:
            raise ValueError("input_mode must be forensic, rgb, or hybrid")
        self.manifest = Path(manifest).resolve()
        self.image_size = image_size
        self.training = training
        self.input_mode = input_mode
        with self.manifest.open("r", newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or not {"path", "label"}.issubset(reader.fieldnames):
                raise ValueError(f"{self.manifest} must contain path,label columns")
            self.rows = list(reader)
        if not self.rows:
            raise ValueError(f"Empty manifest: {self.manifest}")
        self.samples = []
        aliases = {"real": 0, "authentic": 0, "0": 0,
                   "fake": 1, "manipulated": 1, "1": 1}
        for line, row in enumerate(self.rows, start=2):
            raw_path = Path(row["path"].strip())
            image_path = raw_path if raw_path.is_absolute() else self.manifest.parent / raw_path
            label = row["label"].strip().lower()
            if label not in aliases:
                raise ValueError(f"Invalid label {label!r} at {self.manifest}:{line}")
            if not image_path.is_file():
                raise FileNotFoundError(f"Image not found at {self.manifest}:{line}: {image_path}")
            self.samples.append((image_path, aliases[label]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        with Image.open(path) as source:
            original = source.convert("RGB")
            image = ImageOps.fit(original, (self.image_size, self.image_size),
                                 method=Image.Resampling.BICUBIC, centering=(0.5, 0.5))
            ela_image = None
            if self.input_mode in {"forensic", "hybrid"}:
                # Measure compression traces before resizing, then apply the
                # same spatial transform to the image and its ELA map.
                ela_raw = jpeg_error_level(original)
                ela_image = Image.fromarray((ela_raw.squeeze(0).numpy() * 255.0)
                                            .clip(0, 255).astype(np.uint8), mode="L")
                ela_image = ImageOps.fit(ela_image, (self.image_size, self.image_size),
                                         method=Image.Resampling.BICUBIC, centering=(0.5, 0.5))
        if self.training and torch.rand(()) < 0.5:
            image = ImageOps.mirror(image)
            if ela_image is not None:
                ela_image = ImageOps.mirror(ela_image)
        rgb = torch.from_numpy(np.asarray(image, dtype=np.float32).copy()).permute(2, 0, 1) / 255.0
        if self.input_mode == "rgb":
            features = rgb * 2.0 - 1.0
        else:
            ela = torch.from_numpy(np.asarray(ela_image, dtype=np.float32).copy()).unsqueeze(0) / 255.0
            forensic = forensic_features(rgb.unsqueeze(0), ela.unsqueeze(0)).squeeze(0)
            features = (torch.cat((rgb, forensic), dim=0)
                        if self.input_mode == "hybrid" else forensic)
        return features, torch.tensor(label, dtype=torch.long), str(path)
