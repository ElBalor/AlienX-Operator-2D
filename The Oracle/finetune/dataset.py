"""Manifest-backed mixed dataset for the Oracle domain-adaptation fine-tune."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from oracle.features import forensic_features, jpeg_error_level


class OracleMixtureDataset(Dataset):
    """Rows are ``path,label,bucket,group,source,variant,split,weight``.

    Preprocessing matches ``oracle.data`` and the demo API: the JPEG quality-90
    recompression map is measured on the original image, then the same fit and
    mirror are applied to both the RGB and the residual map, so the six
    forensic channels stay aligned with the pixels they describe.
    """

    def __init__(self, manifest: str | Path, image_size: int = 224,
                 input_mode: str = "hybrid", training: bool = False, jitter: bool = False):
        if input_mode not in {"forensic", "rgb", "hybrid"}:
            raise ValueError("input_mode must be forensic, rgb, or hybrid")
        self.manifest = Path(manifest).resolve()
        self.root = self.manifest.parent
        self.image_size = image_size
        self.input_mode = input_mode
        self.training = training
        self.jitter = jitter
        with self.manifest.open("r", newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            required = {"path", "label", "bucket"}
            if not reader.fieldnames or not required.issubset(reader.fieldnames):
                raise ValueError(f"{self.manifest} must contain {sorted(required)} columns")
            self.rows = list(reader)
        if not self.rows:
            raise ValueError(f"Empty manifest: {self.manifest}")
        self.samples: list[tuple[Path, int, str, str, str, float]] = []
        kept_rows: list[dict] = []
        missing = 0
        for line, row in enumerate(self.rows, start=2):
            path = Path(row["path"])
            if not path.is_absolute():
                path = self.root / path
            if not path.is_file():
                # A manifest can outlive one of its files (de-duplication, a
                # truncated copy). Drop the row and keep training rather than
                # failing the whole run on one image.
                missing += 1
                continue
            label = int(row["label"])
            if label not in (0, 1):
                raise ValueError(f"Label must be 0 or 1 at {self.manifest}:{line}")
            kept_rows.append(row)
            self.samples.append((path, label, row["bucket"], row.get("group", ""),
                                 row.get("source", ""), float(row.get("weight") or 1.0)))
        if missing:
            print(f"WARNING: {self.manifest.name}: skipped {missing:,} rows whose image "
                  f"was missing; using {len(self.samples):,} of {len(self.rows):,}")
        self.rows = kept_rows
        if not self.samples:
            raise ValueError(f"No usable rows in {self.manifest}; every image is missing")

    def __len__(self) -> int:
        return len(self.samples)

    def row_info(self) -> list[dict]:
        return [{"label": label, "bucket": bucket, "source": source, "variant": row.get("variant", ""),
                 "weight": weight, "group": group}
                for (_, label, bucket, group, source, weight), row in zip(self.samples, self.rows)]

    def __getitem__(self, index: int):
        path, label, _, _, _, weight = self.samples[index]
        with Image.open(path) as source:
            original = source.convert("RGB")
            ela_image = None
            if self.input_mode in {"forensic", "hybrid"}:
                ela = jpeg_error_level(original)
                ela_image = Image.fromarray(
                    (ela.squeeze(0).numpy() * 255.0).clip(0, 255).astype(np.uint8))

            if self.training and self.jitter:
                width, height = original.size
                scale = torch.empty(1).uniform_(0.85, 1.0).item()
                box_width, box_height = max(16, int(width * scale)), max(16, int(height * scale))
                left = int(torch.randint(0, max(1, width - box_width + 1), (1,)).item())
                top = int(torch.randint(0, max(1, height - box_height + 1), (1,)).item())
                box = (left, top, left + box_width, top + box_height)
                original = original.crop(box)
                if ela_image is not None:
                    ela_image = ela_image.crop(box)

            image = ImageOps.fit(original, (self.image_size, self.image_size),
                                 method=Image.Resampling.BICUBIC, centering=(0.5, 0.5))
            if ela_image is not None:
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
            ela_tensor = torch.from_numpy(
                np.asarray(ela_image, dtype=np.float32).copy()).unsqueeze(0) / 255.0
            forensic = forensic_features(rgb.unsqueeze(0), ela_tensor.unsqueeze(0)).squeeze(0)
            features = (torch.cat((rgb, forensic), dim=0)
                        if self.input_mode == "hybrid" else forensic)
        return features, torch.tensor(label, dtype=torch.long), torch.tensor(weight, dtype=torch.float32)
