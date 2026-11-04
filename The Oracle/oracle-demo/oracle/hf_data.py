"""Streaming adapters for Hugging Face image datasets."""

from __future__ import annotations

import io
import random

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import IterableDataset, get_worker_info

from .features import forensic_features, jpeg_error_level


def _as_pil(value):
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    if isinstance(value, dict):
        if value.get("bytes") is not None:
            return Image.open(io.BytesIO(value["bytes"])).convert("RGB")
        if value.get("path"):
            return Image.open(value["path"]).convert("RGB")
    if isinstance(value, (bytes, bytearray)):
        return Image.open(io.BytesIO(value)).convert("RGB")
    raise TypeError(f"Unsupported image value from Hub: {type(value).__name__}")


class HFOracleStream(IterableDataset):
    """Convert streamed Hub rows with image/label columns to Oracle tensors."""

    def __init__(self, source, image_column: str, label_column: str,
                 image_size: int, input_mode: str, real_label: str,
                 fake_label: str, training: bool = False, seed: int = 42,
                 shuffle_buffer: int = 50_000, shuffle: bool = False,
                 balanced_samples_per_class: int = 10_000):
        super().__init__()
        self.source = source
        self.image_column = image_column
        self.label_column = label_column
        self.image_size = image_size
        self.input_mode = input_mode
        self.real_label = str(real_label).lower()
        self.fake_label = str(fake_label).lower()
        self.training = training
        self.seed = seed
        self.shuffle_buffer = shuffle_buffer
        self.shuffle = shuffle or training
        self.balanced_samples_per_class = balanced_samples_per_class
        self.epoch = 0
        self._class_reservoirs = None

    def _label(self, row):
        raw_label = str(row[self.label_column]).lower()
        if raw_label == self.real_label:
            return 0
        if raw_label == self.fake_label:
            return 1
        raise ValueError(f"Unexpected Hub label {raw_label!r}; expected "
                         f"{self.real_label!r} or {self.fake_label!r}")

    def _build_class_reservoirs(self):
        """Uniform reservoir sample over the complete streamed split, per class."""
        capacity = self.balanced_samples_per_class
        if capacity < 1:
            raise ValueError("balanced_samples_per_class must be positive")
        reservoirs = [[], []]
        counts = [0, 0]
        rng = random.Random(self.seed)
        print("[HF stream] Building balanced reservoirs: scanning the training split once; "
              "images stay compressed during this pass.", flush=True)
        for seen, row in enumerate(self.source, start=1):
            label = self._label(row)
            counts[label] += 1
            pool = reservoirs[label]
            if len(pool) < capacity:
                pool.append(row)
            else:
                replacement = rng.randrange(counts[label])
                if replacement < capacity:
                    pool[replacement] = row
            if seen % 10_000 == 0:
                print(f"[HF stream] scanned={seen:,} real={counts[0]:,} fake={counts[1]:,}",
                      flush=True)
        if not reservoirs[0] or not reservoirs[1]:
            raise RuntimeError("The complete training split must contain both real and fake labels; "
                               f"found real={counts[0]}, fake={counts[1]}")
        self._class_reservoirs = reservoirs
        print(f"[HF stream] reservoir ready: real={len(reservoirs[0]):,}, "
              f"fake={len(reservoirs[1]):,} (split totals real={counts[0]:,}, fake={counts[1]:,})",
              flush=True)

    def _convert_row(self, row):
        label = self._label(row)
        image = _as_pil(row[self.image_column])
        ela_image = None
        if self.input_mode in {"forensic", "hybrid"}:
            ela_raw = jpeg_error_level(image)
            ela_image = Image.fromarray((ela_raw.squeeze(0).numpy() * 255.0)
                                        .clip(0, 255).astype(np.uint8), mode="L")
            ela_image = ImageOps.fit(ela_image, (self.image_size, self.image_size),
                                     method=Image.Resampling.BICUBIC, centering=(0.5, 0.5))
        image = ImageOps.fit(image, (self.image_size, self.image_size),
                             method=Image.Resampling.BICUBIC, centering=(0.5, 0.5))
        if self.training and torch.rand(()) < 0.5:
            image = ImageOps.mirror(image)
            if ela_image is not None:
                ela_image = ImageOps.mirror(ela_image)
        rgb = torch.from_numpy(np.asarray(image, dtype=np.float32).copy())
        rgb = rgb.permute(2, 0, 1) / 255.0
        if self.input_mode == "rgb":
            features = rgb * 2.0 - 1.0
        else:
            ela = torch.from_numpy(np.asarray(ela_image, dtype=np.float32).copy())
            ela = ela.unsqueeze(0) / 255.0
            forensic = forensic_features(rgb.unsqueeze(0), ela.unsqueeze(0)).squeeze(0)
            features = (torch.cat((rgb, forensic), dim=0)
                        if self.input_mode == "hybrid" else forensic)
        return features, torch.tensor(label, dtype=torch.long)

    def __iter__(self):
        if self.training:
            if self._class_reservoirs is None:
                self._build_class_reservoirs()
            rng = random.Random(self.seed + self.epoch + 1)
            self.epoch += 1
            real_rows = list(self._class_reservoirs[0])
            fake_rows = list(self._class_reservoirs[1])
            rng.shuffle(real_rows)
            rng.shuffle(fake_rows)
            for real_row, fake_row in zip(real_rows, fake_rows):
                yield self._convert_row(real_row)
                yield self._convert_row(fake_row)
            return

        source = self.source
        if self.shuffle:
            source = source.shuffle(seed=self.seed,
                                    buffer_size=self.shuffle_buffer)
        worker = get_worker_info()
        if worker is not None and hasattr(source, "shard"):
            source = source.shard(num_shards=worker.num_workers, index=worker.id,
                                  contiguous=False)
        for row in source:
            yield self._convert_row(row)
