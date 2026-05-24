"""Paired-image dataset for Edges2Shoes (and other pix2pix-format datasets).

The standard pix2pix format stores each training pair as a single image
of shape (H, 2*W, 3) with the two halves placed side by side. For
edges2shoes the left half is the sketch (edges) and the right half is
the real photo.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


class Pix2PixPairedDataset(Dataset):
    """Loads side-by-side AB image pairs.

    Args:
        root: directory containing the side-by-side pair images.
        image_size: output spatial size (square).
        sketch_side: whether the sketch is on the "left" or "right" half.
            Edges2Shoes uses "left" by convention.
        augment: whether to apply random horizontal flip + jitter crop.
    """

    def __init__(
        self,
        root: str | Path,
        image_size: int = 256,
        sketch_side: Literal["left", "right"] = "left",
        augment: bool = True,
    ):
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"Dataset root not found: {self.root}")
        self.files = sorted(
            p for p in self.root.iterdir() if p.suffix.lower() in IMG_EXTS
        )
        if not self.files:
            raise RuntimeError(f"No image files in {self.root}")
        self.image_size = image_size
        self.sketch_side = sketch_side
        self.augment = augment

        self.normalize = transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        self.to_tensor = transforms.ToTensor()

    def __len__(self) -> int:
        return len(self.files)

    def _split(self, pair: Image.Image) -> tuple[Image.Image, Image.Image]:
        w, h = pair.size
        half = w // 2
        left = pair.crop((0, 0, half, h))
        right = pair.crop((half, 0, w, h))
        if self.sketch_side == "left":
            sketch, real = left, right
        else:
            sketch, real = right, left
        return sketch, real

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        pair = Image.open(self.files[idx]).convert("RGB")
        sketch, real = self._split(pair)

        # Resize each half to image_size + jitter, then random-crop in sync.
        if self.augment:
            jitter = self.image_size + 30
            sketch = sketch.resize((jitter, jitter), Image.BICUBIC)
            real = real.resize((jitter, jitter), Image.BICUBIC)
            i = torch.randint(0, jitter - self.image_size + 1, (1,)).item()
            j = torch.randint(0, jitter - self.image_size + 1, (1,)).item()
            sketch = sketch.crop((j, i, j + self.image_size, i + self.image_size))
            real = real.crop((j, i, j + self.image_size, i + self.image_size))
            if torch.rand(1).item() < 0.5:
                sketch = sketch.transpose(Image.FLIP_LEFT_RIGHT)
                real = real.transpose(Image.FLIP_LEFT_RIGHT)
        else:
            sketch = sketch.resize((self.image_size, self.image_size), Image.BICUBIC)
            real = real.resize((self.image_size, self.image_size), Image.BICUBIC)

        s = self.normalize(self.to_tensor(sketch))
        r = self.normalize(self.to_tensor(real))
        return s, r


def denormalize(t: torch.Tensor) -> torch.Tensor:
    """Map tanh-range [-1, 1] tensors back to [0, 1] for display/metrics."""
    return (t.clamp(-1.0, 1.0) + 1.0) / 2.0
