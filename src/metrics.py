"""Quantitative evaluation: per-pair PSNR / SSIM and dataset-level FID.

PSNR and SSIM are computed in image space [0, 1]. FID uses
torchmetrics' InceptionV3 wrapper, which expects uint8 RGB tensors.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchmetrics.image import (
    PeakSignalNoiseRatio,
    StructuralSimilarityIndexMeasure,
)
from torchmetrics.image.fid import FrechetInceptionDistance
from tqdm import tqdm

from dataset import Pix2PixPairedDataset, denormalize
from models import UNetGenerator
from utils import load_checkpoint


@torch.no_grad()
def evaluate(
    val_dir: str | Path,
    checkpoint: str | Path,
    batch_size: int = 8,
    image_size: int = 256,
    sketch_side: str = "left",
    num_workers: int = 2,
    device: str | None = None,
    compute_fid: bool = True,
) -> dict[str, float]:
    device_t = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    ds = Pix2PixPairedDataset(val_dir, image_size, sketch_side, augment=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    G = UNetGenerator().to(device_t)
    load_checkpoint(checkpoint, G, map_location=device_t)
    G.eval()

    psnr = PeakSignalNoiseRatio(data_range=1.0).to(device_t)
    ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(device_t)
    fid = (
        FrechetInceptionDistance(feature=2048, normalize=False).to(device_t)
        if compute_fid
        else None
    )

    for sketches, reals in tqdm(loader, desc="Evaluating"):
        sketches = sketches.to(device_t)
        reals = reals.to(device_t)
        fakes = G(sketches)

        fakes_01 = denormalize(fakes)
        reals_01 = denormalize(reals)

        psnr.update(fakes_01, reals_01)
        ssim.update(fakes_01, reals_01)

        if fid is not None:
            fid.update((reals_01 * 255).to(torch.uint8), real=True)
            fid.update((fakes_01 * 255).to(torch.uint8), real=False)

    results = {
        "psnr": float(psnr.compute().item()),
        "ssim": float(ssim.compute().item()),
        "n_pairs": len(ds),
    }
    if fid is not None:
        results["fid"] = float(fid.compute().item())
    return results


def _cli() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--val-dir", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--sketch-side", choices=["left", "right"], default="left")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--no-fid", action="store_true")
    args = p.parse_args()
    out = evaluate(
        val_dir=args.val_dir,
        checkpoint=args.checkpoint,
        batch_size=args.batch_size,
        image_size=args.image_size,
        sketch_side=args.sketch_side,
        num_workers=args.num_workers,
        compute_fid=not args.no_fid,
    )
    for k, v in out.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    _cli()
