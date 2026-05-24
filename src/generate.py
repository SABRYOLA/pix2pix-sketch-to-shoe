"""Inference: load a checkpoint and produce sketch / generated / real grids
for a held-out set, plus a few individual generated PNGs for the report."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from dataset import Pix2PixPairedDataset, denormalize
from models import UNetGenerator
from utils import load_checkpoint, save_sample_grid


@torch.no_grad()
def generate(
    val_dir: str | Path,
    checkpoint: str | Path,
    out_dir: str | Path,
    n_grids: int = 4,
    grid_rows: int = 6,
    n_singles: int = 12,
    image_size: int = 256,
    sketch_side: str = "left",
    device: str | None = None,
) -> None:
    device_t = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out = Path(out_dir)
    (out / "grids").mkdir(parents=True, exist_ok=True)
    (out / "singles").mkdir(parents=True, exist_ok=True)

    ds = Pix2PixPairedDataset(val_dir, image_size, sketch_side, augment=False)
    loader = DataLoader(ds, batch_size=grid_rows, shuffle=False)

    G = UNetGenerator().to(device_t)
    load_checkpoint(checkpoint, G, map_location=device_t)
    G.eval()

    saved_singles = 0
    for i, (sketches, reals) in enumerate(loader):
        if i >= n_grids and saved_singles >= n_singles:
            break
        sketches = sketches.to(device_t)
        reals = reals.to(device_t)
        fakes = G(sketches)

        if i < n_grids:
            save_sample_grid(
                sketches, fakes, reals,
                out / "grids" / f"grid_{i:02d}.png",
                max_rows=grid_rows,
            )

        if saved_singles < n_singles:
            for j in range(min(fakes.size(0), n_singles - saved_singles)):
                save_image(
                    denormalize(fakes[j]),
                    str(out / "singles" / f"gen_{saved_singles:03d}.png"),
                )
                save_image(
                    denormalize(sketches[j]),
                    str(out / "singles" / f"sketch_{saved_singles:03d}.png"),
                )
                save_image(
                    denormalize(reals[j]),
                    str(out / "singles" / f"real_{saved_singles:03d}.png"),
                )
                saved_singles += 1

    print(f"Wrote {n_grids} grids and {saved_singles} singles to {out}")


def _cli() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--val-dir", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out-dir", default="./outputs/inference")
    p.add_argument("--n-grids", type=int, default=4)
    p.add_argument("--grid-rows", type=int, default=6)
    p.add_argument("--n-singles", type=int, default=12)
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--sketch-side", choices=["left", "right"], default="left")
    args = p.parse_args()
    generate(**vars(args))


if __name__ == "__main__":
    _cli()
