"""Pix2Pix training loop.

Loss = BCE-with-logits adversarial + L1 reconstruction (lambda=100).
Optimizer = Adam(lr=2e-4, betas=(0.5, 0.999)) per Isola et al.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import Pix2PixPairedDataset
from models import PatchDiscriminator, UNetGenerator
from utils import load_checkpoint, save_checkpoint, save_sample_grid, set_seed


def train(
    train_dir: str | Path,
    val_dir: str | Path | None,
    out_dir: str | Path,
    epochs: int = 30,
    batch_size: int = 8,
    image_size: int = 256,
    lr: float = 2e-4,
    l1_lambda: float = 100.0,
    num_workers: int = 2,
    sketch_side: str = "left",
    sample_every: int = 1,
    save_every: int = 5,
    device: str | None = None,
    resume_from: str | Path | None = None,
) -> dict:
    set_seed(42)
    device_t = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out = Path(out_dir)
    (out / "samples").mkdir(parents=True, exist_ok=True)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)

    train_ds = Pix2PixPairedDataset(train_dir, image_size, sketch_side, augment=True)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device_t.type == "cuda",
        drop_last=True,
    )

    val_loader: DataLoader | None = None
    if val_dir is not None:
        val_ds = Pix2PixPairedDataset(val_dir, image_size, sketch_side, augment=False)
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=device_t.type == "cuda",
        )

    G = UNetGenerator().to(device_t)
    D = PatchDiscriminator().to(device_t)

    opt_g = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))

    start_epoch = 1
    if resume_from is not None:
        loaded_epoch = load_checkpoint(
            resume_from, G, D, opt_g, opt_d, map_location=device_t
        )
        start_epoch = loaded_epoch + 1
        print(f"Resumed from {resume_from} (epoch {loaded_epoch}); continuing at epoch {start_epoch}")
        if start_epoch > epochs:
            print(f"start_epoch {start_epoch} > epochs {epochs}; nothing to do")
            return {"epoch": [], "loss_G": [], "loss_D": [], "l1": [], "time_s": []}

    bce = nn.BCEWithLogitsLoss()
    l1 = nn.L1Loss()

    history = {"epoch": [], "loss_G": [], "loss_D": [], "l1": [], "time_s": []}

    # Cache a small fixed batch for visual progress samples.
    fixed_iter = iter(val_loader or train_loader)
    fixed_sketches, fixed_reals = next(fixed_iter)
    fixed_sketches = fixed_sketches.to(device_t)
    fixed_reals = fixed_reals.to(device_t)

    for epoch in range(start_epoch, epochs + 1):
        G.train()
        D.train()
        t0 = time.time()
        epoch_g = epoch_d = epoch_l1 = 0.0
        steps = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False)
        for sketches, reals in pbar:
            sketches = sketches.to(device_t, non_blocking=True)
            reals = reals.to(device_t, non_blocking=True)

            # --- Discriminator step ---
            with torch.no_grad():
                fakes = G(sketches)
            d_real = D(sketches, reals)
            d_fake = D(sketches, fakes)
            loss_d = 0.5 * (
                bce(d_real, torch.ones_like(d_real))
                + bce(d_fake, torch.zeros_like(d_fake))
            )
            opt_d.zero_grad(set_to_none=True)
            loss_d.backward()
            opt_d.step()

            # --- Generator step ---
            fakes = G(sketches)
            d_fake_for_g = D(sketches, fakes)
            l1_loss = l1(fakes, reals)
            loss_g = bce(d_fake_for_g, torch.ones_like(d_fake_for_g)) + l1_lambda * l1_loss
            opt_g.zero_grad(set_to_none=True)
            loss_g.backward()
            opt_g.step()

            epoch_g += loss_g.item()
            epoch_d += loss_d.item()
            epoch_l1 += l1_loss.item()
            steps += 1
            pbar.set_postfix(G=f"{loss_g.item():.3f}", D=f"{loss_d.item():.3f}")

        elapsed = time.time() - t0
        history["epoch"].append(epoch)
        history["loss_G"].append(epoch_g / steps)
        history["loss_D"].append(epoch_d / steps)
        history["l1"].append(epoch_l1 / steps)
        history["time_s"].append(elapsed)
        print(
            f"[Epoch {epoch:03d}] G={epoch_g/steps:.4f} "
            f"D={epoch_d/steps:.4f} L1={epoch_l1/steps:.4f} "
            f"({elapsed:.1f}s)"
        )

        if epoch % sample_every == 0:
            G.eval()
            with torch.no_grad():
                fakes = G(fixed_sketches)
            save_sample_grid(
                fixed_sketches, fakes, fixed_reals,
                out / "samples" / f"epoch_{epoch:03d}.png",
            )

        if epoch % save_every == 0 or epoch == epochs:
            save_checkpoint(
                out / "checkpoints" / f"ckpt_{epoch:03d}.pt",
                epoch, G, D, opt_g, opt_d,
            )

    save_checkpoint(out / "checkpoints" / "last.pt", epochs, G, D, opt_g, opt_d)
    return history


def _cli() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train-dir", required=True)
    p.add_argument("--val-dir", default=None)
    p.add_argument("--out-dir", default="./outputs")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--l1-lambda", type=float, default=100.0)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--sketch-side", choices=["left", "right"], default="left")
    p.add_argument("--sample-every", type=int, default=1)
    p.add_argument("--save-every", type=int, default=5)
    p.add_argument("--resume-from", default=None,
                   help="Path to a .pt checkpoint to resume training from.")
    args = p.parse_args()
    train(**vars(args))


if __name__ == "__main__":
    _cli()
