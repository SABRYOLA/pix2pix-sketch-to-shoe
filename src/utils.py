"""Small helpers: seeding, checkpoint I/O, sample-grid saving."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from torchvision.utils import make_grid, save_image

from dataset import denormalize


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_sample_grid(
    sketches: torch.Tensor,
    fakes: torch.Tensor,
    reals: torch.Tensor,
    path: str | Path,
    max_rows: int = 6,
) -> None:
    """Save a (sketch | generated | real) comparison grid as a PNG."""
    n = min(max_rows, sketches.size(0))
    triples = torch.cat(
        [denormalize(sketches[:n]), denormalize(fakes[:n]), denormalize(reals[:n])],
        dim=0,
    )
    grid = make_grid(triples, nrow=n)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    save_image(grid, str(path))


def save_checkpoint(
    path: str | Path,
    epoch: int,
    generator: torch.nn.Module,
    discriminator: torch.nn.Module,
    opt_g: torch.optim.Optimizer,
    opt_d: torch.optim.Optimizer,
) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "G": generator.state_dict(),
            "D": discriminator.state_dict(),
            "opt_G": opt_g.state_dict(),
            "opt_D": opt_d.state_dict(),
        },
        str(path),
    )


def load_checkpoint(
    path: str | Path,
    generator: torch.nn.Module,
    discriminator: torch.nn.Module | None = None,
    opt_g: torch.optim.Optimizer | None = None,
    opt_d: torch.optim.Optimizer | None = None,
    map_location: str | torch.device = "cpu",
) -> int:
    ckpt = torch.load(str(path), map_location=map_location)
    generator.load_state_dict(ckpt["G"])
    if discriminator is not None and "D" in ckpt:
        discriminator.load_state_dict(ckpt["D"])
    if opt_g is not None and "opt_G" in ckpt:
        opt_g.load_state_dict(ckpt["opt_G"])
    if opt_d is not None and "opt_D" in ckpt:
        opt_d.load_state_dict(ckpt["opt_D"])
    return int(ckpt.get("epoch", 0))
