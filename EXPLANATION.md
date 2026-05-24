# Project Walkthrough — Pix2Pix for Sketch-to-Real Shoes

A guided tour of what was built, how every piece works, and why each
design choice was made. Intended to be read top-to-bottom; nothing
assumes earlier knowledge of GANs.

---

## Table of contents

1. [TL;DR](#1-tldr)
2. [The problem and the data](#2-the-problem-and-the-data)
3. [Why a Conditional GAN](#3-why-a-conditional-gan)
4. [Architecture in detail](#4-architecture-in-detail)
   - 4.1 Generator: U-Net
   - 4.2 Discriminator: 70x70 PatchGAN
5. [The loss function](#5-the-loss-function)
6. [The training loop, step by step](#6-the-training-loop-step-by-step)
7. [Preprocessing and the side-by-side AB format](#7-preprocessing-and-the-side-by-side-ab-format)
8. [Evaluation: what PSNR / SSIM / FID actually measure](#8-evaluation-what-psnr--ssim--fid-actually-measure)
9. [Code walkthrough — file by file](#9-code-walkthrough--file-by-file)
10. [The Kaggle workflow we used](#10-the-kaggle-workflow-we-used)
11. [What the final numbers mean](#11-what-the-final-numbers-mean)
12. [Glossary](#12-glossary)

---

## 1. TL;DR

We built a **Pix2Pix** model (Isola et al., 2017) that takes a
black-and-white **edge sketch of a shoe** and synthesizes a
**photorealistic colour image** of that shoe. The system is a
Conditional Generative Adversarial Network with two co-trained
networks:

- a **U-Net generator** that maps the sketch to a candidate photo, and
- a **PatchGAN discriminator** that decides whether `(sketch, photo)`
  pairs look real or fake.

Training data came from the **Edges2Shoes** benchmark (~50k aligned
sketch/photo pairs). We trained for 25 epochs on a Kaggle T4 GPU (split
across two sessions, resuming from an epoch-15 checkpoint) and
evaluated with **PSNR**, **SSIM**, and **FID** on the 200-image
validation split. Final numbers: PSNR `15.65` dB, SSIM `0.747`, FID
`93.79`.

The remainder of this document explains each of those terms and how
the pieces fit together.

---

## 2. The problem and the data

### Sketch-to-real translation

Given an image `x` (a sketch) we want to produce an image `y` (a
realistic photo) that:

1. **preserves the structure** of `x` — shape, silhouette, every line
   the sketch contains — and
2. **invents plausible texture and colour** that the sketch does not
   specify.

This is an instance of **image-to-image translation**: both input and
output live in the same image space (`R^(H x W x 3)`) but represent
different domains.

### Edges2Shoes

The benchmark dataset stores each training example as a single
`512 x 256` RGB image that places the sketch on the left half and the
photo on the right half:

```
+-------------------+-------------------+
|                   |                   |
|     sketch        |       photo       |
|    (256x256)      |     (256x256)     |
|                   |                   |
+-------------------+-------------------+
       half A              half B
```

We use the Kaggle re-release
[`balraj98/edges2shoes-dataset`](https://www.kaggle.com/datasets/balraj98/edges2shoes-dataset)
(~49,800 training pairs, 200 validation pairs). The "edges" half is a
clean line drawing produced by an edge detector, so the input
distribution is consistent across the dataset.

---

## 3. Why a Conditional GAN

A plain (unconditional) GAN learns to sample from a distribution `p(y)`
of realistic images. We want something different — given a specific
sketch `x`, sample from `p(y | x)`. That's a **Conditional GAN
(cGAN)**: both the generator and the discriminator receive `x` as side
information.

Two design choices follow:

- **The generator must see `x`.** Our generator is `G(x)` — its input
  *is* the sketch. There is no random noise vector; dropout layers
  inside `G` provide whatever stochasticity is needed.
- **The discriminator must also see `x`.** It scores
  `D(x, y)` — the pair — so it can reject outputs that look like real
  photos but are not consistent with the input sketch.

Without conditioning the discriminator on `x`, a generator could cheat
by producing a single very-realistic shoe regardless of the input.

---

## 4. Architecture in detail

### 4.1 Generator: U-Net

We use the classic 8-down / 8-up **U-Net** (Ronneberger et al., 2015).
It is an encoder/decoder with **skip connections** that copy
intermediate features from the encoder side to the matching-resolution
block on the decoder side.

```
                    ENCODER                              DECODER
                  (downsample)                         (upsample)

   x  256x256x3 ──> d1  128x128x64   ─────────────────────────────── u7
                       │                                              │
                       └─> d2  64x64x128   ──────────────── u6 ─> final
                              │                              │
                              └─> d3  32x32x256   ───── u5
                                    │                  │
                                    └─> d4  16x16x512  ─ u4
                                          │           │
                                          └─> d5 8x8 ─ u3
                                                │   │
                                                d6 ── u2
                                                 │  │
                                                 d7 - u1
                                                  │ │
                                                  d8 (1x1x512)
                                                bottleneck
```

Each **encoder block** (`UNetDown` in [models.py](src/models.py)) is

```
Conv2d(4x4, stride 2) -> BatchNorm -> LeakyReLU(0.2)   [+ Dropout in deep blocks]
```

A `stride-2 4x4` convolution halves the spatial dimensions and doubles
(up to a cap of 512) the channel count, so each block roughly preserves
the total feature volume while pushing information into channels.

Each **decoder block** (`UNetUp`) is the symmetric

```
ConvTranspose2d(4x4, stride 2) -> BatchNorm -> ReLU    [+ Dropout in deep blocks]
```

followed by **channel-wise concatenation** with the matching encoder
feature map (the skip connection). The very last block outputs 3
channels and is followed by `Tanh`, mapping pixels into `[-1, 1]`.

#### Why skip connections matter here

The encoder bottleneck has spatial dimension `1x1` — every spatial
location of the input has been compressed into a single 512-dim
vector. A decoder reconstructing from that alone would have to relearn
where each line of the sketch lives. The skip connections short-circuit
the bottleneck: they hand the decoder a copy of the encoder's
intermediate features at every resolution, so high-frequency detail
(line positions, edge tangents) reaches the output without surviving
the bottleneck. This is the single biggest reason Pix2Pix outputs are
sharp.

#### Why dropout instead of an explicit noise vector

The original Pix2Pix paper experimented with feeding noise `z` into the
generator and found the network learned to ignore it. They obtained
useful stochasticity by leaving **dropout at training and inference
time** in the inner three encoder/decoder blocks (`p=0.5`). Our
implementation follows that recipe.

#### Parameter count

| Component | Parameters |
| --- | --- |
| U-Net generator | ~54 M |
| PatchGAN discriminator | ~2.8 M |

### 4.2 Discriminator: 70x70 PatchGAN

The discriminator is *not* a full-image classifier. Instead it slides a
small receptive field over the image and outputs a **grid of logits**,
one per overlapping `70x70` patch. The final loss averages BCE across
all positions.

```
input  256x256x6  (sketch and image concatenated channel-wise)
   │
   ▼
Conv 4x4, s=2,  64  filters,  LeakyReLU                  -> 128x128x 64
Conv 4x4, s=2, 128  filters, BN, LeakyReLU               ->  64x64x128
Conv 4x4, s=2, 256  filters, BN, LeakyReLU               ->  32x32x256
Conv 4x4, s=1, 512  filters, BN, LeakyReLU               ->  31x31x512
Conv 4x4, s=1,   1  filter                               ->  30x30x  1
                                                            ^^^^^^^
                                                            logit grid
```

#### Why patches?

- **Local realism is what matters most.** Most of a shoe's
  believability comes from texture, stitching, material grain. A
  patch-based critic focuses capacity on those local statistics
  instead of trying to reason about the whole image at once.
- **Cheap and translation-invariant.** The same convolutional weights
  apply to every spatial position, so the discriminator generalizes
  across the image.
- **Lower parameter count than a full-image critic** — only 2.8 M vs
  tens of millions. The savings go into the generator.

#### Why concatenate the sketch?

Feeding `(sketch, image)` as a **6-channel tensor** lets the
discriminator see *both* halves and judge whether they go together.
A photo that is realistic on its own but does not match the sketch
will score as fake. This is what makes the GAN "conditional" on the
discriminator side.

---

## 5. The loss function

Two losses are minimized at every step, one for each network:

```
L_D = 0.5 * ( BCE(D(x, y),     1)        # real pair  -> "real"
            + BCE(D(x, G(x)),  0) )      # fake pair  -> "fake"

L_G = BCE(D(x, G(x)), 1)                 # fool the discriminator
    + lambda * || G(x) - y ||_1          # L1 reconstruction
```

with `lambda = 100`.

### Why BCE-with-logits

`BCEWithLogitsLoss` is numerically stable because it combines the
sigmoid and binary cross-entropy in one pass. The discriminator emits
raw logits; the loss handles the rest.

### Why also L1?

A pure adversarial loss is notoriously unstable and tends to produce
"surreal" outputs that fool the discriminator without resembling the
target. The **L1** term

```
L1 = || G(x) - y ||_1 = mean(|G(x) - y|)
```

is an explicit reconstruction objective that anchors the generator to
the actual ground-truth photo. L1 (rather than L2) is preferred because
L2 averages over plausible solutions and tends to **blur**; L1
preserves edges and sharpness.

### Why `lambda = 100`?

Pix2Pix runs the BCE term on logits with magnitudes in the single
digits, while L1 is computed on `[-1, 1]` pixels and is naturally
small (often `0.1`–`0.3`). The `100x` weight balances the two so the
L1 term dominates low-frequency structure (where it excels) while the
adversarial term shapes high-frequency texture (where it excels). This
is the value from the original paper; we did not tune it.

### Discriminator step vs. generator step

Each training iteration runs two optimizer steps:

```
1. Discriminator step
   - Sample real pair (x, y) and a fake pair (x, G(x).detach())
   - Compute L_D, backprop into D only, opt_D.step()

2. Generator step
   - Forward G(x) again (gradients now flow)
   - Compute D(x, G(x))
   - Compute L_G = BCE(D(...), 1) + lambda * L1
   - Backprop into G only, opt_G.step()
```

The `.detach()` on the discriminator step is important — without it,
the discriminator update would also push gradients back through `G`,
violating the alternating-update assumption.

---

## 6. The training loop, step by step

The loop lives in [train.py](src/train.py). Schematically:

```
for epoch in 1..N:
    for each minibatch (sketches, reals):
        sketches, reals = sketches.cuda(), reals.cuda()

        # Discriminator step
        with no_grad:
            fakes = G(sketches)
        d_real = D(sketches, reals)
        d_fake = D(sketches, fakes)
        loss_D = 0.5 * (BCE(d_real, 1) + BCE(d_fake, 0))
        opt_D.zero_grad(); loss_D.backward(); opt_D.step()

        # Generator step
        fakes = G(sketches)
        loss_G = BCE(D(sketches, fakes), 1) + 100 * L1(fakes, reals)
        opt_G.zero_grad(); loss_G.backward(); opt_G.step()

    # End of epoch: save sample grid + checkpoint every K epochs
```

### Optimizer

Both networks are trained with `Adam(lr=2e-4, betas=(0.5, 0.999))`.
The unusual `beta1=0.5` (vs the default 0.9) was popularized by the
DCGAN paper for GAN stability — a lower first moment makes the
optimizer more responsive to non-stationary gradients (and GAN
gradients are extremely non-stationary because both networks are
moving targets).

### Checkpointing and samples

Every epoch the loop runs the generator on a **fixed batch** kept
aside from training (the first batch of the validation loader). Those
outputs are saved as `outputs/samples/epoch_NNN.png` so you can watch
the model improve over time.

Full checkpoints (G + D + both optimizers + epoch number) are written
every 5 epochs to `outputs/checkpoints/ckpt_NNN.pt`, plus a `last.pt`
when training finishes. Each checkpoint is a single `.pt` file you can
re-load to resume training or to run inference.

---

## 7. Preprocessing and the side-by-side AB format

The dataset stores each pair as one `512x256` image. The loader
([dataset.py](src/dataset.py)) does the following per item:

1. **Open** the file as RGB.
2. **Split** the image down the middle into a `256x256` sketch (left)
   and `256x256` real photo (right). The `sketch_side` flag handles
   datasets where the convention is reversed.
3. **Augmentation (training only):** resize both halves to
   `286x286`, sample one random offset, crop both to `256x256` at the
   *same* coordinates (so the pair stays aligned), then horizontally
   flip both with `p=0.5`.
4. **Normalize** to `[-1, 1]` per channel using
   `Normalize(mean=0.5, std=0.5)`. This matches the `Tanh` output of
   the generator, so the discriminator sees consistent ranges for
   reals and fakes.

The matching crop and matching flip are critical — if you crop the two
halves independently, the L1 term turns into noise.

---

## 8. Evaluation: what PSNR / SSIM / FID actually measure

These three metrics measure overlapping but different things. None of
them is perfect; the right approach is to report all three and read
them in context.

### PSNR — Peak Signal-to-Noise Ratio

```
PSNR(x, y) = 10 * log10( MAX^2 / MSE(x, y) )
```

It is a logarithmic re-encoding of the mean squared error between two
images. Higher is better; `MAX=1.0` because we evaluate on `[0, 1]`
images.

**Limitations.** PSNR is per-pixel, so it punishes *any* deviation
from the ground truth. If the generated shoe is a different colour but
otherwise realistic, PSNR drops dramatically. For image-to-image
translation with one-to-many mappings, PSNR is therefore a *weak*
proxy for quality.

### SSIM — Structural Similarity Index

```
SSIM compares local windows of two images on three axes:
  - luminance
  - contrast
  - structure (normalized cross-correlation)
and averages a [0, 1] score over all windows.
```

It is sensitive to **structural** mismatch — wrong silhouette, broken
edges — but tolerates small colour shifts the way PSNR does not. A
score above `0.7` indicates strong structural agreement.

### FID — Fréchet Inception Distance

Run both **real** and **generated** images through a pretrained
Inception-V3 network, take the `2048`-d pool features, fit a Gaussian
to each set, and compute the Fréchet distance between the two
Gaussians:

```
FID = || mu_r - mu_g ||^2 + Tr( Sigma_r + Sigma_g - 2 * (Sigma_r Sigma_g)^0.5 )
```

Lower is better. **What it captures.** FID measures distributional
similarity — "do the generated images look like they came from the
same population as the reals". It does not require pixel-level
alignment with a particular ground truth, so it does not penalize
the model for picking different valid colours.

**What it depends on.** FID depends on (a) training schedule length,
(b) sample count (we use 200 — the official Pix2Pix paper uses larger
val sets), and (c) the specific Inception checkpoint. Comparisons
across papers are therefore noisy.

### Putting them together

For Pix2Pix on Edges2Shoes:

- **SSIM** tells you whether the *shape* came out right.
- **FID** tells you whether the *texture distribution* matches real
  shoes.
- **PSNR** tells you whether the *exact colour* matches the
  ground-truth target — which is partly a fluke of which colour the
  model chose, given a colourless sketch.

---

## 9. Code walkthrough — file by file

### [models.py](src/models.py)

Defines the two networks.

- `UNetDown` / `UNetUp` — single encoder/decoder blocks with the
  optional dropout flag.
- `UNetGenerator` — 8 downs, 8 ups, skip connections, `Tanh` output.
  Initializes Conv weights with `N(0, 0.02)` and BatchNorm scales with
  `N(1, 0.02)` (DCGAN-style init, helps early-training stability).
- `PatchDiscriminator` — five conv blocks producing a `30x30` logit
  grid; input is `(sketch, image)` concatenated to 6 channels.

### [dataset.py](src/dataset.py)

The `Pix2PixPairedDataset` class loads a directory of side-by-side AB
images, splits each pair, runs the optional jitter/crop/flip
augmentation, and normalizes to `[-1, 1]`. The `denormalize()` helper
maps tensors back to `[0, 1]` for display and metric computation.

### [utils.py](src/utils.py)

Small helpers:

- `set_seed(seed)` — Python, NumPy, CPU and CUDA RNG seeding.
- `save_sample_grid(...)` — write a sketch / generated / real PNG.
- `save_checkpoint` / `load_checkpoint` — persist and restore both
  networks plus both optimizers and the epoch counter.

### [train.py](src/train.py)

The training loop described in section 6. Exposes a `train(...)`
function importable from a notebook, plus a CLI for headless runs.

### [metrics.py](src/metrics.py)

Loops over the validation set with the trained generator, accumulates
`torchmetrics` PSNR / SSIM / FID, and returns a dict. The FID
accumulator is fed `uint8 [0, 255]` images, which is what
`torchmetrics`' `FrechetInceptionDistance` expects in its default
configuration.

### [generate.py](src/generate.py)

Inference utility. Writes `(sketch, generated, real)` grids for
qualitative comparison plus individual PNGs for embedding in the
report.

### [pix2pix_kaggle.ipynb](notebooks/pix2pix_kaggle.ipynb)

The full Kaggle training notebook. It

1. installs `torchmetrics[image]`,
2. uses `%%writefile` to drop the modules above into
   `/kaggle/working/`,
3. downloads the dataset via `kagglehub`,
4. sanity-checks one batch (so you catch swapped sketch/real halves
   before sinking 4+ hours of compute into it),
5. trains, evaluates, and writes sample grids.

### [pix2pix_finish.ipynb](notebooks/pix2pix_finish.ipynb)

A short "rescue" notebook that loads a saved checkpoint (uploaded as
a Kaggle dataset) and only runs evaluation and sample generation.
Used when a training session is interrupted mid-run.

---

## 10. The Kaggle workflow we used

1. **Train.** Opened `pix2pix_kaggle.ipynb` on Kaggle with a T4 GPU,
   Internet on. Used **Save Version → Save & Run All** so the run
   would survive browser disconnect.
2. **Training hit the 12 h Kaggle wall-clock** part-way through epoch
   16. The most recent saved checkpoint was `ckpt_015.pt` (the original
   notebook saved every 5 epochs).
3. **Resumed and finished the schedule.** Uploaded `ckpt_015.pt` as a
   Kaggle dataset, then ran `pix2pix_resume.ipynb`: it restores the G,
   D and *both optimizer* states from the checkpoint and continues the
   epoch counter (16, 17, … 25) instead of restarting. The resume run
   saved a checkpoint every 2 epochs for tighter safety and trained 10
   more epochs (~42 min/epoch) to **epoch 25**, then recomputed metrics
   and produced fresh comparison grids.
4. **Final files** were downloaded from the committed notebook outputs
   and arranged into the [`outputs/`](outputs/) tree referenced from
   [REPORT.md](REPORT.md).

Lessons baked into the tooling:

- We write `last.pt` on shutdown and checkpoint regularly (every 5
  epochs in the first run, tightened to every 2 in the resume run), so
  even a killed session leaves usable weights.
- `pix2pix_resume.ipynb` exists *because* of this incident — restoring
  optimizer state means a resumed run continues seamlessly rather than
  restarting Adam's momentum. `pix2pix_finish.ipynb` is the lighter
  variant for when you only need to recompute metrics + grids from a
  checkpoint without training further.

---

## 11. What the final numbers mean

| Metric | Value | Reading |
| --- | --- | --- |
| PSNR | 15.65 dB | Modest. Expected — the generator picks a coherent colour per sample, which often differs from the ground-truth colour, and per-pixel PSNR has no way to forgive that. |
| SSIM | 0.747 | Strong. Says the model is reproducing shoe geometry, sole shapes and large-scale structure faithfully. The skip connections are doing their job. |
| FID  | 93.79 | Moderate, training-length limited. The reference Pix2Pix paper trains for 200 epochs on this dataset; at 25 epochs the distribution of generated photos has not fully converged onto the real-photo manifold. FID fell from 106.55 (epoch 15) to 93.79 (epoch 25) and was still dropping. The qualitative grids look convincing — the FID gap is one of polish, not of category. |

If you ran the same notebook for the full 200-epoch schedule you would
expect SSIM to inch up further, PSNR to improve modestly, and FID to
drop substantially (the published Edges2Shoes FID baselines for fully
trained Pix2Pix sit roughly in the 24–35 range). What you would
**not** expect is a qualitative jump — Pix2Pix samples at 25 epochs
already capture all the failure modes and capabilities of the full
model; longer training mostly sharpens textures.

---

## 12. Glossary

| Term | Definition |
| --- | --- |
| **GAN** | Generative Adversarial Network — a generator and discriminator trained in opposition. |
| **cGAN** | Conditional GAN — both networks receive side information `x` and model `p(y \| x)`. |
| **U-Net** | Encoder/decoder convolutional architecture with skip connections from encoder to decoder at matching resolutions. |
| **PatchGAN** | Discriminator that scores `NxN` overlapping patches instead of the whole image. |
| **L1 loss** | Mean absolute error between two tensors. |
| **BCE-with-logits** | Sigmoid + binary cross-entropy fused for numerical stability. |
| **PSNR** | Per-pixel error expressed in decibels. Higher is better. |
| **SSIM** | Structural Similarity Index. Compares luminance/contrast/structure of local windows. Higher is better. |
| **FID** | Fréchet Inception Distance. Wasserstein distance between Gaussians fit to Inception-V3 features of real and generated images. Lower is better. |
| **Checkpoint** | A `.pt` file containing model weights, optimizer state and epoch counter — enough to resume training exactly. |
| **Edges2Shoes** | Standard benchmark of paired `(sketch, photo)` shoe images. |
| **Pix2Pix** | The cGAN-for-image-translation method by Isola et al., 2017, which this project implements. |
