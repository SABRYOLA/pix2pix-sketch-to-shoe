# Sketch-to-Real Image Translation with Pix2Pix

**Course:** Neural Networks (Project 9 — Conditional GANs)
**Dataset:** Edges2Shoes (`balraj98/edges2shoes-dataset`)
**Author:** _your name_
**Date:** _fill in_

---

## 1. Introduction

This project implements **Pix2Pix** (Isola et al., 2017), a Conditional
GAN for image-to-image translation, and applies it to the Edges2Shoes
benchmark: given an edge-map sketch of a shoe, the model synthesizes a
photorealistic colour image while preserving the shape conveyed by the
sketch.

The work delivers the three contributions listed in the project brief:

1. an **image-to-image translation framework** built on a conditional
   adversarial objective,
2. **structural preservation** of sketch content via U-Net skip
   connections and an L1 reconstruction term, and
3. **photorealistic synthesis** verified by qualitative samples and
   standard image-quality metrics (PSNR, SSIM, FID).

## 2. Dataset

**Edges2Shoes** contains paired `(sketch, photo)` images, each stored
as a single `512x256` RGB image with the sketch on the left and the
photo on the right. The release used here is the Kaggle re-packaging
[`balraj98/edges2shoes-dataset`](https://www.kaggle.com/datasets/balraj98/edges2shoes-dataset):

| Split | # pairs |
| --- | --- |
| train | ~49,800 |
| val   | 200    |

**Preprocessing.** Each pair is loaded, split into its two halves,
resized to `286x286`, randomly cropped to `256x256`, and horizontally
flipped with probability 0.5 (training only). Both halves are
normalized to `[-1, 1]` so they match the generator's `Tanh` output
range.

## 3. Method

### 3.1 Generator — U-Net

The generator is an 8-down / 8-up U-Net. Each encoder block is
`Conv2d(4x4, stride 2) -> BatchNorm -> LeakyReLU(0.2)`; each decoder
block is `ConvTranspose2d(4x4, stride 2) -> BatchNorm -> ReLU`, and the
final layer is followed by `Tanh`. Dropout (`p=0.5`) is applied in the
innermost three encoder/decoder blocks to inject stochasticity without
needing an explicit noise input. **Skip connections** concatenate
matching-resolution encoder features onto each decoder block, which lets
fine-grained sketch geometry bypass the bottleneck and reach the
output.

Parameter count: **~54 M**.

### 3.2 Discriminator — 70x70 PatchGAN

The discriminator scores `70x70` overlapping patches of the
`(sketch, image)` pair instead of the whole image. It receives the
sketch and the candidate photo concatenated along the channel axis, so
it judges both realism and conditioning consistency. The final output
is a `30x30` grid of logits; the loss averages over the grid.

Parameter count: **~2.8 M**.

### 3.3 Loss

```
L_G = BCE(D(sketch, G(sketch)), 1) + lambda * || G(sketch) - real ||_1
L_D = 0.5 * ( BCE(D(sketch, real), 1) + BCE(D(sketch, G(sketch)), 0) )
```

with `lambda = 100`. The L1 term is what makes Pix2Pix sharp and
stable: the adversarial term pushes for realism, while L1 anchors the
output to the ground-truth photo at low frequencies.

### 3.4 Optimization

| Setting | Value |
| --- | --- |
| Optimizer | Adam, betas = (0.5, 0.999) |
| Learning rate | 2e-4 (constant) |
| Batch size | 8 |
| Image size | 256 x 256 |
| Epochs trained | 25 (eval uses the final checkpoint, epoch **25**) |
| Hardware | Kaggle T4 GPU |
| Seed | 42 |

> Training was run in two Kaggle "Save & Run All" sessions. The first
> session reached epoch 15 before hitting the 12-hour wall-clock limit.
> A second session resumed from the `ckpt_015.pt` checkpoint — restoring
> the generator, discriminator and both optimizer states — and continued
> for 10 more epochs to **epoch 25** (~42 min/epoch, well inside the
> budget). Checkpoints were written every 2 epochs on the resume run;
> all results below use the final epoch-25 weights.

## 4. Results

### 4.1 Quantitative metrics

Computed on the 200-pair validation split with `metrics.py` (PSNR and
SSIM via `torchmetrics`, FID via Inception-V3 pool features).

| Metric | Value | Direction |
| --- | --- | --- |
| PSNR (dB) | **15.65** | higher is better |
| SSIM | **0.747** | higher is better |
| FID  | **93.79** | lower is better |

For reference, the table below shows how the metrics improved over the
extra 10 epochs of the resumed run:

| Metric | Epoch 15 | Epoch 25 |
| --- | --- | --- |
| PSNR (dB) | 15.37 | **15.65** |
| SSIM | 0.742 | **0.747** |
| FID  | 106.55 | **93.79** |

**Reading the numbers.** SSIM `0.747` is a strong score — the
structural-similarity index focuses on luminance, contrast and local
structure, and `>0.7` indicates the generator is reproducing shoe
geometry and material structure faithfully. PSNR `15.65 dB` is modest;
this is expected for image-to-image translation where the conditional
output is one of many valid photos (e.g. a sketch can map to any
plausible colour and material), so per-pixel error is harsh.

FID dropped from `106.55` at epoch 15 to `93.79` at epoch 25 — a
~12-point improvement that confirms the output distribution is still
moving onto the photo manifold. The reference Pix2Pix paper trains for
200 epochs on this dataset, so at 25 epochs the Inception-feature
distance to the real distribution remains above the long-schedule
baseline, but the consistent downward trend (alongside steadily
falling L1, section 4.3) shows the model had not yet plateaued. The
qualitative grids in section 4.2 confirm that the model has learned the
mapping convincingly — the remaining gap is one of polish, not of mode.

### 4.2 Qualitative samples

The columns in each grid are **sketch | generated | real**, six
examples per grid, drawn in order from the held-out validation split.

![Grid 0](outputs/inference/grids/grid_00.png)
![Grid 1](outputs/inference/grids/grid_01.png)
![Grid 2](outputs/inference/grids/grid_02.png)
![Grid 3](outputs/inference/grids/grid_03.png)
![Grid 4](outputs/inference/grids/grid_04.png)
![Grid 5](outputs/inference/grids/grid_05.png)

Highlights:

- **Shape fidelity.** Generated shoes match the input sketch silhouette
  and internal structure tightly — the skip connections in the U-Net
  carry high-frequency edge information directly to the output, so
  laces, stitching and sole contours are preserved.
- **Material plausibility.** The model invents convincing leathers,
  canvas weaves and rubber soles even though no explicit material
  conditioning is provided. Where the sketch shows perforations or
  stitching, the rendered shoe respects them.
- **Colour is a free variable.** Because the sketch carries no colour
  information, the generator commits to a coherent palette per sample
  rather than copying the ground-truth colour. This is the expected
  one-to-many behaviour and is the main driver of low PSNR scores even
  when outputs are visually realistic.
- **Failure modes.** Heels and very thin straps are sometimes blurred,
  and high-heeled silhouettes occasionally come out shorter than the
  input sketch — likely because most training shoes are flats / casual
  styles, biasing the prior.

### 4.3 Per-epoch progress

Fixed-batch grids saved each epoch under `outputs/samples/` show the
shift from blurry colour blobs → sharper silhouettes → photoreal
texture. Columns are the same six samples throughout, rows are
(sketch, generated, real).

| Epoch 1 | Epoch 8 | Epoch 16 |
| --- | --- | --- |
| ![](outputs/samples/epoch_001.png) | ![](outputs/samples/epoch_008.png) | ![](outputs/samples/epoch_016.png) |

By epoch 8 the model has the silhouette and broad colour palette right
but textures are still soft; by epoch 16 fine details (stitching,
material grain, sole shading) have emerged, and the final epoch-25
checkpoint (used for the inference grids in section 4.2) sharpens them
further.

**Resumed-run diagnostics.** The loss curves below cover the resumed
epochs (16→25). The L1 reconstruction term falls monotonically
(0.166→0.155) while the adversarial losses stay stable — the generator
keeps improving fidelity without the discriminator collapsing, which is
why FID continued to drop over these epochs.

![Resume loss curves](outputs/loss_curves_resume.png)

## 5. Discussion

- **Why Pix2Pix works on this task.** The sketch fully determines
  geometry, so a conditional model with strong reconstruction loss can
  succeed where an unconditional GAN would collapse modes. The PatchGAN
  discriminator focuses capacity on local texture realism, leaving
  global structure to the L1 term.
- **Limits of metrics.** PSNR and SSIM are reference-based and penalize
  the model for choosing a different colour or texture than the ground
  truth even when the generated shoe is itself realistic — this is
  intrinsic to one-to-many mappings. FID compares distributions of
  Inception features and is closer to a perceptual judgement of
  realism, but it is sensitive to training length.
- **Effect of the short schedule.** The original Pix2Pix recipe is 200
  epochs of Adam at `lr=2e-4`; the run reported here covers 25 epochs
  (constrained by Kaggle's free-tier compute budget, split across two
  resumed sessions). FID improved from 106.55 to 93.79 over the last 10
  epochs and L1 was still falling at epoch 25, so the model had not yet
  converged — the qualitative samples already look convincing, but the
  FID number remains above the published baseline and would be expected
  to keep dropping with a longer schedule.
- **Possible extensions.** (a) Replace BatchNorm with InstanceNorm to
  improve sample diversity. (b) Try a CycleGAN-style unpaired loss to
  drop the dependence on aligned data. (c) Condition on a colour-hint
  channel for controllable output colour. (d) Larger U-Net or longer
  training to close the FID gap.

## 6. Reproducing

See [`README.md`](README.md) for full instructions. Short version:

1. Open [`pix2pix_kaggle.ipynb`](notebooks/pix2pix_kaggle.ipynb) on Kaggle, GPU
   T4 x1, Internet On.
2. **Save Version → Save & Run All** (so the run survives if your
   browser tab disconnects). Outputs land in
   `/kaggle/working/outputs/`.
3. If the session is cut short before the final checkpoint, use
   [`pix2pix_resume.ipynb`](notebooks/pix2pix_resume.ipynb): it pulls the latest
   `ckpt_NNN.pt` from a Kaggle dataset via `kagglehub`, restores the G,
   D and optimizer states, and continues training to the target epoch
   before recomputing metrics + sample grids. (The epoch-25 results in
   this report were produced exactly this way, resuming from
   `ckpt_015.pt`.) To only recompute metrics + grids without further
   training, use [`pix2pix_finish.ipynb`](notebooks/pix2pix_finish.ipynb).

## 7. References

- Isola, P., Zhu, J.-Y., Zhou, T., & Efros, A. A. (2017).
  *Image-to-Image Translation with Conditional Adversarial Networks.*
  CVPR.
- Ronneberger, O., Fischer, P., & Brox, T. (2015). *U-Net:
  Convolutional Networks for Biomedical Image Segmentation.* MICCAI.
- Heusel, M., Ramsauer, H., Unterthiner, T., Nessler, B., & Hochreiter,
  S. (2017). *GANs Trained by a Two Time-Scale Update Rule Converge to
  a Local Nash Equilibrium.* NeurIPS. (FID metric.)
- Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P. (2004).
  *Image Quality Assessment: From Error Visibility to Structural
  Similarity.* IEEE TIP. (SSIM metric.)
