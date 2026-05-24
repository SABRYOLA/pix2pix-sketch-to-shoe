# Pix2Pix Sketch-to-Real (Edges2Shoes)

Project 9 from the course menu: a Conditional GAN that maps shoe edge
sketches to photorealistic shoe images.

## Repository layout

```
.
├── README.md          # this file
├── REPORT.md          # the project report (metrics + sample grids)
├── EXPLANATION.md     # deep-dive walkthrough of every concept and file
├── requirements.txt
├── src/               # Python modules (also runnable as CLIs)
├── notebooks/         # self-contained Kaggle notebooks
└── outputs/           # metrics.json + sample/inference images
```

| File | Purpose |
| --- | --- |
| `src/models.py` | U-Net generator + 70x70 PatchGAN discriminator |
| `src/dataset.py` | Loader for paired side-by-side AB images |
| `src/train.py` | Training loop (CLI + importable `train()`) |
| `src/metrics.py` | PSNR / SSIM / FID evaluation |
| `src/generate.py` | Inference: sample grids + individual images |
| `src/utils.py` | Seeding, checkpoint I/O, grid saver |
| `notebooks/pix2pix_kaggle.ipynb` | One-click Kaggle notebook (self-contained) |
| `REPORT.md` | The report — metrics, sample grids, discussion |

## If training was cut short

Two options depending on what you want:

### Option A — Continue training ([notebooks/pix2pix_resume.ipynb](notebooks/pix2pix_resume.ipynb))

Picks up from your last checkpoint and trains additional epochs. Default
target is **epoch 25** (10 more from `ckpt_015.pt`), ~7.5h on a T4. Saves
checkpoints every 2 epochs going forward so the next interruption costs
less. Runs eval + sample generation at the end.

### Option B — Ship as-is ([notebooks/pix2pix_finish.ipynb](notebooks/pix2pix_finish.ipynb))

Skips training entirely; only runs evaluation + sample generation from
the saved checkpoint (~25 min on a T4, mostly the dataset download).

Steps:

1. In your interrupted notebook on Kaggle: click **Output** (right
   pane) → drill into `outputs/checkpoints/` → right-click the latest
   `ckpt_NNN.pt` → **Download**.
2. <https://www.kaggle.com/datasets> → **New Dataset** → upload that
   `.pt` file. Title it e.g. `pix2pix-edges2shoes-ckpt15`.
3. **New Notebook** → import `notebooks/pix2pix_finish.ipynb` → **Settings**:
   GPU T4 x1, Internet On.
4. **Add Data** → search your dataset from step 2 → attach.
5. **Save Version → Save & Run All**.
6. Output: `outputs/metrics.json` (paste numbers into [REPORT.md](REPORT.md))
   and `outputs/inference/grids/*.png` (embed in the report).

---

## Run on Kaggle (recommended)

1. Go to <https://www.kaggle.com/code> -> **New Notebook**.
2. **Settings -> Accelerator -> GPU T4 x1** (P100 also works).
3. **Settings -> Internet -> On** (needed for `kagglehub`).
4. **File -> Import notebook** and upload `notebooks/pix2pix_kaggle.ipynb`.
5. **Run All**. The notebook writes the project modules into
   `/kaggle/working/`, downloads
   [`balraj98/edges2shoes-dataset`](https://www.kaggle.com/datasets/balraj98/edges2shoes-dataset)
   via `kagglehub` (cached between sessions), trains, evaluates, and
   saves grids.
6. **Save Version -> Save & Run All** so Kaggle preserves
   `/kaggle/working/outputs/` as downloadable artifacts.

If your local environment can't reach Kaggle, generate an API token at
<https://www.kaggle.com/settings/account> -> *Create New Token* and drop
`kaggle.json` into `~/.kaggle/` (or `%USERPROFILE%\.kaggle\` on Windows).

### Expected wall-clock

- T4, batch 8, 256x256, 30 epochs, full ~50k Edges2Shoes train split: ~4-5 h
- Drop to 10 epochs for a faster sanity-pass (~1.5 h, weaker metrics).

## Run locally (CLI)

```powershell
pip install torch torchvision torchmetrics[image] tqdm pillow matplotlib

# Edges2Shoes folders contain side-by-side paired PNG/JPG images.
python src/train.py --train-dir path/to/edges2shoes/train `
                    --val-dir   path/to/edges2shoes/val `
                    --out-dir   ./outputs --epochs 30

python src/metrics.py --val-dir path/to/edges2shoes/val `
                      --checkpoint ./outputs/checkpoints/last.pt

python src/generate.py --val-dir path/to/edges2shoes/val `
                       --checkpoint ./outputs/checkpoints/last.pt `
                       --out-dir ./outputs/inference
```

`--sketch-side right` if your dataset has the photo on the left.

## Architecture (one-paragraph summary)

- **Generator:** U-Net with 8 encoder + 8 decoder blocks. Each encoder
  step is `Conv4x4 -> BN -> LeakyReLU(0.2)` with stride 2; decoder is the
  symmetric `ConvT4x4 -> BN -> ReLU` (+ dropout in the inner 3 blocks for
  stochasticity). Skip connections concatenate matching-depth feature
  maps. Output is `Tanh` in `[-1, 1]`.
- **Discriminator:** 70x70 PatchGAN. Inputs are sketch + image
  concatenated channel-wise; output is a grid of real/fake logits.
- **Loss:** `BCEWithLogits(adversarial) + 100 * L1(generated, real)`.
- **Optimizer:** Adam, `lr=2e-4`, `betas=(0.5, 0.999)`.

This matches the original Isola et al. recipe.

## What gets produced

```
outputs/
  checkpoints/
    ckpt_005.pt, ckpt_010.pt, ...  # every save_every epochs
    last.pt
  samples/
    epoch_001.png, epoch_002.png, ...  # fixed-batch progress (sketch|fake|real)
  inference/
    grids/grid_00.png, ...    # held-out comparison grids for the report
    singles/gen_000.png, sketch_000.png, real_000.png, ...
  loss_curves.png
  history.json     # per-epoch G/D/L1 losses
  metrics.json     # final PSNR/SSIM/FID
```
