# Detecting AI-Generated Images Beyond the Training Generator

Course project, Neural Networks and Deep Learning, 2026/2027.
Dataset: [GenImage](https://github.com/weili-thu/genimage), six generators,
with every generator held out in turn.

The project compares five detectors under the same protocol. Each one is
evaluated on two axes: **seen vs unseen generator**, and **original vs
resized image**.

| Folder | Status | Content |
|---|---|---|
| `0-baselines/` | done | Small CNN trained from scratch on real vs fake |
| `1-anomaly-detection/` | done | One-class auto-encoder on real images only, Mahalanobis / kNN / reconstruction scores |
| `2-auto-encoder/` | done | Auto-encoder + head: global 128-d latent, then baseline-sized spatial map trained jointly with reconstruction |
| `3-frozen-foundation-model/` | evaluated | Frozen pretrained CLIP and per-image pixel-learning features (`model.py`, `train.ipynb`, `results.ipynb`) |
| `4-generator-invariance/` | placeholder | Representation trained to be uninformative about the generator |
| `report/` | done | LaTeX paper (IEEEtran, 4 pages) |
| `history/` | archive | Earlier experiments and the first report draft |

Each numbered folder `0` to `3` contains `model.py` (model definitions),
`train.ipynb` (data loading, training, evaluation and CSV export) and
`results.ipynb` (tables and figures, reading only the saved CSV files). Each
experiment folder keeps all its CSV files in `results/`. Running `train.ipynb`
first generates the CSV files; `results.ipynb` raises an explicit error when
they are missing.

## Protocol

- Six generators: ADM, BigGAN, GLIDE, Midjourney, Stable Diffusion, VQDM.
- 400 training and 150 test images per class per generator.
- Cross-validation over 1, 3 and 5 training generators; the remaining
  generators are the unseen test set.
- "Resized" means downscaled 2× and back (128 → 64 → 128).
- Metrics: AUC and TPR at 5% false positives.

## Results so far

AUC, cross-validated over folds, original vs resized test images:

| Detector | Train | Seen orig | Seen res | Unseen orig | Unseen res |
|---|---|---|---|---|---|
| Baseline CNN | 1 gen | 0.84 | 0.73 | 0.57 | 0.52 |
| Baseline CNN | 3 gen | 0.87 | 0.63 | 0.61 | 0.53 |
| Baseline CNN | 5 gen | 0.83 | 0.60 | 0.69 | 0.53 |
| Baseline CNN | 5 gen, resized | 0.75 | 0.77 | 0.65 | 0.64 |
| Global-latent auto-encoder | 1 gen | 0.63 | 0.63 | 0.49 | 0.50 |
| Global-latent auto-encoder | 3 gen | 0.60 | 0.60 | 0.50 | 0.50 |
| Global-latent auto-encoder | 5 gen | 0.57 | 0.57 | 0.50 | 0.50 |
| Spatial joint auto-encoder | 1 gen | 0.89 | 0.80 | 0.58 | 0.53 |
| Spatial joint auto-encoder | 3 gen | 0.85 | 0.75 | 0.59 | 0.58 |
| Spatial joint auto-encoder | 5 gen | 0.79 | 0.73 | 0.61 | 0.57 |
| ViT-augmented auto-encoder | 1 gen | 0.87 | 0.82 | 0.56 | 0.54 |
| ViT-augmented auto-encoder | 3 gen | 0.84 | 0.75 | 0.58 | 0.56 |
| ViT-augmented auto-encoder | 5 gen | 0.78 | 0.73 | 0.60 | 0.57 |
| One-class (Mahalanobis) | 5 gen | 0.51 | 0.51 | 0.51 | 0.51 |
| Forest on anomaly features | 5 gen | 0.55 | 0.54 | 0.49 | 0.50 |

The baseline transfers partially to unseen generators and loses the signal
under resizing. The global-latent auto-encoder loses it in both cases: the
global latent discards the low-level cue and is already resizing-invariant. Its
baseline-sized replacement keeps the spatial 8x8x128 map, adds a light
decoder and trains the head jointly with reconstruction on mixed
original+resized inputs; it tracks the baseline and is clearly better on
resized images. Adding two transformer blocks on top of the CNN map (ViT
variant) matches this model but does not beat it: it is 0.010 AUC lower on
average and 0.023 lower in the worst cell, so it is reported as an ablation.
The one-class
detector is at chance on average, but per generator it ranges from 0.32 (VQDM)
to 0.69 (Midjourney), identically for seen/unseen and original/resized: it
measures a generator statistic, not fakeness.

Model sizes:

| Model | Parameters |
|---|---|
| Baseline CNN | 241,665 |
| Global-latent auto-encoder | 5,290,531 |
| Spatial joint auto-encoder | 414,804 |
| ViT-augmented auto-encoder | 688,212 |
| One-class Gaussian head (128-d) | 8,384 |
| Random forest (11 features) | 300 trees, non-parametric |
| Per-image pixel predictor (`model.py`) | 313 |
| Frozen CLIP image tower (`model.py`) | 87,849,216 |

The supervised forest is an ablation on the same anomaly features, not a
one-class method. It reaches 0.66 on seen generators at one generator, 0.60 at
three and 0.55 at five, but stays near chance on unseen ones (0.50, 0.47,
0.49): supervision exploits the features only where the generator is known.
Its importance is carried by kNN distance (0.20), Mahalanobis (0.15) and latent
norm (0.10); reconstruction errors stay near 0.07.
`1-anomaly-detection/results/feature_importance.csv` holds the per-fold values.

## Improvements tested

All proposed variants were compared per fold (k = 1, 3, 5) on the same four
cells as the originals. A variant is kept only if no cell loses more than
0.01 AUC; otherwise it is kept only as a reported ablation, not as the default.
Per-cell paired deltas are in `report/improvements/`; raw results are saved in
each experiment's `results/` folder (`0-baselines/results/improvements_*.csv`,
`1-anomaly-detection/results/improvements_features.csv`,
`2-auto-encoder/results/improvements_ae_aug.csv`,
`2-auto-encoder/results/improvements_ae_arch.csv`,
`2-auto-encoder/results/improvements_ae_vit.csv`).

| Experiment | Kept improvements | Rejected on at least one cell |
|---|---|---|
| `0-baselines/` | none (flip TTA, mixed original+resized training and JPEG/blur augmentation only trade axes) | all baseline variants tested |
| `1-anomaly-detection/` | Mahalanobis on concatenated VAE/NPR/spectral features; SD-VAE reconstruction score in its correct direction; DINOv2 one-class (non-inferior); supervised forests on CLIP/DINOv2/ResNet-18 features | CLIP one-class; forest on 11-feature augmented anomaly set; `maha_mixed` |
| `2-auto-encoder/` | baseline-sized spatial auto-encoder, head trained jointly with reconstruction on mixed original+resized inputs (`ae_joint_mix`) | photometric-augmented joint variant (better resized, worse original); adapted latent after augmentation; ViT-augmented variant (0.01 AUC lower on average) |
| `3-frozen-foundation-model/` | frozen CLIP probes reported as ablations for strategy 3 | colleague placeholder unchanged |
| `4-generator-invariance/` | nothing yet | placeholder |

## Run

This is a [uv](https://docs.astral.sh/uv/) project. With `uv` installed, create
the environment and download the dataset:

```bash
uv sync
uv run python download_data.py
```

Train the detectors and write the result CSVs:

```bash
uv run jupyter nbconvert --to notebook --execute --inplace 0-baselines/train.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace 1-anomaly-detection/train.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace 2-auto-encoder/train.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace 3-frozen-foundation-model/train.ipynb
```

Then regenerate the result notebooks (or open them interactively with
`uv run jupyter lab`):

```bash
uv run jupyter nbconvert --to notebook --execute --inplace 0-baselines/results.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace 1-anomaly-detection/results.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace 2-auto-encoder/results.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace 3-frozen-foundation-model/results.ipynb
```

`2-auto-encoder/train.ipynb` trains the global-latent AE, the spatial joint AE
(`ae_joint_mix` and `ae_joint_mixaug`), and the ViT-augmented AE (`vit_hybrid`),
and writes `results/results.csv`, `results/improvements_ae_arch.csv` and
`results/improvements_ae_vit.csv`. The result notebooks read the CSV files from
the other folders where they compare against the baseline or joint AE, so run
`0-baselines/train.ipynb` before the others.

Notebooks resolve `images/` by walking up from their own folder, so they work
from any subdirectory. The PyTorch CUDA 12.4 wheels are selected through
`pyproject.toml` on Windows and Linux; on other platforms `uv lock` uses the
default PyPI wheels.
