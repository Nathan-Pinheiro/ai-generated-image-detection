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
| `2-auto-encoder/` | done | Auto-encoder + head: global 128-d latent, spatial joint model, and a frozen reconstruction probe |
| `3-frozen-foundation-model/` | placeholder | Frozen foundation backbone + light head (second author) |
| `4-generator-invariance/` | placeholder | Representation trained to be uninformative about the generator |
| `report/` | done | LaTeX paper (IEEEtran, 4 pages) |
| `history/` | archive | Earlier experiments and the first report draft |

Each numbered folder contains one notebook and, after execution, a `results.csv`
and a `figures/` folder.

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
| Frozen auto-encoder | 1 gen | 0.79 | 0.77 | 0.54 | 0.53 |
| Frozen auto-encoder | 3 gen | 0.74 | 0.72 | 0.58 | 0.57 |
| Frozen auto-encoder | 5 gen | 0.70 | 0.69 | 0.60 | 0.59 |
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
A frozen reconstruction probe (same encoder, encoder frozen, linear head;
241,665 parameters at inference) is much weaker on seen generators (0.70–0.79)
and does not improve unseen originals (0.54–0.60); its smaller seen–unseen gap
comes from losing seen signal, not from better transfer. It is, however,
nearly resize-invariant: at k=5 it drops only 0.01 (0.70→0.69 seen,
0.60→0.59 unseen), and it beats the original-trained baseline on resized test
images. The one-class
detector is at chance on average, but per generator it ranges from 0.32 (VQDM)
to 0.69 (Midjourney), identically for seen/unseen and original/resized: it
measures a generator statistic, not fakeness.

Model sizes:

| Model | Parameters |
|---|---|
| Baseline CNN | 241,665 |
| Global-latent auto-encoder | 5,290,531 |
| Spatial joint auto-encoder | 414,804 |
| Frozen auto-encoder probe (encoder + linear head) | 241,665 |
| ViT-augmented auto-encoder | 688,212 |
| One-class Gaussian head (128-d) | 8,384 |
| Random forest (11 features) | 300 trees, non-parametric |
| Frozen CLIP ViT-B/32 (placeholder) | 151M |
| Frozen DINOv2 ViT-S/14 (placeholder) | 22M |

The supervised forest is an ablation on the same anomaly features, not a
one-class method. It reaches 0.66 on seen generators at one generator, 0.60 at
three and 0.55 at five, but stays near chance on unseen ones (0.50, 0.47,
0.49): supervision exploits the features only where the generator is known.
Its importance is carried by kNN distance (0.20), Mahalanobis (0.15) and latent
norm (0.10); reconstruction errors stay near 0.07. `feature_importance.csv`
holds the per-fold values.

## Improvements tested

All proposed variants were compared per fold (k = 1, 3, 5) on the same four
cells as the originals. A variant is kept only if no cell loses more than
0.01 AUC; otherwise it is kept only as a reported ablation, not as the default.
Per-cell paired deltas are in `report/improvements/`; raw results are saved
next to each experiment (`0-baselines/improvements_*.csv`,
`1-anomaly-detection/improvements_features.csv`,
`2-auto-encoder/improvements_ae_aug.csv`,
`2-auto-encoder/improvements_ae_arch.csv`,
`2-auto-encoder/improvements_ae_frozen.csv`,
`2-auto-encoder/improvements_ae_vit.csv`).

| Experiment | Kept improvements | Rejected on at least one cell |
|---|---|---|
| `0-baselines/` | none (flip TTA, mixed original+resized training and JPEG/blur augmentation only trade axes) | all baseline variants tested |
| `1-anomaly-detection/` | Mahalanobis on concatenated VAE/NPR/spectral features; SD-VAE reconstruction score in its correct direction; DINOv2 one-class (non-inferior); supervised forests on CLIP/DINOv2/ResNet-18 features | CLIP one-class; forest on 11-feature augmented anomaly set; `maha_mixed` |
| `2-auto-encoder/` | baseline-sized spatial auto-encoder, head trained jointly with reconstruction on mixed original+resized inputs (`ae_joint_mix`) | photometric-augmented joint variant (better resized, worse original); adapted latent after augmentation; ViT-augmented variant (0.01 AUC lower on average); frozen reconstruction probe (lower seen, no unseen gain) |
| `3-frozen-foundation-model/` | frozen CLIP probes reported as ablations for strategy 3 | colleague placeholder unchanged |
| `4-generator-invariance/` | nothing yet | placeholder |

## Run

```
pip install -r requirements.txt
python download_data.py
jupyter nbconvert --to notebook --execute --inplace 0-baselines/baseline.ipynb
jupyter nbconvert --to notebook --execute --inplace 1-anomaly-detection/anomaly.ipynb
jupyter nbconvert --to notebook --execute --inplace 2-auto-encoder/autoencoder.ipynb
```

To retrain the auto-encoder variants:

```
python 2-auto-encoder/train_ae.py --variants joint --ks 1 3 5 --mix --out improvements_ae_arch_mix.csv
python 2-auto-encoder/train_ae.py --variants joint --ks 1 3 5 --mix --augment --out improvements_ae_arch_mixaug.csv
python 2-auto-encoder/train_ae.py --variants frozen --ks 1 3 5 --mix --out improvements_ae_frozen.csv
python 2-auto-encoder/train_ae.py --variants vit_hybrid --ks 1 3 5 --mix --epochs 25 --out improvements_ae_vit.csv
```

The committed `2-auto-encoder/improvements_ae_arch.csv` concatenates these two
runs and labels them `ae_joint_mix` / `ae_joint_mixaug`; the notebook reads that
file.

Notebooks resolve `images/` by walking up from their own folder, so they work
from any subdirectory.
