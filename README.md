# Detecting AI-Generated Images Beyond the Training Generator

Course project, Neural Networks and Deep Learning, 2026/2027.
Dataset: [GenImage](https://github.com/weili-thu/genimage), six generators,
**midjourney** held out.

The project compares four detectors under the same protocol. Each one is
evaluated on two axes: **seen vs unseen generator**, and **original vs
resized image**.

| Folder | Status | Content |
|---|---|---|
| `0-baselines/` | done | Small CNN trained from scratch on real vs fake |
| `1-anomaly-detection/` | placeholder | One-class / anomaly detection on real images only |
| `2-auto-encoder/` | done | Auto-encoder latent + classification head, with a resizing adapter |
| `3-frozen-foundation-model/` | placeholder | Frozen foundation backbone + light head (second author) |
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
| Auto-encoder + head | 5 gen | 0.57 | 0.57 | 0.50 | 0.50 |
| Auto-encoder + adapter | 5 gen | 0.57 | 0.57 | 0.50 | 0.50 |

The baseline transfers partially to unseen generators and loses the signal
under resizing. The compact auto-encoder loses it in both cases: the latent
discards the low-level cue and is already resizing-invariant.

## Run

```
pip install -r requirements.txt
python download_data.py
jupyter nbconvert --to notebook --execute --inplace 0-baselines/baseline.ipynb
jupyter nbconvert --to notebook --execute --inplace 2-auto-encoder/autoencoder.ipynb
```

Notebooks resolve `images/` by walking up from their own folder, so they work
from any subdirectory.
