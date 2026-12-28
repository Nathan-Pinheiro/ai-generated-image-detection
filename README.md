# Detecting AI-Generated Images Beyond the Training Generator

Detectors of AI-generated images work well on the generators they were trained on, but often fail on new generators or on resized images. This project measures that gap and tests what reduces it. We compare a small CNN with five other approaches on images from six GenImage generators: ADM, BigGAN, GLIDE, Midjourney, Stable Diffusion and VQDM.

All parts follow the same protocol: training on 1, 3 or 5 generators, and testing on seen and unseen generators, with original and resized images. The main metric is AUC.

Frozen CLIP features transfer best to unseen generators, and training on resized images makes CLIP more robust to resizing. No detector solves both problems. The full results are in the [report](report/main.pdf).

Authors: Nathan Pinheiro and Krzysztof Czerenko (Neural Networks and Deep Learning, 2026/2027).

## Project structure

| Path | Content |
|---|---|
| [`docs/problem_definition.md`](docs/problem_definition.md) | Research question, dataset and first plan |
| [`docs/protocol.md`](docs/protocol.md) | Data split, cross-validation and evaluation |
| [`src/download_data.py`](src/download_data.py) | Downloads the images into `images/` |
| [`src/`](src) | One folder per approach (see below) |
| [`report/`](report) | Report: LaTeX source and PDF |

| Part | Approach |
|---|---|
| [`0-baselines`](src/0-baselines) | Small CNN trained from scratch |
| [`1-anomaly-detection`](src/1-anomaly-detection) | One-class detection, trained on real images only |
| [`2-auto-encoder`](src/2-auto-encoder) | Auto-encoders with a real/fake head |
| [`3-frozen-foundation-model`](src/3-frozen-foundation-model) | Linear head on frozen CLIP features |
| [`4-generator-invariance`](src/4-generator-invariance) | Features trained to hide which generator made an image (DANN, MMD) |
| [`5-tiny-networks`](src/5-tiny-networks) | One tiny network fitted on each image |

Every part has the same layout:

- `model.py`: model definitions;
- `train.ipynb`: training and evaluation, writes the CSV files in `results/`;
- `results.ipynb`: reads the CSV files, draws the figures in `figures/` and lists the findings.

To understand a part, start with its `results.ipynb`. It can be read on GitHub without running anything.

## Run the experiments

### 1. Install

The project uses Python 3.11 and [uv](https://docs.astral.sh/uv/). On Windows and Linux, uv installs PyTorch with CUDA 12.4, which also runs on a CPU.

```bash
uv sync
```

### 2. Download the images

```bash
uv run python src/download_data.py
```

This downloads a 700 MB archive and keeps 6,600 images (about 170 MB) in `images/`. The notebooks need this folder, including the `results.ipynb` ones.

### 3. Redraw the figures

The CSV files are in the repository, so the figures can be redrawn without training:

```bash
uv run jupyter nbconvert --to notebook --execute --inplace src/0-baselines/results.ipynb
```

Replace the folder name to run another part.

### 4. Train

```bash
uv run jupyter nbconvert --to notebook --execute --inplace src/0-baselines/train.ipynb
```

- **Overwritten files:** training replaces the CSV files in `results/`. Part 4 is the exception: it skips the folds that are already saved, so delete its CSV files to train again.
- **Order:** the parts can be trained in any order. The `results.ipynb` of Parts 1, 2, 3 and 5 also read the results of Part 0, and Part 3 reads those of Part 2.
- **Quick test:** set `QUICK = True` at the top of `train.ipynb` for a short run (not available in Part 3). Parts 4 and 5 write to separate `*_quick` files. Parts 0, 1 and 2 overwrite the real CSV files, so restore them afterwards with `git restore`.
- **Time:** a GPU is recommended for Parts 0 and 2. On a CPU, Part 4 takes about 2 hours, and Part 5 took about 25 minutes with ten parallel processes, so expect longer in the notebook.
- **Cache:** Parts 3, 4 and 5 store extracted features in `cache/`. Delete that folder after changing `model.py` or the images.

To work in the notebooks directly, run `uv run jupyter lab`.

### 5. Build the report

This needs a LaTeX installation with the `IEEEtran` package:

```bash
cd report
latexmk -pdf main.tex
```
