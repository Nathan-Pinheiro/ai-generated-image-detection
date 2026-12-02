"""Train simple fake-image detectors on GenImage and store their scores in a CSV.

Protocol mirrors demo.ipynb: train on every generator but a held-out one, then
score the in-domain test splits (seen) and the held-out generator (unseen).
Each model stops early and keeps its best weights.

    python generate_baselines.py
    python generate_baselines.py --holdout adm --epochs 40
    python generate_baselines.py --models tiny_cnn wide_cnn --output data/baselines.csv

Use commands/generate_baselines.bat to write data/baselines.csv.
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset

DATA = Path("images")
GENERATORS = ["adm", "biggan", "glide", "midjourney", "stable_diffusion", "vqdm"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Decoded and resized images are kept in RAM so epochs skip JPEG decoding.
CACHE: dict[Path, torch.Tensor] = {}


class Images(Dataset):
    def __init__(self, paths, labels, size, train=False):
        self.paths, self.labels, self.size, self.train = paths, labels, size, train

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        image = CACHE.get(path)
        if image is None:
            with Image.open(path) as file:
                image = file.convert("RGB").resize((self.size, self.size))
            image = torch.from_numpy(np.array(image))
            CACHE[path] = image
        if self.train and torch.rand(()) < 0.5:
            image = torch.flip(image, dims=[1])
        return image.permute(2, 0, 1).float() / 255, self.labels[index]


def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1),
        nn.BatchNorm2d(cout),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class ConvDetector(nn.Module):
    def __init__(self, widths):
        super().__init__()
        layers, cin = [], 3
        for cout in widths:
            layers.append(block(cin, cout))
            cin = cout
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(cin, 1)

    def forward(self, x):
        return self.head(self.features(x).mean((2, 3))).squeeze(1)


class PixelMLP(nn.Module):
    def __init__(self, size, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * size * size, hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(1)


# name, description, builder
BASELINES = [
    ("tiny_cnn", "3 conv blocks, 16-32-64 channels", lambda size: ConvDetector((16, 32, 64))),
    ("small_cnn", "4 conv blocks, 32-64-128-128 channels", lambda size: ConvDetector((32, 64, 128, 128))),
    ("wide_cnn", "4 conv blocks, 64-128-256-256 channels", lambda size: ConvDetector((64, 128, 256, 256))),
    ("pixel_mlp", "MLP on raw pixels, 2 x 256 hidden units", lambda size: PixelMLP(size)),
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DATA, help="folder with <generator>/<split>/{real,fake}")
    parser.add_argument("--output", type=Path, default=Path("data/baselines.csv"))
    parser.add_argument("--generators", nargs="+", default=GENERATORS)
    parser.add_argument("--holdout", default="midjourney", help="generator kept out of training")
    parser.add_argument("--models", nargs="+", default=None, help="subset of baseline names to run")
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def load_split(data, generator, split):
    paths, labels = [], []
    for name, label in (("real", 0), ("fake", 1)):
        for path in sorted((data / generator / split / name).glob("*.jpg")):
            paths.append(path)
            labels.append(label)
    return paths, labels


def evaluate(model, generator, split, args):
    paths, labels = load_split(args.data, generator, split)
    loader = DataLoader(Images(paths, labels, args.size), batch_size=128)
    scores, targets = [], []
    model.eval()
    with torch.no_grad():
        for images, batch_targets in loader:
            scores.append(torch.sigmoid(model(images.to(DEVICE))).cpu().numpy())
            targets.append(batch_targets.numpy())
    scores, targets = np.concatenate(scores), np.concatenate(targets)
    fpr, tpr, _ = roc_curve(targets, scores)
    caught = tpr[np.searchsorted(fpr, 0.05, side="right") - 1]
    return roc_auc_score(targets, scores), caught


def train_model(model, generators, args):
    paths, labels = [], []
    for generator in generators:
        generator_paths, generator_labels = load_split(args.data, generator, "train")
        paths += generator_paths
        labels += generator_labels

    loader = DataLoader(
        Images(paths, labels, args.size, train=True),
        batch_size=args.batch_size,
        shuffle=True,
    )
    model = model.to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = nn.BCEWithLogitsLoss()

    best_auc, best_epoch, best_state, wait = -1.0, 0, None, 0

    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for images, targets in loader:
            images, targets = images.to(DEVICE), targets.float().to(DEVICE)
            loss = loss_fn(model(images), targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(targets)

        seen_auc = np.mean([evaluate(model, g, "test", args)[0] for g in generators])
        print(f"  epoch {epoch + 1:02d}  loss {total / len(paths):.3f}  seen AUC {seen_auc:.3f}")

        if seen_auc > best_auc:
            best_auc, best_epoch, wait = seen_auc, epoch + 1, 0
            best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        else:
            wait += 1
            if wait >= args.patience:
                print(f"  early stop at epoch {epoch + 1}, keeping epoch {best_epoch} (seen AUC {best_auc:.3f})")
                break

    model.load_state_dict(best_state)
    return model, best_epoch, epoch + 1


def main():
    args = parse_args()
    if args.epochs < 1:
        raise SystemExit("--epochs must be >= 1")
    if args.holdout not in args.generators:
        raise SystemExit(f"--holdout {args.holdout} is not in --generators")
    if len(args.generators) < 2:
        raise SystemExit("need at least two generators (one is held out)")

    missing = [g for g in args.generators if not (args.data / g / "train").is_dir()]
    if missing:
        raise SystemExit(f"missing generators in {args.data}: {', '.join(missing)} -- run `python download_data.py` first")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    seen_generators = [g for g in args.generators if g != args.holdout]
    print(f"device: {DEVICE}")
    print(f"train on: {', '.join(seen_generators)}")
    print(f"holdout: {args.holdout}")
    print(f"image size: {args.size}  epochs: {args.epochs}  patience: {args.patience}")

    rows = []
    for name, description, build in BASELINES:
        if args.models and name not in args.models:
            continue

        print(f"\n{name}: {description}")
        model = build(args.size)
        params = sum(p.numel() for p in model.parameters())
        print(f"  parameters: {params:,}")

        start = time.time()
        model, best_epoch, epochs_run = train_model(model, seen_generators, args)
        seconds = time.time() - start

        seen = [evaluate(model, g, "test", args) for g in seen_generators]
        unseen = evaluate(model, args.holdout, "test", args)
        row = {
            "model": name,
            "description": description,
            "params": params,
            "size_mb": round(params * 4 / 1e6, 2),
            "seen_generators": ", ".join(seen_generators),
            "unseen_generator": args.holdout,
            "seen_auc": round(float(np.mean([metric[0] for metric in seen])), 4),
            "seen_tpr5": round(float(np.mean([metric[1] for metric in seen])), 4),
            "unseen_auc": round(float(unseen[0]), 4),
            "unseen_tpr5": round(float(unseen[1]), 4),
            "best_epoch": best_epoch,
            "epochs_run": epochs_run,
            "seconds": round(seconds, 1),
        }
        rows.append(row)
        print(f"  seen AUC {row['seen_auc']:.3f}  unseen AUC {row['unseen_auc']:.3f}  ({seconds:.0f}s)")

    if not rows:
        raise SystemExit("no baselines selected -- check --models")

    frame = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    print(f"\nwrote {args.output} ({len(frame)} rows)")
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
