
"""Baseline-sized auto-encoder variants for the GenImage project.

Variants
--------
wide   : unsupervised auto-encoder whose latent is the full 8x8x128 feature map
         instead of a 128-d global vector.  A logistic head reads the flattened
         map.  Tests whether the tiny global bottleneck is what kills the cue.
joint  : baseline-sized convolutional encoder/decoder with a real/fake head,
         trained with BCE + reconstruction.  The reconstruction term keeps the
         resize robustness of an auto-encoder, the BCE keeps the fake cue.
vit    : the same encoder/decoder/head recipe with a pure small ViT encoder
         (patch 16, 64 tokens, width 96, depth 4, 520k parameters).
vit_hybrid: baseline CNN trunk followed by two pre-norm transformer blocks
         (128-d, 64 tokens, 688k parameters).  This is the transformer
         comparison reported in the paper; it is not a new default.
joint_ft: reconstruction pre-training followed by BCE fine-tuning (same net).
frozen : reconstruction-only auto-encoder (same encoder/decoder as joint),
         then the encoder is frozen and a linear head is fitted on the pooled
         features.  Tests whether a frozen reconstruction code transfers
         better to unseen generators and resized images than joint training.

All variants are evaluated on the same k=1/3/5 protocol and the four cells.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.transforms.v2.functional as TF
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "images"
OUT = ROOT / "2-auto-encoder"
GENERATORS = ["adm", "biggan", "glide", "midjourney", "stable_diffusion", "vqdm"]
SIZE, SMALL, BATCH = 128, 64, 128
EPOCHS = 20
PATIENCE = 5
LR = 1e-3
VIT_DIM, VIT_DEPTH, VIT_HEADS, VIT_PATCH = 96, 4, 4, 16
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True


def load_variants(g, split):
    paths, labels = [], []
    for name, label in (("real", 0), ("fake", 1)):
        for p in sorted((DATA / g / split / name).glob("*.jpg")):
            paths.append(p)
            labels.append(label)
    orig = np.stack([
        np.asarray(Image.open(p).convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR))
        for p in paths
    ])
    small = np.stack([
        np.asarray(Image.fromarray(im).resize((SMALL, SMALL), Image.Resampling.BILINEAR))
        for im in orig
    ])
    resized = np.stack([
        np.asarray(Image.fromarray(im).resize((SIZE, SIZE), Image.Resampling.BILINEAR))
        for im in small
    ])
    return labels, orig, resized


print("loading images", flush=True)
ARRAYS = {}
for g in GENERATORS:
    ARRAYS[g] = {}
    for split in ("train", "test"):
        ARRAYS[g][split] = load_variants(g, split)
        print(g, split, len(ARRAYS[g][split][0]), flush=True)


class Images(Dataset):
    def __init__(self, xo, xr, y, train=False, mix=False, augment=False):
        self.xo, self.xr, self.y = xo, xr, y
        self.train, self.mix, self.augment = train, mix, augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        arr = self.xr if (self.train and self.mix and torch.rand(()) < 0.5) else self.xo
        image = torch.from_numpy(arr[i]).permute(2, 0, 1)
        if self.train:
            if torch.rand(()) < 0.5:
                image = TF.horizontal_flip(image)
            if self.augment:
                if torch.rand(()) < 0.5:
                    s = float(torch.empty(()).uniform_(0.5, 1.0))
                    image = TF.resize(image, [max(64, int(SIZE * s))] * 2, antialias=True)
                    image = TF.resize(image, [SIZE, SIZE], antialias=True)
                if torch.rand(()) < 0.5:
                    image = TF.jpeg(image, quality=int(torch.empty(()).uniform_(30, 100)))
                if torch.rand(()) < 0.3:
                    image = TF.gaussian_blur(image, kernel_size=[3, 5], sigma=[0.1, 1.5])
        return image.float() / 255, float(self.y[i])


def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(), nn.MaxPool2d(2)
    )


class WideAE(nn.Module):
    """Unsupervised AE keeping a spatial 8x8x128 latent."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 128))
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.ConvTranspose2d(16, 3, 4, 2, 1), nn.Sigmoid(),
        )

    def encode(self, x):
        return self.encoder(x).flatten(1)

    def forward(self, x):
        return self.decoder(self.encoder(x))


class JointAE(nn.Module):
    """Baseline-sized encoder/decoder plus a real/fake head."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 128))
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.ConvTranspose2d(16, 3, 4, 2, 1), nn.Sigmoid(),
        )
        self.head = nn.Linear(128, 1)

    def encode(self, x):
        return self.encoder(x).mean((2, 3))

    def forward(self, x):
        feat = self.encoder(x)
        return self.decoder(feat), self.head(feat.mean((2, 3))).squeeze(1)


class ViTAE(nn.Module):
    """Small ViT auto-encoder: 8x8 patch tokens, light decoder, linear head."""

    def __init__(self, dim=VIT_DIM, depth=VIT_DEPTH, heads=VIT_HEADS, patch=VIT_PATCH):
        super().__init__()
        self.patch = nn.Conv2d(3, dim, kernel_size=patch, stride=patch)
        self.grid = SIZE // patch
        self.pos = nn.Parameter(torch.zeros(1, self.grid ** 2, dim))
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=2 * dim, dropout=0.0,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 1)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(dim, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.ConvTranspose2d(16, 3, 4, 2, 1), nn.Sigmoid(),
        )
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)

    def encode(self, x):
        tokens = self.patch(x).flatten(2).transpose(1, 2) + self.pos
        return self.norm(self.blocks(tokens)).mean(1)

    def forward(self, x):
        b = x.shape[0]
        tokens = self.patch(x).flatten(2).transpose(1, 2) + self.pos
        tokens = self.norm(self.blocks(tokens))
        recon = self.decoder(tokens.transpose(1, 2).reshape(b, -1, self.grid, self.grid))
        return recon, self.head(tokens.mean(1)).squeeze(1)


class HybridViTAE(nn.Module):
    """CNN trunk followed by a two-block ViT, then decoder and head."""

    def __init__(self, depth=2, heads=4):
        super().__init__()
        dim = 128
        self.encoder = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 128))
        self.pos = nn.Parameter(torch.zeros(1, 8 * 8, dim))
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=2 * dim, dropout=0.0,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 1)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(dim, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.ConvTranspose2d(16, 3, 4, 2, 1), nn.Sigmoid(),
        )
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)

    def encode(self, x):
        tokens = self.encoder(x).flatten(2).transpose(1, 2) + self.pos
        return self.norm(self.blocks(tokens)).mean(1)

    def forward(self, x):
        feat = self.encoder(x)
        b, c = feat.shape[0], feat.shape[1]
        tokens = feat.flatten(2).transpose(1, 2) + self.pos
        tokens = self.norm(self.blocks(tokens))
        recon = self.decoder(tokens.transpose(1, 2).reshape(b, c, 8, 8))
        return recon, self.head(tokens.mean(1)).squeeze(1)


def params(model):
    return sum(p.numel() for p in model.parameters())


def make_loader(generators, mix, augment):
    xo = np.concatenate([ARRAYS[g]["train"][1] for g in generators])
    xr = np.concatenate([ARRAYS[g]["train"][2] for g in generators])
    y = np.concatenate([ARRAYS[g]["train"][0] for g in generators])
    return xo, xr, y, DataLoader(
        Images(xo, xr, y, train=True, mix=mix, augment=augment),
        batch_size=BATCH, shuffle=True,
    )


def seen_auc(model, generators, joint):
    values = []
    for g in generators:
        labels = ARRAYS[g]["test"][0]
        values.append(roc_auc_score(labels, score(model, ARRAYS[g]["test"][1], joint)))
    return float(np.mean(values))


@torch.no_grad()
def score(model, x, joint):
    model.eval()
    out = []
    for start in range(0, len(x), 256):
        b = torch.from_numpy(x[start:start + 256]).permute(0, 3, 1, 2).float().to(DEVICE) / 255
        if joint:
            out.append(torch.sigmoid(model(b)[1]).cpu().numpy())
        else:
            out.append(model.encode(b).cpu().numpy())
    return np.concatenate(out)


def train_wide(generators, mix, augment, seed=0):
    xo, xr, y, loader = make_loader(generators, mix, augment)
    torch.manual_seed(seed)
    model = WideAE().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()
    for epoch in range(EPOCHS):
        model.train()
        total = 0.0
        for images, _ in loader:
            images = images.to(DEVICE)
            recon = model(images)
            loss = loss_fn(recon, images) + 1e-4 * model.encode(images).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(images)
        if (epoch + 1) % max(1, EPOCHS // 4) == 0:
            print(f"    wide epoch {epoch + 1:02d} loss {total / len(xo):.4f}", flush=True)
    return model, fit_head(score(model, xo, False), y)


def fit_head(z, y):
    return make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")
    ).fit(z, y)


def train_frozen(generators, mix, augment, seed=0):
    """Reconstruction-only AE, frozen encoder, linear probe on pooled features."""
    xo, xr, y, loader = make_loader(generators, mix, augment)
    torch.manual_seed(seed)
    model = JointAE().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()
    for epoch in range(EPOCHS):
        model.train()
        total = 0.0
        for images, _ in loader:
            images = images.to(DEVICE)
            recon, _ = model(images)
            loss = loss_fn(recon, images)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(images)
        if (epoch + 1) % max(1, EPOCHS // 4) == 0:
            print(f"    frozen epoch {epoch + 1:02d} loss {total / len(xo):.4f}", flush=True)
    for p in model.encoder.parameters():
        p.requires_grad = False
    model.eval()
    z = score(model, xo, False)
    labels = y
    if mix:
        z = np.concatenate([z, score(model, xr, False)])
        labels = np.concatenate([y, y])
    return model, fit_head(z, labels), EPOCHS


def train_joint(generators, mix, augment, lambd=1.0, pretrain=0, seed=0,
                model_cls=JointAE, lr=LR, epochs=EPOCHS):
    xo, xr, y, loader = make_loader(generators, mix, augment)
    torch.manual_seed(seed)
    model = model_cls().to(DEVICE)
    if model_cls is ViTAE:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=lr)
    bce, mse = nn.BCEWithLogitsLoss(), nn.MSELoss()

    if pretrain:
        for epoch in range(pretrain):
            model.train()
            for images, _ in loader:
                images = images.to(DEVICE)
                loss = mse(model(images)[0], images)
                opt.zero_grad()
                loss.backward()
                opt.step()

    best_auc, best_state, best_epoch, wait = -1.0, None, 0, 0
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for images, targets in loader:
            images, targets = images.to(DEVICE), targets.float().to(DEVICE)
            recon, logits = model(images)
            loss = bce(logits, targets) + lambd * mse(recon, images)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(images)
        auc = seen_auc(model, generators, True)
        if auc > best_auc:
            best_auc, best_epoch, wait = auc, epoch + 1, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
        if (epoch + 1) % 5 == 0:
            print(f"    {model_cls.__name__} epoch {epoch + 1:02d} loss {total / len(xo):.4f}"
                  f" seen {auc:.3f}", flush=True)
    model.load_state_dict(best_state)
    return model, best_epoch


def folds(k):
    if k == 1:
        return [[g] for g in GENERATORS]
    if k == 5:
        return [[g for g in GENERATORS if g != held] for held in GENERATORS]
    return [[GENERATORS[(i + j) % len(GENERATORS)] for j in range(k)] for i in range(len(GENERATORS))]


def tpr_at_5(labels, values):
    fpr, tpr, _ = roc_curve(labels, values)
    return tpr[np.searchsorted(fpr, 0.05, side="right") - 1]


def run(variant, ks, mix, augment, lambd, pretrain, lr=LR, epochs=EPOCHS):
    rows = []
    for k in ks:
        for fold, train_generators in enumerate(folds(k)):
            unseen = [g for g in GENERATORS if g not in train_generators]
            started = time.time()
            if variant == "wide":
                model, head = train_wide(train_generators, mix, augment)
                best_epoch = EPOCHS
            elif variant == "frozen":
                model, head, best_epoch = train_frozen(generators=train_generators,
                                                       mix=mix, augment=augment)
            else:
                model_cls = {"vit": ViTAE, "vit_hybrid": HybridViTAE}.get(variant, JointAE)
                model, best_epoch = train_joint(
                    train_generators, mix, augment, lambd, pretrain,
                    model_cls=model_cls, lr=lr, epochs=epochs,
                )
                head = None

            joint = variant not in ("wide", "frozen")
            nparams = params(model.encoder) + 129 if variant == "frozen" else params(model)
            for split, generators in (("seen", train_generators), ("unseen", unseen)):
                for g in generators:
                    labels = ARRAYS[g]["test"][0]
                    for test_variant, idx in (("original", 1), ("resized", 2)):
                        values = score(model, ARRAYS[g]["test"][idx], joint)
                        if not joint:
                            values = head.predict_proba(values)[:, 1]
                        rows.append({
                            "variant": variant, "k": k, "fold": fold, "split": split,
                            "test_variant": test_variant, "generator": g,
                            "auc": roc_auc_score(labels, values),
                            "tpr5": tpr_at_5(labels, values),
                            "seconds": time.time() - started,
                            "best_epoch": best_epoch,
                            "params": nparams,
                        })
            unseen_auc = np.mean([
                r["auc"] for r in rows
                if r["k"] == k and r["fold"] == fold and r["split"] == "unseen"
                and r["test_variant"] == "original"
            ])
            print(f"{variant} k={k} fold={fold + 1}/{len(folds(k))} unseen={unseen_auc:.3f}"
                  f" {time.time() - started:.0f}s", flush=True)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["wide", "joint"])
    ap.add_argument("--ks", nargs="+", type=int, default=[1, 3, 5])
    ap.add_argument("--mix", action="store_true")
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--lambd", type=float, default=1.0)
    ap.add_argument("--pretrain", type=int, default=0)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--out", default="improvements_ae_arch_run.csv")
    args = ap.parse_args()

    print("params wide", params(WideAE()), "joint", params(JointAE()),
          "frozen", params(JointAE().encoder) + 129,
          "vit", params(ViTAE()), "vit_hybrid", params(HybridViTAE()), flush=True)
    frames = []
    for variant in args.variants:
        frames.append(run(variant, args.ks, args.mix, args.augment,
                          args.lambd, args.pretrain, args.lr, args.epochs))
    result = pd.concat(frames, ignore_index=True)
    path = OUT / args.out
    result.to_csv(path, index=False)
    print("saved", path)
    print(result.groupby(["variant", "k", "split", "test_variant"])["auc"].mean().round(3).to_string())


if __name__ == "__main__":
    main()
