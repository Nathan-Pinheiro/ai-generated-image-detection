"""Strategy 3: frozen foundation backbone + linear head.

The backbone (CLIP ViT-B/32 or DINOv2 ViT-S/14) is frozen and only used as a
feature extractor; a logistic-regression head is the only trained part.

Inputs are the same 128x128 arrays as in notebooks 0 and 2 (and the same
128 -> 64 -> 128 "resized" variant), upsampled to 224 for the backbone, so all
detectors see identical pixels.

Training-data variants for the head
-----------------------------------
plain : features of the original training images.
mixed : original + resized training images (as the promoted AE recipe).
aug   : original + N_AUG aggressively degraded copies of every training image
        (random downscale, Gaussian blur, heavy JPEG).  This is the recipe of
        the proposal: destroy high-frequency artefacts so the head must rely on
        what survives them.

Test variants
-------------
original, resized (protocol axes), plus jpeg (quality 50) and blur (sigma 1),
which test the compression robustness promised in the proposal.

Features are cached per backbone in cache/, so heads can be re-fitted in
seconds.  Usage from the project root:

    python 3-frozen-foundation-model/train_foundation.py
    python 3-frozen-foundation-model/train_foundation.py --backbones clip --limit 40 --ks 1   # smoke test
"""
import argparse
import io
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "images"
OUT = ROOT / "3-frozen-foundation-model"
CACHE = OUT / "cache"
GENERATORS = ["adm", "biggan", "glide", "midjourney", "stable_diffusion", "vqdm"]
SIZE, SMALL, BACKBONE_SIZE = 128, 64, 224
TEST_VARIANTS = ("original", "resized", "jpeg", "blur")
TRAIN_RECIPES = ("plain", "mixed", "aug")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BACKBONES = {
    # name: (Hugging Face id, normalisation mean, std)
    "clip": ("openai/clip-vit-base-patch32",
             (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
    "dino": ("facebook/dinov2-small",
             (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
}


# ---------------------------------------------------------------- images ----

def load_split(g, split, limit=None):
    arrays, labels = [], []
    for name, label in (("real", 0), ("fake", 1)):
        paths = sorted((DATA / g / split / name).glob("*.jpg"))[:limit]
        for p in paths:
            with Image.open(p) as f:
                arrays.append(np.asarray(f.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)))
            labels.append(label)
    return np.stack(arrays), np.array(labels)


def resized(arr):
    im = Image.fromarray(arr).resize((SMALL, SMALL), Image.Resampling.BILINEAR)
    return np.asarray(im.resize((SIZE, SIZE), Image.Resampling.BILINEAR))


def jpeg(im, quality):
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=int(quality))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def degrade(arr, kind):
    """Fixed test-time degradations."""
    if kind == "original":
        return arr
    if kind == "resized":
        return resized(arr)
    im = Image.fromarray(arr)
    if kind == "jpeg":
        return np.asarray(jpeg(im, 50))
    if kind == "blur":
        return np.asarray(im.filter(ImageFilter.GaussianBlur(1.0)))
    raise ValueError(kind)


def augment(arr, rng):
    """Aggressive random degradation used for the `aug` training recipe."""
    im = Image.fromarray(arr)
    if rng.random() < 0.5:
        im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if rng.random() < 0.5:
        n = max(32, int(SIZE * rng.uniform(0.25, 1.0)))
        im = im.resize((n, n), Image.Resampling.BILINEAR).resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    if rng.random() < 0.5:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.1, 2.0)))
    if rng.random() < 0.8:
        im = jpeg(im, rng.integers(10, 91))
    return np.asarray(im)


# -------------------------------------------------------------- backbone ----

class Frozen:
    def __init__(self, name):
        from transformers import AutoModel, CLIPVisionModelWithProjection

        model_id, mean, std = BACKBONES[name]
        self.name = name
        if name == "clip":
            self.model = CLIPVisionModelWithProjection.from_pretrained(model_id)
        else:
            self.model = AutoModel.from_pretrained(model_id)
        self.model.eval().requires_grad_(False).to(DEVICE)
        self.mean = torch.tensor(mean, device=DEVICE).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=DEVICE).view(1, 3, 1, 1)
        self.params = sum(p.numel() for p in self.model.parameters())

    @torch.no_grad()
    def __call__(self, x, batch=128):
        out = []
        for start in range(0, len(x), batch):
            b = torch.from_numpy(x[start:start + batch]).to(DEVICE).permute(0, 3, 1, 2).float() / 255
            b = F.interpolate(b, size=(BACKBONE_SIZE, BACKBONE_SIZE), mode="bicubic",
                              align_corners=False, antialias=True).clamp(0, 1)
            b = (b - self.mean) / self.std
            with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
                o = self.model(pixel_values=b)
            # CLIP: projected image embedding (512); DINOv2: CLS token (384).
            z = o.image_embeds if self.name == "clip" else o.last_hidden_state[:, 0]
            out.append(z.float().cpu().numpy())
        return np.concatenate(out)


def extract(name, n_aug, limit):
    """Return {(g, split, variant): (features, labels)}; cached on disk."""
    tag = f"{name}_aug{n_aug}" + (f"_lim{limit}" if limit else "")
    path = CACHE / f"{tag}.npz"
    if path.exists():
        data = np.load(path)
        feats = {tuple(k.split("|")): data[k] for k in data.files
                 if not k.startswith(("y|", "meta|"))}
        labels = {tuple(k.split("|")[1:]): data[k] for k in data.files if k.startswith("y|")}
        params = int(data["meta|params|0"]) if "meta|params|0" in data.files else 0
        print(f"{name}: features loaded from {path.name}", flush=True)
        return feats, labels, params

    backbone = Frozen(name)
    feats, labels = {}, {}
    for gi, g in enumerate(GENERATORS):
        started = time.time()
        for split in ("train", "test"):
            x, y = load_split(g, split, limit)
            labels[(g, split)] = y
            variants = ("original", "resized") if split == "train" else TEST_VARIANTS
            for v in variants:
                feats[(g, split, v)] = backbone(np.stack([degrade(a, v) for a in x]))
            if split == "train":
                for c in range(n_aug):
                    rng = np.random.default_rng(1000 * gi + c)
                    feats[(g, split, f"aug{c}")] = backbone(np.stack([augment(a, rng) for a in x]))
        print(f"{name}: {g} done in {time.time() - started:.0f}s", flush=True)

    CACHE.mkdir(parents=True, exist_ok=True)
    payload = {"|".join(k): v for k, v in feats.items()}
    payload.update({"y|" + "|".join(k): v for k, v in labels.items()})
    payload["meta|params|0"] = np.array(backbone.params)
    np.savez(path, **payload)
    return feats, labels, backbone.params


# ------------------------------------------------------------------ head ----

def folds(k):
    if k == 1:
        return [[g] for g in GENERATORS]
    if k == 5:
        return [[g for g in GENERATORS if g != held] for held in GENERATORS]
    return [[GENERATORS[(i + j) % len(GENERATORS)] for j in range(k)] for i in range(len(GENERATORS))]


def tpr_at_5(labels, values):
    fpr, tpr, _ = roc_curve(labels, values)
    return tpr[np.searchsorted(fpr, 0.05, side="right") - 1]


def training_set(feats, labels, generators, recipe, n_aug):
    """Stack features; `groups` ties every copy of an image to one CV group."""
    xs, ys, groups = [], [], []
    offset = 0
    for g in generators:
        y = labels[(g, "train")]
        ids = offset + np.arange(len(y))
        offset += len(y)
        variants = {"plain": ["original"], "mixed": ["original", "resized"],
                    "aug": ["original"] + [f"aug{c}" for c in range(n_aug)]}[recipe]
        for v in variants:
            xs.append(feats[(g, "train", v)])
            ys.append(y)
            groups.append(ids)
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(groups)


def fit_head(x, y, groups):
    # C is chosen by 3-fold CV on the training generators only (grouped so that
    # augmented copies of one image never straddle folds); no test data is used.
    cv = list(GroupKFold(n_splits=3).split(x, y, groups))
    return make_pipeline(
        StandardScaler(),
        LogisticRegressionCV(Cs=[0.001, 0.01, 0.1, 1.0], cv=cv, scoring="roc_auc",
                             class_weight="balanced", max_iter=3000),
    ).fit(x, y)


def run(name, feats, labels, params, ks, n_aug):
    rows = []
    dim = next(iter(feats.values())).shape[1]
    for recipe in TRAIN_RECIPES:
        if recipe == "aug" and n_aug == 0:
            continue
        for k in ks:
            for fold, train_generators in enumerate(folds(k)):
                started = time.time()
                head = fit_head(*training_set(feats, labels, train_generators, recipe, n_aug))
                C = float(head[-1].C_[0])
                for g in GENERATORS:
                    split = "seen" if g in train_generators else "unseen"
                    y = labels[(g, "test")]
                    for v in TEST_VARIANTS:
                        p = head.predict_proba(feats[(g, "test", v)])[:, 1]
                        rows.append({
                            "variant": f"{name}_{recipe}", "backbone": name, "recipe": recipe,
                            "k": k, "fold": fold, "split": split, "test_variant": v,
                            "generator": g,
                            "auc": roc_auc_score(y, p), "tpr5": tpr_at_5(y, p),
                            # real and fake evaluated separately (threshold 0.5,
                            # meaningful because the head is class-balanced)
                            "acc_real": float((p[y == 0] < 0.5).mean()),
                            "acc_fake": float((p[y == 1] >= 0.5).mean()),
                            "C": C, "params": params, "trainable": dim + 1,
                        })
                unseen = np.mean([r["auc"] for r in rows if r["variant"] == f"{name}_{recipe}"
                                  and r["k"] == k and r["fold"] == fold
                                  and r["split"] == "unseen" and r["test_variant"] == "original"]
                                 or [np.nan])
                print(f"{name}_{recipe} k={k} fold={fold + 1}/{len(folds(k))} "
                      f"unseen={unseen:.3f} C={C:g} {time.time() - started:.0f}s", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backbones", nargs="+", default=list(BACKBONES), choices=list(BACKBONES))
    parser.add_argument("--ks", nargs="+", type=int, default=[1, 3, 5])
    parser.add_argument("--n-aug", type=int, default=4, help="augmented copies per training image")
    parser.add_argument("--limit", type=int, default=None, help="images per class (smoke test)")
    parser.add_argument("--out", default="results.csv")
    args = parser.parse_args()
    assert DATA.is_dir(), "run `python download_data.py` first"
    print("device:", DEVICE, flush=True)

    rows = []
    for name in args.backbones:
        feats, labels, params = extract(name, args.n_aug, args.limit)
        rows += run(name, feats, labels, params, args.ks, args.n_aug)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / args.out, index=False)
    print(df.groupby(["variant", "k", "split", "test_variant"])["auc"].mean()
          .round(3).unstack("test_variant").to_string())


if __name__ == "__main__":
    main()
