"""Strategy 4: generator-invariant representation (domain-adversarial training).

A feature extractor feeds two heads:

* a real/fake head (the detector);
* a generator head that tries to tell which training generator a *fake* image
  came from.  It sits behind a gradient-reversal layer (GRL, Ganin & Lempitsky
  2015), so the extractor is pushed to make fakes from different generators
  indistinguishable while keeping them separable from real images.

The adversarial weight `lam` is ramped up with the usual DANN schedule;
lam = 0 is the reference (same model, same data, generator head has no effect
on the features).  With one training generator there is nothing to tell apart,
so only k = 3 and k = 5 are run.

DANN can "win" by fooling its own generator head while the generator stays
linearly decodable (observed here on CLIP features).  The second method, `mmd`,
has no adversary: it adds lam * MMD between the features of each generator's
fakes and those of the other generators, directly pulling the fake
distributions together.

Two extractors
--------------
cnn  : the baseline CNN trunk (4 conv blocks, 8x8x128 -> pooled 128-d), trained
       from scratch on 128x128 images, mixed original/resized as in notebooks 2-3.
clip : a small MLP adapter (512 -> 256 -> 128) on frozen CLIP ViT-B/32
       embeddings, reusing the feature cache of notebook 3.

Diagnostics
-----------
* AUC / TPR@5% / real and fake accuracy, as in notebook 3 (four test variants);
* a generator probe: logistic regression predicting the generator of test fakes
  from the learned 128-d features (5-fold CV), over the seen generators and over
  all six.  It should drop as lam grows if the representation becomes invariant.

Early stopping uses a 10 % validation split of the training images (not the test
set).  Usage from the project root:

    uv run python src/4-generator-invariance/train_invariance.py
    uv run python src/4-generator-invariance/train_invariance.py --models clip --ks 5 --tag _smoke   # CLIP only, ~5 min
"""
import argparse
import io
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageFilter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SRC = Path(__file__).resolve().parent.parent
ROOT = SRC.parent
DATA = ROOT / "images"
OUT = SRC / "4-generator-invariance"
RESULTS = OUT / "results"
CLIP_CACHE = SRC / "3-frozen-foundation-model" / "cache" / "clip_aug4.npz"
GENERATORS = ["adm", "biggan", "glide", "midjourney", "stable_diffusion", "vqdm"]
SIZE, SMALL, BATCH = 128, 64, 128
TEST_VARIANTS = ("original", "resized", "jpeg", "blur")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------ data ----

def degrade(arr, kind):
    if kind == "original":
        return arr
    im = Image.fromarray(arr)
    if kind == "resized":
        im = im.resize((SMALL, SMALL), Image.Resampling.BILINEAR)
        return np.asarray(im.resize((SIZE, SIZE), Image.Resampling.BILINEAR))
    if kind == "jpeg":
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=50)
        buf.seek(0)
        return np.asarray(Image.open(buf).convert("RGB"))
    if kind == "blur":
        return np.asarray(im.filter(ImageFilter.GaussianBlur(1.0)))
    raise ValueError(kind)


def load_images(limit):
    """{(g, split, variant): uint8 array}, {(g, split): labels}."""
    x, y = {}, {}
    for g in GENERATORS:
        for split in ("train", "test"):
            arrays, labels = [], []
            for name, label in (("real", 0), ("fake", 1)):
                for p in sorted((DATA / g / split / name).glob("*.jpg"))[:limit]:
                    with Image.open(p) as f:
                        arrays.append(np.asarray(f.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)))
                    labels.append(label)
            arrays = np.stack(arrays)
            y[(g, split)] = np.array(labels)
            for v in (("original", "resized") if split == "train" else TEST_VARIANTS):
                x[(g, split, v)] = arrays if v == "original" else np.stack([degrade(a, v) for a in arrays])
        print(f"images: {g} loaded", flush=True)
    return x, y


def load_clip(limit):
    """Same layout as load_images, from the notebook-3 feature cache."""
    assert CLIP_CACHE.exists(), f"legacy notebook-3 CLIP feature cache missing: {CLIP_CACHE}"
    data = np.load(CLIP_CACHE)
    x, y = {}, {}
    for g in GENERATORS:
        for split in ("train", "test"):
            labels = data[f"y|{g}|{split}"]
            keep = np.ones(len(labels), bool)
            if limit:
                keep = np.concatenate([np.arange((labels == c).sum()) < limit for c in (0, 1)])
            y[(g, split)] = labels[keep]
            for v in (("original", "resized") if split == "train" else TEST_VARIANTS):
                x[(g, split, v)] = data[f"{g}|{split}|{v}"][keep]
    return x, y


# ----------------------------------------------------------------- model ----

class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, coeff):
        ctx.coeff = coeff
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.coeff * grad, None


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(), nn.MaxPool2d(2))


class Invariant(nn.Module):
    def __init__(self, kind, n_generators):
        super().__init__()
        self.kind = kind
        if kind == "cnn":
            self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 128))
        else:
            self.features = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.2),
                                          nn.Linear(256, 128), nn.ReLU())
        self.real_fake = nn.Linear(128, 1)
        self.generator = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, n_generators))

    def embed(self, x):
        z = self.features(x)
        return z.mean((2, 3)) if self.kind == "cnn" else z

    def forward(self, x, coeff=0.0, return_z=False):
        z = self.embed(x)
        out = self.real_fake(z).squeeze(1), self.generator(GradReverse.apply(z, coeff))
        return (*out, z) if return_z else out


def mmd(a, b):
    """Squared MMD with a sum of Gaussian kernels (bandwidths around the median distance)."""
    z = torch.cat([a, b])
    d = torch.cdist(z, z).pow(2)
    scale = d.detach().median().clamp_min(1e-6)
    k = sum(torch.exp(-d / (scale * s)) for s in (0.5, 1.0, 2.0))
    n = len(a)
    return k[:n, :n].mean() + k[n:, n:].mean() - 2 * k[:n, n:].mean()


def invariance_penalty(z, g):
    """Mean MMD between each generator's fakes and the fakes of the other generators."""
    terms = []
    for c in g.unique():
        inside = g == c
        if inside.sum() >= 2 and (~inside).sum() >= 2:
            terms.append(mmd(z[inside], z[~inside]))
    return torch.stack(terms).mean() if terms else z.sum() * 0


def to_input(kind, x):
    t = torch.from_numpy(x)
    if kind == "cnn":
        t = t.permute(0, 3, 1, 2).float() / 255
    return t.float()


@torch.no_grad()
def predict(model, x, embed=False):
    model.eval()
    out = []
    for s in range(0, len(x), 512):
        b = to_input(model.kind, x[s:s + 512]).to(DEVICE)
        out.append((model.embed(b) if embed else torch.sigmoid(model(b)[0])).cpu().numpy())
    return np.concatenate(out)


def train(kind, x, y, generators, method, lam, epochs, patience, seed=0):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    # training pool: original + resized versions; 10% of images held out for early stopping
    tr_o, tr_r, tr_y, tr_g, va_x, va_y = [], [], [], [], [], []
    for gi, g in enumerate(generators):
        labels = y[(g, "train")]
        val = np.zeros(len(labels), bool)
        for c in (0, 1):
            idx = np.flatnonzero(labels == c)
            val[rng.choice(idx, max(1, len(idx) // 10), replace=False)] = True
        tr_o.append(x[(g, "train", "original")][~val])
        tr_r.append(x[(g, "train", "resized")][~val])
        tr_y.append(labels[~val])
        tr_g.append(np.full((~val).sum(), gi))
        va_x.append(x[(g, "train", "original")][val])
        va_y.append(labels[val])
    tr_o, tr_r = np.concatenate(tr_o), np.concatenate(tr_r)
    tr_y, tr_g = np.concatenate(tr_y), np.concatenate(tr_g)
    va_x, va_y = np.concatenate(va_x), np.concatenate(va_y)

    model = Invariant(kind, len(generators)).to(DEVICE)
    lr = 1e-3
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4 if kind == "clip" else 0)
    bce, ce = nn.BCEWithLogitsLoss(), nn.CrossEntropyLoss()
    n = len(tr_y)
    steps_total = epochs * int(np.ceil(n / BATCH))
    step, best, best_state, best_epoch, wait = 0, -1.0, None, 0, 0
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            use_resized = rng.random(len(idx)) < 0.5
            xb = np.where(use_resized.reshape(-1, *([1] * (tr_o.ndim - 1))), tr_r[idx], tr_o[idx])
            if kind == "cnn":
                flip = rng.random(len(idx)) < 0.5
                xb[flip] = xb[flip][:, :, ::-1]
            xb = to_input(kind, np.ascontiguousarray(xb)).to(DEVICE)
            yb = torch.from_numpy(tr_y[idx]).float().to(DEVICE)
            gb = torch.from_numpy(tr_g[idx]).long().to(DEVICE)
            # DANN schedule: adversarial coefficient ramps from 0 to lam
            p = step / steps_total
            ramp = 2 / (1 + np.exp(-10 * p)) - 1
            coeff = lam * ramp if method == "dann" else 0.0
            logits, gen_logits, z = model(xb, coeff, return_z=True)
            loss = bce(logits, yb)
            fake = yb > 0.5
            if fake.any() and len(generators) > 1:
                # the generator head always learns (coeff only scales the reversed gradient);
                # with lam = 0 it cannot change the features
                loss = loss + ce(gen_logits[fake], gb[fake])
                if method == "mmd" and lam > 0:
                    loss = loss + lam * ramp * invariance_penalty(z[fake], gb[fake])
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
        auc = roc_auc_score(va_y, predict(model, va_x))
        if auc > best:
            best, best_epoch, wait = auc, epoch + 1, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model, best_epoch


# ------------------------------------------------------------ evaluation ----

def folds(k):
    if k == 1:
        return [[g] for g in GENERATORS]
    if k == 5:
        return [[g for g in GENERATORS if g != held] for held in GENERATORS]
    return [[GENERATORS[(i + j) % len(GENERATORS)] for j in range(k)] for i in range(len(GENERATORS))]


def tpr_at_5(labels, values):
    fpr, tpr, _ = roc_curve(labels, values)
    return tpr[np.searchsorted(fpr, 0.05, side="right") - 1]


def generator_probe(z, g):
    """5-fold CV accuracy of a logistic regression predicting the generator."""
    probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0))
    return float(cross_val_score(probe, z, g, cv=StratifiedKFold(5, shuffle=True, random_state=0)).mean())


def probes(model, x, y, train_generators):
    zs, gs = [], []
    for gi, g in enumerate(GENERATORS):
        fake = y[(g, "test")] == 1
        zs.append(predict(model, x[(g, "test", "original")][fake], embed=True))
        gs.append(np.full(fake.sum(), gi))
    z, g = np.concatenate(zs), np.concatenate(gs)
    seen = np.isin(g, [GENERATORS.index(t) for t in train_generators])
    return generator_probe(z[seen], g[seen]), generator_probe(z, g)


def run(kind, x, y, configs, ks, epochs, patience, rows, probe_rows, save):
    """Append to rows / probe_rows; folds already in probe_rows are skipped (resume)."""
    done = {(r["variant"], r["k"], r["fold"]) for r in probe_rows}
    for method, lam in configs:
        name = f"{kind}_ref" if lam == 0 else f"{kind}_{method}{lam:g}"
        for k in ks:
            for fold, train_generators in enumerate(folds(k)):
                if (name, k, fold) in done:
                    continue
                started = time.time()
                model, best_epoch = train(kind, x, y, train_generators, method, lam, epochs, patience)
                params = sum(p.numel() for n_, p in model.named_parameters() if not n_.startswith("generator"))
                for g in GENERATORS:
                    split = "seen" if g in train_generators else "unseen"
                    labels = y[(g, "test")]
                    for v in TEST_VARIANTS:
                        p = predict(model, x[(g, "test", v)])
                        rows.append({
                            "model": kind, "method": method, "lam": lam, "variant": name,
                            "k": k, "fold": fold, "split": split, "test_variant": v, "generator": g,
                            "auc": roc_auc_score(labels, p), "tpr5": tpr_at_5(labels, p),
                            "acc_real": float((p[labels == 0] < 0.5).mean()),
                            "acc_fake": float((p[labels == 1] >= 0.5).mean()),
                            "best_epoch": best_epoch, "params": params,
                        })
                probe_seen, probe_all = probes(model, x, y, train_generators)
                probe_rows.append({"model": kind, "method": method, "lam": lam, "variant": name,
                                   "k": k, "fold": fold, "probe_seen": probe_seen,
                                   "chance_seen": 1 / k, "probe_all": probe_all, "chance_all": 1 / 6})
                unseen = np.mean([r["auc"] for r in rows if r["variant"] == name
                                  and r["k"] == k and r["fold"] == fold and r["split"] == "unseen"
                                  and r["test_variant"] == "original"])
                print(f"{name} k={k} fold={fold + 1}/{len(folds(k))} unseen={unseen:.3f} "
                      f"probe_all={probe_all:.2f} epoch={best_epoch} {time.time() - started:.0f}s", flush=True)
                save()  # after every fold, so an interrupted run loses at most one fold


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["clip", "cnn"], choices=["clip", "cnn"])
    parser.add_argument("--dann-lams", nargs="*", type=float, default=[1.0, 10.0])
    parser.add_argument("--mmd-lams", nargs="*", type=float, default=[1.0, 10.0])
    parser.add_argument("--no-ref", action="store_true", help="skip the lam = 0 reference")
    parser.add_argument("--ks", nargs="+", type=int, default=[3, 5])
    parser.add_argument("--limit", type=int, default=None, help="images per class (smoke test)")
    parser.add_argument("--tag", default="", help="suffix for the output files")
    args = parser.parse_args()
    print("device:", DEVICE, flush=True)
    configs = ([] if args.no_ref else [("ref", 0.0)]) \
        + [("dann", lam) for lam in args.dann_lams] + [("mmd", lam) for lam in args.mmd_lams]

    RESULTS.mkdir(parents=True, exist_ok=True)
    results_path, probes_path = RESULTS / f"results{args.tag}.csv", RESULTS / f"probes{args.tag}.csv"
    rows, probe_rows = [], []
    if probes_path.exists() and results_path.exists():  # resume an interrupted run
        rows = pd.read_csv(results_path).to_dict("records")
        probe_rows = pd.read_csv(probes_path).to_dict("records")
        print(f"resuming: {len(probe_rows)} folds already done", flush=True)

    def save():
        pd.DataFrame(rows).to_csv(results_path, index=False)
        pd.DataFrame(probe_rows).to_csv(probes_path, index=False)

    for kind in args.models:
        x, y = load_clip(args.limit) if kind == "clip" else load_images(args.limit)
        epochs, patience = (200, 20) if kind == "clip" else (20, 5)
        run(kind, x, y, configs, args.ks, epochs, patience, rows, probe_rows, save)

    df, pr = pd.DataFrame(rows), pd.DataFrame(probe_rows)
    print(df.groupby(["variant", "k", "split", "test_variant"])["auc"].mean()
          .round(3).unstack("test_variant").to_string())
    print(pr.groupby(["variant", "k"])[["probe_seen", "chance_seen", "probe_all"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
