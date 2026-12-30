"""Model definitions for the generator-invariant detectors."""

import torch
import torch.nn as nn


class GradReverse(torch.autograd.Function):
    """Identity in the forward pass, gradient times -coeff in the backward pass."""

    @staticmethod
    def forward(ctx, x, coeff):
        ctx.coeff = coeff
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.coeff * grad, None


def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1),
        nn.BatchNorm2d(cout),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class Invariant(nn.Module):
    """128-d feature extractor with a real/fake head and a generator head.

    kind="cnn":  baseline CNN trunk on 128x128 images.
    kind="clip": small MLP adapter on frozen 512-d CLIP embeddings.
    """

    def __init__(self, kind, n_generators):
        super().__init__()
        self.kind = kind
        if kind == "cnn":
            self.features = nn.Sequential(
                block(3, 32), block(32, 64), block(64, 128), block(128, 128)
            )
        else:
            self.features = nn.Sequential(
                nn.Linear(512, 256),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(256, 128),
                nn.ReLU(),
            )
        self.real_fake = nn.Linear(128, 1)
        self.generator = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, n_generators)
        )

    def embed(self, x):
        z = self.features(x)
        return z.mean((2, 3)) if self.kind == "cnn" else z

    def forward(self, x, coeff=0.0, return_z=False):
        z = self.embed(x)
        out = (
            self.real_fake(z).squeeze(1),
            self.generator(GradReverse.apply(z, coeff)),
        )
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


def count_params(model):
    """Detector parameters, without the generator head that is only used in training."""
    return sum(
        p.numel()
        for name, p in model.named_parameters()
        if not name.startswith("generator")
    )
