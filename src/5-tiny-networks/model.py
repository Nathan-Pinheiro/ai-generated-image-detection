"""Model definitions for the tiny networks fitted on one image each."""

import numpy as np
import torch

HIDDEN = 12
STEPS, BATCH, EVALUATION = 300, 256, 4000
CHECKPOINTS = (1, 3, 10, 30, 100, 300)
LEARNING_RATE = 0.01
CURVE = 1 + len(CHECKPOINTS)  # errors, including the one before training
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Same initial weights and same relative pixel positions for every image, so that
# learning curves and final weights can be compared between images. Pixels are drawn with
# replacement, so the evaluation pixels overlap with the training pixels.
_rng = np.random.default_rng(7)
_W0 = _rng.normal(0, 1 / np.sqrt(24), (24, HIDDEN)).astype(np.float32)
_V0 = _rng.normal(0, 1 / np.sqrt(HIDDEN), HIDDEN).astype(np.float32)
_ROWS = _rng.random(STEPS * BATCH + EVALUATION)
_COLS = _rng.random(STEPS * BATCH + EVALUATION)


def n_features(kind):
    """Learning curve + weights: 7 + 313 for grey, 7 + 241 for colour."""
    inputs = 24 if kind == "grey" else 18
    return CURVE + inputs * HIDDEN + 2 * HIDDEN + 1


def pixel_task(images, kind):
    """Inputs (B, n, D) and targets (B, n) of the per-image regression.

    grey:   predict a pixel from its 24 neighbours in a 5x5 window.
    colour: predict the green detail from the red and blue detail in a 3x3 window.
    """
    size = images.shape[1]
    rows = torch.from_numpy((2 + _ROWS * (size - 4)).astype(np.int64)).to(DEVICE)
    cols = torch.from_numpy((2 + _COLS * (size - 4)).astype(np.int64)).to(DEVICE)
    x = torch.from_numpy(images).to(DEVICE).float()
    radius = 2 if kind == "grey" else 1
    offsets = [
        (dy, dx)
        for dy in range(-radius, radius + 1)
        for dx in range(-radius, radius + 1)
    ]
    centre = len(offsets) // 2

    if kind == "grey":
        grey = 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]
        flat = grey.flatten(1)
        neighbours = torch.stack(
            [
                flat[:, (rows + dy) * size + cols + dx]
                for dy, dx in offsets
                if (dy, dx) != (0, 0)
            ],
            dim=2,
        )
        mean = neighbours.mean(2, keepdim=True)
        return neighbours - mean, flat[:, rows * size + cols] - mean[..., 0]

    flat = x.flatten(1, 2)
    window = torch.stack(
        [flat[:, (rows + dy) * size + cols + dx] for dy, dx in offsets], dim=2
    )
    window = window - window.mean(2, keepdim=True)
    return torch.cat([window[..., 0], window[..., 2]], dim=2), window[:, :, centre, 1]


@torch.no_grad()
def fit_tiny_networks(images, kind="grey"):
    """Fit one D -> 12 -> 1 tanh network per image with Adam.

    Returns (B, n_features): the log error before training and at each
    checkpoint, followed by the final weights.
    """
    x, t = pixel_task(images, kind)
    scale = x.std(dim=(1, 2), correction=0) + 1e-3
    x, t = x / scale[:, None, None], (t / scale[:, None])[..., None]
    x_eval, t_eval = x[:, -EVALUATION:], t[:, -EVALUATION:]
    n, inputs = len(images), x.shape[2]

    w0 = torch.from_numpy(_W0[:inputs]).to(DEVICE)
    v0 = torch.from_numpy(_V0).to(DEVICE)
    parameters = [
        w0.expand(n, -1, -1).clone(),
        torch.zeros(n, 1, HIDDEN, device=DEVICE),
        v0.view(1, HIDDEN, 1).expand(n, -1, -1).clone(),
        torch.zeros(n, 1, 1, device=DEVICE),
    ]
    first = [torch.zeros_like(p) for p in parameters]
    second = [torch.zeros_like(p) for p in parameters]

    def error():
        w, b, v, c = parameters
        prediction = torch.baddbmm(c, torch.tanh(torch.baddbmm(b, x_eval, w)), v)
        return ((prediction - t_eval) ** 2).mean((1, 2)).add(1e-6).log()

    curve = [error()]
    for step in range(1, STEPS + 1):
        w, b, v, c = parameters
        part = slice((step - 1) * BATCH, step * BATCH)
        inputs_step = x[:, part]
        hidden = torch.tanh(torch.baddbmm(b, inputs_step, w))
        residual = (torch.baddbmm(c, hidden, v) - t[:, part]) * (2 / BATCH)
        delta = residual * v.transpose(1, 2) * (1 - hidden**2)
        gradients = (
            torch.bmm(inputs_step.transpose(1, 2), delta),
            delta.sum(1, keepdim=True),
            torch.bmm(hidden.transpose(1, 2), residual),
            residual.sum(1, keepdim=True),
        )
        for p, g, m, s in zip(parameters, gradients, first, second):
            m.mul_(0.9).add_(g, alpha=0.1)
            s.mul_(0.99).addcmul_(g, g, value=0.01)
            update = m / (1 - 0.9**step)
            p.sub_(LEARNING_RATE * update / ((s / (1 - 0.99**step)).sqrt() + 1e-6))
        if step in CHECKPOINTS:
            curve.append(error())

    weights = [p.flatten(1) for p in parameters]
    return torch.cat([torch.stack(curve, 1), *weights], dim=1).cpu().numpy()
