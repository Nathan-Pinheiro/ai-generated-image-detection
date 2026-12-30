"""Model definitions for the auto-encoder + head detectors."""

import torch
import torch.nn as nn
import torchvision.transforms.v2.functional as TF
from torch.utils.data import Dataset

SIZE = 128
SMALL = 64
LATENT = 128
VIT_DIM, VIT_DEPTH, VIT_HEADS, VIT_PATCH = 96, 4, 4, 16


class Images(Dataset):
    """Images for the unsupervised global-latent auto-encoder."""

    def __init__(self, x, train=False):
        self.x, self.train = x, train

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        image = torch.from_numpy(self.x[index]).permute(2, 0, 1)
        if self.train and torch.rand(()) < 0.5:
            image = torch.flip(image, dims=[2])
        return image.float() / 255


class AugmentedImages(Dataset):
    """Paired original/resized images for joint or ViT auto-encoder training."""

    def __init__(self, xo, xr, y, train=False, mix=False, augment=False):
        self.xo, self.xr, self.y = xo, xr, y
        self.train, self.mix, self.augment = train, mix, augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        source = (
            self.xr if (self.train and self.mix and torch.rand(()) < 0.5) else self.xo
        )
        image = torch.from_numpy(source[index]).permute(2, 0, 1)
        if self.train:
            if torch.rand(()) < 0.5:
                image = TF.horizontal_flip(image)
            if self.augment:
                if torch.rand(()) < 0.5:
                    scale = float(torch.empty(()).uniform_(0.5, 1.0))
                    image = TF.resize(
                        image, [max(64, int(SIZE * scale))] * 2, antialias=True
                    )
                    image = TF.resize(image, [SIZE, SIZE], antialias=True)
                if torch.rand(()) < 0.5:
                    image = TF.jpeg(
                        image, quality=int(torch.empty(()).uniform_(30, 100))
                    )
                if torch.rand(()) < 0.3:
                    image = TF.gaussian_blur(
                        image, kernel_size=[3, 5], sigma=[0.1, 1.5]
                    )
        return image.float() / 255, float(self.y[index])


def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1),
        nn.BatchNorm2d(cout),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


def down(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride=2, padding=1),
        nn.BatchNorm2d(cout),
        nn.ReLU(),
    )


class GlobalAE(nn.Module):
    """Global-latent auto-encoder with a 128-d bottleneck."""

    def __init__(self, latent=LATENT):
        super().__init__()
        self.encoder = nn.Sequential(
            down(3, 32), down(32, 64), down(64, 128), down(128, 256)
        )
        self.to_latent = nn.Linear(256 * 8 * 8, latent)
        self.from_latent = nn.Linear(latent, 256 * 8 * 8)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, 2, 1),
            nn.Sigmoid(),
        )

    def encode(self, x):
        return self.to_latent(self.encoder(x).flatten(1))

    def forward(self, x):
        z = self.encode(x)
        h = self.from_latent(z).view(-1, 256, 8, 8)
        return self.decoder(h), z


class Adapter(nn.Module):
    """Maps resized-image latents back to original-image latents."""

    def __init__(self, latent=LATENT):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent, 256), nn.ReLU(), nn.Linear(256, latent)
        )

    def forward(self, x):
        return self.net(x)


class JointAE(nn.Module):
    """Baseline-sized convolutional encoder/decoder plus a real/fake head."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            block(3, 32), block(32, 64), block(64, 128), block(128, 128)
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 4, 2, 1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 3, 4, 2, 1),
            nn.Sigmoid(),
        )
        self.head = nn.Linear(128, 1)

    def encode(self, x):
        return self.encoder(x).mean((2, 3))

    def forward(self, x):
        feat = self.encoder(x)
        return self.decoder(feat), self.head(feat.mean((2, 3))).squeeze(1)


class HybridViTAE(nn.Module):
    """CNN trunk followed by a two-block ViT, then decoder and head."""

    def __init__(self, depth=2, heads=4):
        super().__init__()
        dim = 128
        self.encoder = nn.Sequential(
            block(3, 32), block(32, 64), block(64, 128), block(128, 128)
        )
        self.pos = nn.Parameter(torch.zeros(1, 8 * 8, dim))
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=2 * dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(
            layer, num_layers=depth, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 1)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(dim, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 4, 2, 1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 3, 4, 2, 1),
            nn.Sigmoid(),
        )
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)

    def encode(self, x):
        tokens = self.encoder(x).flatten(2).transpose(1, 2) + self.pos
        return self.norm(self.blocks(tokens)).mean(1)

    def forward(self, x):
        feat = self.encoder(x)
        batch, channels = feat.shape[0], feat.shape[1]
        tokens = feat.flatten(2).transpose(1, 2) + self.pos
        tokens = self.norm(self.blocks(tokens))
        recon = self.decoder(tokens.transpose(1, 2).reshape(batch, channels, 8, 8))
        return recon, self.head(tokens.mean(1)).squeeze(1)


def count_params(model):
    return sum(p.numel() for p in model.parameters())
