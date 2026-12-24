"""Model definition for the one-class auto-encoder detector."""

import torch
import torch.nn as nn
from torch.utils.data import Dataset

LATENT = 128


class Images(Dataset):
    def __init__(self, x, train=False):
        self.x, self.train = x, train

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        image = torch.from_numpy(self.x[index]).permute(2, 0, 1)
        if self.train and torch.rand(()) < 0.5:
            image = torch.flip(image, dims=[2])
        return image.float() / 255


def down(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride=2, padding=1),
        nn.BatchNorm2d(cout),
        nn.ReLU(),
    )


class AE(nn.Module):
    """Convolutional auto-encoder with a 128-d global latent."""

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
