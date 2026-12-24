"""Model definition for the baseline CNN detector."""

import torch
import torch.nn as nn
from torch.utils.data import Dataset


class Images(Dataset):
    def __init__(self, x, y, train=False):
        self.x, self.y, self.train = x, y, train

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        image = torch.from_numpy(self.x[index]).permute(2, 0, 1)
        if self.train and torch.rand(()) < 0.5:
            image = torch.flip(image, dims=[2])
        return image.float() / 255, float(self.y[index])


def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1),
        nn.BatchNorm2d(cout),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class Detector(nn.Module):
    """Small real-vs-fake CNN classifier."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            block(3, 32), block(32, 64), block(64, 128), block(128, 128)
        )
        self.head = nn.Linear(128, 1)

    def forward(self, x):
        return self.head(self.features(x).mean((2, 3))).squeeze(1)
