"""Model definitions for the frozen CLIP, DINOv2 and pixel-learning detectors."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
CLIP_SIZE = 224
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

DINO_MODEL_NAME = "facebook/dinov2-small"
DINO_SIZE = 224
DINO_MEAN = (0.485, 0.456, 0.406)
DINO_STD = (0.229, 0.224, 0.225)

PATCH_RADIUS, HIDDEN, PIXEL_EPOCHS = 2, 12, 7
TRAIN_PATCHES, ERROR_PATCHES = 1024, 512
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class FrozenCLIP:
    """Frozen CLIP ViT-B/32 image encoder with CLIP preprocessing."""

    def __init__(self):
        from transformers import CLIPVisionModelWithProjection

        self.model = CLIPVisionModelWithProjection.from_pretrained(CLIP_MODEL_NAME)
        self.model.eval().requires_grad_(False).to(DEVICE)
        self.mean = torch.tensor(CLIP_MEAN, device=DEVICE).view(1, 3, 1, 1)
        self.std = torch.tensor(CLIP_STD, device=DEVICE).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, images: np.ndarray) -> np.ndarray:
        output = []
        for start in range(0, len(images), 64):
            batch = torch.from_numpy(images[start : start + 64]).to(DEVICE)
            batch = batch.permute(0, 3, 1, 2).float().div_(255)
            batch = F.interpolate(
                batch,
                size=(CLIP_SIZE, CLIP_SIZE),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            ).clamp_(0, 1)
            batch = (batch - self.mean) / self.std
            output.append(
                self.model(pixel_values=batch).image_embeds.float().cpu().numpy()
            )
        return np.concatenate(output)


class FrozenDINOv2:
    """Frozen DINOv2 ViT-S/14 image encoder with ImageNet preprocessing."""

    def __init__(self):
        from transformers import Dinov2Model

        self.model = Dinov2Model.from_pretrained(DINO_MODEL_NAME)
        self.model.eval().requires_grad_(False).to(DEVICE)
        self.mean = torch.tensor(DINO_MEAN, device=DEVICE).view(1, 3, 1, 1)
        self.std = torch.tensor(DINO_STD, device=DEVICE).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, images: np.ndarray) -> np.ndarray:
        output = []
        for start in range(0, len(images), 64):
            batch = torch.from_numpy(images[start : start + 64]).to(DEVICE)
            batch = batch.permute(0, 3, 1, 2).float().div_(255)
            batch = F.interpolate(
                batch,
                size=(DINO_SIZE, DINO_SIZE),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            ).clamp_(0, 1)
            batch = (batch - self.mean) / self.std
            output.append(
                self.model(pixel_values=batch).pooler_output.float().cpu().numpy()
            )
        return np.concatenate(output)


def pixel_learning_features(images: np.ndarray, seed: int) -> np.ndarray:
    """Fit a 24-12-1 MLP per image and return 7 errors + 313 weights."""
    torch.manual_seed(seed)
    if DEVICE.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    sample_generator = torch.Generator(device="cpu").manual_seed(seed)
    init_generator = torch.Generator(device="cpu").manual_seed(314159)
    initial_w1 = (
        torch.empty(1, 24, HIDDEN)
        .uniform_(-1 / np.sqrt(24), 1 / np.sqrt(24), generator=init_generator)
        .to(DEVICE)
    )
    initial_b1 = (
        torch.empty(1, HIDDEN)
        .uniform_(-1 / np.sqrt(24), 1 / np.sqrt(24), generator=init_generator)
        .to(DEVICE)
    )
    initial_w2 = (
        torch.empty(1, HIDDEN)
        .uniform_(-1 / np.sqrt(HIDDEN), 1 / np.sqrt(HIDDEN), generator=init_generator)
        .to(DEVICE)
    )
    initial_b2 = (
        torch.empty(1, 1)
        .uniform_(-1 / np.sqrt(HIDDEN), 1 / np.sqrt(HIDDEN), generator=init_generator)
        .to(DEVICE)
    )

    feature_rows = []
    for start in range(0, len(images), 128):
        batch = torch.from_numpy(images[start : start + 128]).to(DEVICE)
        rgb = batch.permute(0, 3, 1, 2).float().div_(255)
        gray = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]
        n_images, _, height, width = gray.shape
        radius = PATCH_RADIUS
        valid_h, valid_w = height - 2 * radius, width - 2 * radius
        n_centers = valid_h * valid_w

        # Disjoint training and error-measurement patch locations.
        center_ids = (
            torch.rand(n_images, n_centers, generator=sample_generator)
            .topk(TRAIN_PATCHES + ERROR_PATCHES, dim=1, largest=False)
            .indices.to(DEVICE)
        )
        rows = center_ids // valid_w + radius
        cols = center_ids % valid_w + radius
        flat_gray = gray.flatten(2).squeeze(1)
        center_pixels = flat_gray.gather(1, rows * width + cols)
        neighbors = []
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if dy == 0 and dx == 0:
                    continue
                neighbors.append(flat_gray.gather(1, (rows + dy) * width + cols + dx))
        contexts = torch.stack(neighbors, dim=-1)
        train_x, train_y = contexts[:, :TRAIN_PATCHES], center_pixels[:, :TRAIN_PATCHES]
        error_x, error_y = contexts[:, TRAIN_PATCHES:], center_pixels[:, TRAIN_PATCHES:]

        # Same initial MLP for every image, so learned weights describe the image.
        w1 = initial_w1.expand(n_images, -1, -1).clone().requires_grad_()
        b1 = initial_b1.expand(n_images, -1).clone().requires_grad_()
        w2 = initial_w2.expand(n_images, -1).clone().requires_grad_()
        b2 = initial_b2.expand(n_images, -1).clone().requires_grad_()
        optimizer = torch.optim.Adam((w1, b1, w2, b2), lr=0.01)
        errors = []

        for _ in range(PIXEL_EPOCHS):
            hidden = torch.relu(torch.bmm(train_x, w1) + b1[:, None, :])
            predictions = (hidden * w2[:, None, :]).sum(dim=2) + b2
            loss = F.mse_loss(predictions, train_y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                error_hidden = torch.relu(torch.bmm(error_x, w1) + b1[:, None, :])
                error_predictions = (error_hidden * w2[:, None, :]).sum(dim=2) + b2
                errors.append((error_predictions - error_y).square().mean(dim=1))

        parameters = torch.cat((w1.flatten(1), b1, w2, b2), dim=1)
        if parameters.shape[1] != 313:
            raise RuntimeError(
                f"Expected 313 learned weights, got {parameters.shape[1]}"
            )
        features = torch.cat((torch.stack(errors, dim=1), parameters), dim=1)
        feature_rows.append(features.detach().cpu().numpy().astype(np.float32))

    return np.concatenate(feature_rows)
