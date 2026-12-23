from __future__ import annotations

import glob
from pathlib import Path
from typing import Sequence

import albumentations as A
import cv2
import numpy as np
import torch
from PIL import Image
from skimage.draw import disk
from skimage.filters import gaussian
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

IMAGE_SIZE = 224


class AddLightSpots(A.ImageOnlyTransform):
    """Exact light-spot transform used by the historical A9 dataloader."""

    def __init__(self, radius_range=(5, 40), intensity=0.85, num_spots=1, p=0.8, always_apply=False):
        super().__init__(p=p, always_apply=always_apply)
        self.radius_range = radius_range
        self.intensity = intensity
        self.num_spots = num_spots

    def apply(self, image, **params):
        height, width, channels = image.shape
        light = np.zeros((height, width), dtype=np.float32)
        for _ in range(self.num_spots):
            center_x = np.random.randint(0, width)
            center_y = np.random.randint(0, height)
            radius = np.random.randint(*self.radius_range)
            rows, cols = disk((center_y, center_x), radius, shape=(height, width))
            light[rows, cols] += self.intensity
        light = np.clip(gaussian(light, sigma=np.mean(self.radius_range) / 2), 0, 1)
        result = image.astype(np.float32) / 255.0 if image.dtype == np.uint8 else image.astype(np.float32)
        for channel in range(channels):
            result[:, :, channel] = np.clip(result[:, :, channel] + light, 0, 1)
        return (result * 255).astype(np.uint8)


def build_transforms(training: bool):
    geometric = A.Compose(
        [
            A.Resize(IMAGE_SIZE, IMAGE_SIZE, p=1.0),
            A.Rotate(limit=15),
            A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=0.1, p=0.5),
            A.HorizontalFlip(p=0.3),
            A.VerticalFlip(p=0.3),
            A.Affine(scale=(0.9, 1.1), p=1.0),
        ]
        if training
        else [A.Resize(IMAGE_SIZE, IMAGE_SIZE, p=1.0)],
        p=1.0,
    )
    blur = A.Compose(
        [
            A.RandomBrightnessContrast(brightness_limit=(-0.1, 0.2), contrast_limit=(-0.2, 0.2), p=1.0),
            A.GaussianBlur(blur_limit=(3, 7), p=0.2),
            A.MotionBlur(blur_limit=(3, 29), p=1.0),
            A.ImageCompression(quality_lower=30, quality_upper=70, p=0.5),
            A.RandomFog(fog_coef_lower=0.5, fog_coef_upper=0.8, p=0.3),
            A.OpticalDistortion(distort_limit=0.05, shift_limit=0.05, p=0.3),
            AddLightSpots(radius_range=(5, 40), intensity=0.85, num_spots=1, p=0.8),
        ],
        p=1.0,
    )
    return geometric, blur


class KvasirDataset(Dataset):
    """Exact `(blur_image, clean_image, mask)` contract of `KvasirDataset_v2`."""

    def __init__(self, pairs: Sequence[tuple[str, str]], training: bool):
        self.pairs = list(pairs)
        self.geometric, self.blur = build_transforms(training)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        image_path, mask_path = self.pairs[index]
        image = np.array(Image.open(image_path).convert("RGB"))
        mask = np.array(Image.open(mask_path).convert("L"))
        augmented = self.geometric(image=image, mask=mask)
        clean_image, mask = augmented["image"], augmented["mask"]
        blur_image = self.blur(image=clean_image)["image"]
        return blur_image, clean_image, torch.from_numpy(mask).unsqueeze(-1).float()


def load_kvasir_pairs(data_root: str | Path, seed: int = 42):
    root = Path(data_root)
    images = sorted(glob.glob(str(root / "images" / "*")))
    masks = sorted(glob.glob(str(root / "masks" / "*")))
    if not images or len(images) != len(masks):
        raise RuntimeError(f"Invalid Kvasir dataset at {root}: {len(images)} images, {len(masks)} masks")
    pairs = list(zip(images, masks))
    train_pairs, val_pairs = train_test_split(pairs, test_size=0.2, random_state=seed)
    return train_pairs, val_pairs


class EvalDataset(Dataset):
    """Deterministic image/mask evaluator for external datasets."""

    def __init__(self, data_root: str | Path):
        root = Path(data_root)
        images = sorted(glob.glob(str(root / "images" / "*")))
        masks = sorted(glob.glob(str(root / "masks" / "*")))
        if not images or len(images) != len(masks):
            raise RuntimeError(f"Invalid evaluation dataset at {root}: {len(images)} images, {len(masks)} masks")
        self.pairs = list(zip(images, masks))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        image_path, mask_path = self.pairs[index]
        image = cv2.resize(np.array(Image.open(image_path).convert("RGB")), (IMAGE_SIZE, IMAGE_SIZE))
        mask = cv2.resize(
            np.array(Image.open(mask_path).convert("L")),
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_NEAREST,
        )
        return (
            torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255.0,
            torch.from_numpy((mask > 127).astype(np.float32)).unsqueeze(0),
            Path(image_path).name,
        )
