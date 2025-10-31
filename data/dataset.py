import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
import random
import torch.nn.functional as F
from functools import partial


class RandAugmentNoShearTranslate(transforms.RandAugment):
    def _augmentation_space(self, num_bins, image_size):
        space = super()._augmentation_space(num_bins, image_size)
        remove_ops = ["ShearX", "ShearY", "TranslateX", "TranslateY"]
        for op in remove_ops:
            if op in space:
                del space[op]
        return space


class ENTImageDataset(Dataset):
    def __init__(self, csv_file: str, img_dir: str, transform=None):
        self.data = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform
        self.data['Path'] = self.data['Path'].apply(
            lambda x: x.strip().replace('image', 'Image'))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        filename = row['Path']
        img_path = os.path.join(self.img_dir, filename)
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Ảnh không tồn tại: {img_path}")
        image = Image.open(img_path).convert("RGB")
        label = int(row['Label'])
        if self.transform:
            image = self.transform(image)
        return image, label


def mixup_collate_fn(batch, ratio=1.0):
    images, labels = zip(*batch)
    images = torch.stack(images)
    labels = torch.tensor(labels)
    labels_mix = labels.clone()
    final_y = F.one_hot(labels_mix, num_classes=7).float()

    def mix_pairs(x, y, class_a, class_b, ratio):
        idx_a = (y == class_a).nonzero(as_tuple=True)[0]
        idx_b = (y == class_b).nonzero(as_tuple=True)[0]
        if len(idx_a) == 0 or len(idx_b) == 0:
            return x, y, None
        n_a, n_b = len(idx_a), len(idx_b)
        n = max(1, int(min(n_a, n_b) * ratio))
        idx_a = idx_a[:n]
        idx_b = idx_b[:n]
        if len(idx_a) == 0 or len(idx_b) == 0:
            return x, y, None
        lam = n_a / (n_a + n_b)
        mixed_x = lam * x[idx_a] + (1 - lam) * x[idx_b]
        mixed_y = lam * F.one_hot(y[idx_a], num_classes=7).float() + \
            (1 - lam) * F.one_hot(y[idx_b], num_classes=7).float()
        if n_a >= n_b:
            x[idx_a] = mixed_x
            y[idx_a] = -1
            update_idx = idx_a
        else:
            x[idx_b] = mixed_x
            y[idx_b] = -1
            update_idx = idx_b
        return x, y, (update_idx, mixed_y)
    images, labels_mix, result_01 = mix_pairs(images, labels_mix, 0, 1, ratio)
    if result_01 is not None:
        idx, mixed_y = result_01
        final_y[idx] = mixed_y
    images, labels_mix, result_23 = mix_pairs(images, labels_mix, 2, 3, ratio)
    if result_23 is not None:
        idx, mixed_y = result_23
        final_y[idx] = mixed_y
    images, labels_mix, result_45 = mix_pairs(images, labels_mix, 4, 5, ratio)
    if result_45 is not None:
        idx, mixed_y = result_45
        final_y[idx] = mixed_y
    return images, final_y


def load_ent_dataset(csv_file: str,
                     img_dir: str,
                     batch_size: int = 64,
                     img_size: tuple = (224, 224),
                     shuffle: bool = True,
                     num_workers: int = 4,
                     seed: int = 42,
                     mix_ratio: float = 1.0,
                     use_mixup: bool = True,
                     dropout: bool = False,
                     augment: bool = False):
    from utils.seed import set_seed
    set_seed(seed)
    transform_list = []
    if augment:
        transform_list.append(
            RandAugmentNoShearTranslate(num_ops=2, magnitude=9))
    transform_list.extend([
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    if dropout:
        transform_list.append(
            transforms.RandomErasing(p=0.2, scale=(
                0.02, 0.2), ratio=(0.3, 3.3), value=0)
        )
    transform = transforms.Compose(transform_list)
    dataset = ENTImageDataset(
        csv_file=csv_file, img_dir=img_dir, transform=transform)
    collate = partial(mixup_collate_fn, ratio=mix_ratio) if use_mixup else None
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True,
        collate_fn=collate
    )
    return dataloader
