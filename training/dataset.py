
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from training.config import RANDOM_SEED

IMAGE_SIZE = 224
BATCH_SIZE = 32
NUM_CLASSES = 37

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def set_seed(seed=RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_class_names(root="data"):
    """Read class names in the numeric label order used by Oxford-IIIT Pet."""
    annotation_file = (
        Path(root) / "oxford-iiit-pet" / "annotations" / "list.txt"
    )

    if not annotation_file.exists():
        raise FileNotFoundError(
            f"Dataset annotations not found: {annotation_file}. "
            "Download the Oxford-IIIT Pet dataset first."
        )

    class_mapping = {}

    with annotation_file.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()

            if not line or line.startswith("#"):
                continue

            fields = line.split()

            if len(fields) < 2:
                continue

            image_name = fields[0]
            class_id = int(fields[1])
            class_name = image_name.rsplit("_", 1)[0]

            existing_name = class_mapping.get(class_id)

            if existing_name is not None and existing_name != class_name:
                raise ValueError(
                    f"Inconsistent class name for label {class_id}."
                )

            class_mapping[class_id] = class_name

    if len(class_mapping) != NUM_CLASSES:
        raise ValueError(
            f"Expected {NUM_CLASSES} classes, found {len(class_mapping)}."
        )

    if sorted(class_mapping) != list(range(1, NUM_CLASSES + 1)):
        raise ValueError("Dataset class IDs are not consecutive from 1 to 37.")

    return [class_mapping[index] for index in range(1, NUM_CLASSES + 1)]


def get_transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ])


def get_dataloaders(batch_size=BATCH_SIZE, seed=RANDOM_SEED):
    dataset = datasets.OxfordIIITPet(
        root="data",
        split="trainval",
        target_types="category",
        download=True,
        transform=get_transform(),
    )

    train_size = int(0.8 * len(dataset))
    validation_size = len(dataset) - train_size

    split_generator = torch.Generator().manual_seed(seed)

    train_subset, validation_subset = random_split(
        dataset,
        [train_size, validation_size],
        generator=split_generator,
    )

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        generator=torch.Generator().manual_seed(seed),
    )

    validation_loader = DataLoader(
        validation_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
    )

    return train_loader, validation_loader


def get_test_loader(batch_size=BATCH_SIZE):
    dataset = datasets.OxfordIIITPet(
        root="data",
        split="test",
        target_types="category",
        download=True,
        transform=get_transform(),
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
    )
