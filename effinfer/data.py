"""Data loaders: Fashion-MNIST for real runs, a synthetic set for tests."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader, TensorDataset

MEAN, STD = 0.2860, 0.3530  # Fashion-MNIST training-set statistics
CLASSES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def fashion_mnist(root: str = "data", batch_size: int = 128, num_workers: int = 2) -> tuple[DataLoader, DataLoader]:
    """60,000 training and 10,000 test images of clothing, 28x28 greyscale, 10 classes (downloads ~30 MB once)."""
    from torchvision import datasets, transforms

    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((MEAN,), (STD,))])
    train = datasets.FashionMNIST(root, train=True, download=True, transform=tf)
    test = datasets.FashionMNIST(root, train=False, download=True, transform=tf)
    return (
        DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=num_workers),
        DataLoader(test, batch_size=512, shuffle=False, num_workers=num_workers),
    )


def synthetic(n: int = 2_000, seed: int = 0, batch_size: int = 64) -> tuple[DataLoader, DataLoader]:
    """Images where each class lights up its own horizontal band, plus noise. Learnable in a few epochs."""
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, 10, (n,), generator=g)
    x = torch.randn(n, 1, 28, 28, generator=g) * 0.5
    for c in range(10):
        rows = slice(2 + 2 * c, 4 + 2 * c)
        x[y == c, :, rows, :] += 2.0
    split = int(n * 0.8)
    train = TensorDataset(x[:split], y[:split])
    test = TensorDataset(x[split:], y[split:])
    return DataLoader(train, batch_size=batch_size, shuffle=True, generator=g), DataLoader(test, batch_size=256)
