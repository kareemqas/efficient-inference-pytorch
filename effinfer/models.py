"""Two CNNs for 28x28 greyscale images.

* SmallCNN: standard 3x3 convolutions. Accurate, but most of its compute is in the convs.
* DepthwiseCNN: depthwise-separable convolutions (the MobileNet idea). A 3x3 depthwise
  conv filters each channel on its own, then a 1x1 pointwise conv mixes channels. For
  C_in -> C_out channels that costs 9*C_in + C_in*C_out weights instead of 9*C_in*C_out.
"""

from __future__ import annotations

import torch
from torch import nn


def conv_bn(c_in: int, c_out: int, k: int = 3, groups: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, k, padding=k // 2, groups=groups, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class SmallCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            conv_bn(1, 32), conv_bn(32, 32), nn.MaxPool2d(2),   # 14x14
            conv_bn(32, 64), conv_bn(64, 64), nn.MaxPool2d(2),  # 7x7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(64 * 7 * 7, 256), nn.ReLU(inplace=True), nn.Dropout(0.3), nn.Linear(256, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def separable(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(conv_bn(c_in, c_in, 3, groups=c_in), conv_bn(c_in, c_out, 1))


class DepthwiseCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            conv_bn(1, 32), separable(32, 32), nn.MaxPool2d(2),
            separable(32, 64), separable(64, 64), nn.MaxPool2d(2),
            separable(64, 128), nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.2), nn.Linear(128, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


MODELS = {"small_cnn": SmallCNN, "depthwise_cnn": DepthwiseCNN}


def build(name: str) -> nn.Module:
    if name not in MODELS:
        raise ValueError(f"Unknown model '{name}'. Choose from {sorted(MODELS)}")
    return MODELS[name]()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
