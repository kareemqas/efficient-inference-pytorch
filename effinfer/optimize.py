"""Ways to make a trained model cheaper to run on a CPU.

Each function returns a new model and leaves the original untouched.

* fuse_conv_bn: fold each BatchNorm into the convolution before it (exact at
  inference time, one fewer op per block).
* dynamic_int8: store Linear weights as 8-bit integers and quantise activations on
  the fly. Cuts the size of the fully connected layers by about 4x. Convolutions stay
  in float32. (PyTorch is moving this API to the torchao library; the idea is the same.)
* prune_global: zero the smallest-magnitude weights across all layers. Unstructured
  sparsity shrinks the compressed file but does not speed up dense CPU kernels; that
  needs structured pruning (whole channels) or sparse kernels.
"""

from __future__ import annotations

import copy

import torch
from torch import nn
from torch.nn.utils import prune


def fuse_conv_bn(model: nn.Module) -> nn.Module:
    """Fuse every Conv2d -> BatchNorm2d -> ReLU block found inside an nn.Sequential."""
    model = copy.deepcopy(model).eval()
    groups = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Sequential) and len(module) == 3:
            a, b, c = module
            if isinstance(a, nn.Conv2d) and isinstance(b, nn.BatchNorm2d) and isinstance(c, nn.ReLU):
                groups.append([f"{name}.0", f"{name}.1", f"{name}.2"])
    return torch.ao.quantization.fuse_modules(model, groups, inplace=False) if groups else model


def dynamic_int8(model: nn.Module) -> nn.Module:
    model = copy.deepcopy(model).eval()
    return torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)


def prune_global(model: nn.Module, amount: float = 0.5) -> nn.Module:
    model = copy.deepcopy(model).eval()
    params = [(m, "weight") for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    prune.global_unstructured(params, pruning_method=prune.L1Unstructured, amount=amount)
    for module, name in params:
        prune.remove(module, name)  # make the zeros permanent
    return model


def sparsity(model: nn.Module) -> float:
    weights = [m.weight for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    total = sum(w.numel() for w in weights)
    zeros = sum((w == 0).sum().item() for w in weights)
    return zeros / total
