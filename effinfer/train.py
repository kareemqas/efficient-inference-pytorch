"""Train a model and save a checkpoint.

    python -m effinfer.train --model small_cnn --epochs 5
    python -m effinfer.train --model depthwise_cnn --epochs 5 --bf16
"""

from __future__ import annotations

import argparse
import contextlib
import time
from pathlib import Path

import torch
from torch import nn

from .data import fashion_mnist, synthetic
from .models import build, count_parameters


@torch.no_grad()
def accuracy(model: nn.Module, loader) -> float:
    model.eval()
    correct = total = 0
    for x, y in loader:
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.numel()
    return correct / total


def train(model: nn.Module, train_loader, test_loader, epochs: int = 5, lr: float = 3e-3, bf16: bool = False, log=print) -> dict:
    """AdamW with a one-cycle learning-rate schedule and label smoothing.

    With --bf16 the forward pass runs under CPU autocast in bfloat16, which halves the
    memory traffic of activations on CPUs that support it.
    """
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(train_loader))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        start, running = time.perf_counter(), 0.0
        for x, y in train_loader:
            ctx = torch.autocast("cpu", dtype=torch.bfloat16) if bf16 else contextlib.nullcontext()
            with ctx:
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            running += loss.item()
        acc = accuracy(model, test_loader)
        history.append({"epoch": epoch, "loss": running / len(train_loader), "test_accuracy": acc, "seconds": time.perf_counter() - start})
        log(f"epoch {epoch}: loss {history[-1]['loss']:.4f}  test accuracy {acc:.4f}  ({history[-1]['seconds']:.1f}s)")
    return {"history": history, "test_accuracy": history[-1]["test_accuracy"]}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Train a small CNN on Fashion-MNIST.")
    p.add_argument("--model", default="small_cnn", choices=["small_cnn", "depthwise_cnn"])
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--bf16", action="store_true", help="Train under bfloat16 autocast")
    p.add_argument("--data", default="fashion_mnist", choices=["fashion_mnist", "synthetic"])
    p.add_argument("--out", default="artifacts")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    train_loader, test_loader = fashion_mnist() if args.data == "fashion_mnist" else synthetic()
    model = build(args.model)
    print(f"{args.model}: {count_parameters(model):,} parameters")
    result = train(model, train_loader, test_loader, args.epochs, args.lr, args.bf16)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{args.model}.pt"
    torch.save({"model": args.model, "state_dict": model.state_dict(), "result": result, "data": args.data}, path)
    print(f"Saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
