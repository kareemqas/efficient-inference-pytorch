"""Measure accuracy, size, latency and throughput for each optimised variant.

    python -m effinfer.benchmark --checkpoint artifacts/small_cnn.pt
    python -m effinfer.benchmark --checkpoint artifacts/small_cnn.pt --profile

Latency is the time to classify one batch: warm-up runs first (caches, lazy init),
then the median (p50) and 95th percentile (p95) of many timed runs. Thread count is
fixed so numbers are comparable between runs.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import statistics
import time
from pathlib import Path

import torch
from torch import nn

from .data import fashion_mnist, synthetic
from .models import build, count_parameters
from .optimize import dynamic_int8, fuse_conv_bn, prune_global, sparsity
from .train import accuracy


@torch.inference_mode()
def latency_ms(model: nn.Module, batch_size: int, runs: int = 100, warmup: int = 10) -> dict:
    model.eval()
    x = torch.randn(batch_size, 1, 28, 28)
    for _ in range(warmup):
        model(x)
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        model(x)
        times.append((time.perf_counter() - start) * 1000)
    times.sort()
    return {"p50": statistics.median(times), "p95": times[int(0.95 * (len(times) - 1))]}


def size_mb(model: nn.Module, compressed: bool = False) -> float:
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    data = buffer.getvalue()
    if compressed:
        data = gzip.compress(data)
    return len(data) / 1e6


def variants(model: nn.Module) -> dict[str, nn.Module]:
    fused = fuse_conv_bn(model)
    return {
        "fp32 baseline": model.eval(),
        "conv+BN fused": fused,
        "fused + int8 linear": dynamic_int8(fused),
        "50% pruned": prune_global(model, 0.5),
    }


def evaluate(model: nn.Module, test_loader, runs: int = 100) -> list[dict]:
    rows = []
    for name, m in variants(model).items():
        bs1 = latency_ms(m, 1, runs)
        bs64 = latency_ms(m, 64, max(10, runs // 5))
        rows.append({
            "variant": name,
            "accuracy": accuracy(m, test_loader),
            "size_mb": size_mb(m),
            "size_gzip_mb": size_mb(m, compressed=True),
            "sparsity": sparsity(m) if name == "50% pruned" else None,
            "latency_bs1_p50_ms": bs1["p50"],
            "latency_bs1_p95_ms": bs1["p95"],
            "throughput_bs64_img_s": 64 / (bs64["p50"] / 1000),
        })
    return rows


def profile_top_ops(model: nn.Module, batch_size: int = 64, top: int = 10) -> str:
    """Which operators take the time? Uses torch.profiler on a few batches."""
    from torch.profiler import ProfilerActivity, profile

    x = torch.randn(batch_size, 1, 28, 28)
    model.eval()
    with torch.inference_mode():
        for _ in range(3):
            model(x)
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            for _ in range(5):
                model(x)
    return prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=top)


def to_markdown(rows: list[dict], meta: dict) -> str:
    lines = [
        f"## {meta['model']} ({meta['parameters']:,} parameters), {meta['threads']} CPU threads, torch {meta['torch']}",
        "",
        "| Variant | Accuracy | Size (MB) | Size gzipped (MB) | Latency batch 1, p50 (ms) | p95 (ms) | Throughput batch 64 (img/s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['variant']} | {r['accuracy']:.2%} | {r['size_mb']:.2f} | {r['size_gzip_mb']:.2f} | "
            f"{r['latency_bs1_p50_ms']:.3f} | {r['latency_bs1_p95_ms']:.3f} | {r['throughput_bs64_img_s']:,.0f} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Benchmark optimised variants of a trained model.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--runs", type=int, default=200)
    p.add_argument("--threads", type=int, default=1, help="CPU threads (fixed for fair comparison)")
    p.add_argument("--profile", action="store_true", help="Also print the top operators by CPU time")
    p.add_argument("--out", default="artifacts")
    args = p.parse_args(argv)

    torch.set_num_threads(args.threads)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = build(ckpt["model"])
    model.load_state_dict(ckpt["state_dict"])
    _, test_loader = fashion_mnist() if ckpt.get("data", "fashion_mnist") == "fashion_mnist" else synthetic()

    rows = evaluate(model, test_loader, args.runs)
    meta = {"model": ckpt["model"], "parameters": count_parameters(model), "threads": args.threads, "torch": torch.__version__}
    report = to_markdown(rows, meta)
    print(report)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"benchmark_{ckpt['model']}.md").write_text(report, encoding="utf-8")
    (out / f"benchmark_{ckpt['model']}.json").write_text(json.dumps({"meta": meta, "rows": rows}, indent=2), encoding="utf-8")
    if args.profile:
        print(profile_top_ops(model))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
