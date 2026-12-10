# Efficient inference in PyTorch

Training a model is half the job. The other half is running it fast and small enough for where it will live: a trading system with a latency budget, or a phone with a few megabytes to spare. This project trains two small CNNs on Fashion-MNIST in PyTorch, applies three standard inference optimisations, and measures what each one costs in accuracy and gains in size, latency and throughput.

## What it compares

| Variant | What changes | What it should buy |
| --- | --- | --- |
| fp32 baseline | Nothing | Reference point |
| conv+BN fused | Each BatchNorm is folded into the convolution before it | Same outputs, one fewer op per block |
| fused + int8 linear | Fully connected weights stored as 8-bit integers (dynamic quantisation) | About 4x smaller linear layers |
| 50% pruned | The smallest half of all weights set to zero (global, unstructured) | Smaller compressed file; little speed-up on dense CPU kernels |

Two architectures make a second comparison: `small_cnn` uses standard 3x3 convolutions (870k parameters), and `depthwise_cnn` uses MobileNet-style depthwise-separable convolutions, which need over 10x fewer parameters.

## Results

Run the commands below and paste `artifacts/benchmark_*.md` here. Note your CPU, since latency depends on it.

<!-- Fill in from your own run:
## small_cnn (870,826 parameters), 1 CPU thread, torch x.y
## depthwise_cnn (…), 1 CPU thread, torch x.y
-->

## Quick start

```bash
git clone https://github.com/kareemqas/efficient-inference-pytorch
cd efficient-inference-pytorch
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest                                 # 10 tests on synthetic data, ~10 seconds

python -m effinfer.train --model small_cnn --epochs 5        # downloads Fashion-MNIST (~30 MB) the first time
python -m effinfer.train --model depthwise_cnn --epochs 5
python -m effinfer.benchmark --checkpoint artifacts/small_cnn.pt --profile
python -m effinfer.benchmark --checkpoint artifacts/depthwise_cnn.pt
```

`--profile` prints the operators that take the most CPU time (from `torch.profiler`), which shows where an optimisation should aim. `--threads` fixes the number of CPU threads so runs are comparable (default 1). `--bf16` on training runs the forward pass under bfloat16 autocast.

## How it's measured

- **Accuracy:** on the 10,000-image Fashion-MNIST test set.
- **Size:** bytes of the saved `state_dict`, raw and gzipped. Gzip shows what sparsity saves on disk.
- **Latency:** batch of 1, after 10 warm-up runs; median (p50) and 95th percentile (p95) of 200 timed runs. Tail latency (p95) matters as much as the median in a live system.
- **Throughput:** images per second at batch size 64.

## What to look for

- Fusion should change accuracy by 0.00% (it is exact at inference) and shave a little latency.
- int8 quantisation of the linear layers should cut the file size the most for `small_cnn`, because most of its weights sit in the 3,136 x 256 fully connected layer. `depthwise_cnn` has almost no linear weights, so the same trick does far less there.
- Unstructured pruning should barely change latency: a dense matrix multiply does the same work whether a weight is zero or not. Speed-ups need structured pruning (removing whole channels) or sparse kernels.

## Project layout

```
effinfer/
├── data.py       # Fashion-MNIST loaders + a synthetic set for tests
├── models.py     # SmallCNN and DepthwiseCNN
├── train.py      # AdamW + one-cycle schedule, optional bf16 autocast
├── optimize.py   # BN fusion, dynamic int8 quantisation, global pruning
└── benchmark.py  # accuracy, size, p50/p95 latency, throughput, profiler
tests/            # pytest suite (no download needed)
```

## Notes and next steps

- PyTorch is moving eager-mode quantisation from `torch.ao.quantization` to the [torchao](https://github.com/pytorch/ao) library, so newer versions print a deprecation warning. Porting to torchao and adding static int8 quantisation of the convolutions is the next step.
- Also planned: structured channel pruning, ONNX export with ONNX Runtime, and `torch.compile`.

## License

MIT
