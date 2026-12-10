import warnings

import pytest
import torch

from effinfer.benchmark import evaluate, latency_ms, profile_top_ops, size_mb, to_markdown
from effinfer.data import synthetic
from effinfer.models import DepthwiseCNN, SmallCNN, build, count_parameters
from effinfer.optimize import dynamic_int8, fuse_conv_bn, prune_global, sparsity
from effinfer.train import accuracy, train

warnings.filterwarnings("ignore", category=UserWarning)


@pytest.fixture(scope="module")
def trained():
    torch.manual_seed(0)
    train_loader, test_loader = synthetic(n=1_500, seed=1)
    model = SmallCNN()
    result = train(model, train_loader, test_loader, epochs=2, lr=3e-3, log=lambda *_: None)
    return model, test_loader, result


@pytest.mark.parametrize("name", ["small_cnn", "depthwise_cnn"])
def test_models_output_ten_logits(name):
    assert build(name)(torch.randn(4, 1, 28, 28)).shape == (4, 10)


def test_depthwise_model_is_much_smaller():
    assert count_parameters(DepthwiseCNN()) * 10 < count_parameters(SmallCNN())


def test_training_learns_well_above_chance(trained):
    _, _, result = trained
    assert result["test_accuracy"] > 0.8  # chance is 0.1


def test_fusion_is_exact_at_inference(trained):
    model, _, _ = trained
    x = torch.randn(8, 1, 28, 28)
    with torch.no_grad():
        assert torch.allclose(model.eval()(x), fuse_conv_bn(model)(x), atol=1e-4)


def test_int8_keeps_predictions_and_shrinks_the_model(trained):
    model, test_loader, _ = trained
    q = dynamic_int8(fuse_conv_bn(model))
    assert accuracy(q, test_loader) >= accuracy(model, test_loader) - 0.02
    assert size_mb(q) < 0.5 * size_mb(model)


def test_pruning_hits_target_sparsity(trained):
    model, _, _ = trained
    assert sparsity(prune_global(model, 0.5)) == pytest.approx(0.5, abs=0.01)
    assert sparsity(model) < 0.01  # original untouched


def test_benchmark_reports_every_variant(trained):
    model, test_loader, _ = trained
    rows = evaluate(model, test_loader, runs=5)
    assert [r["variant"] for r in rows] == ["fp32 baseline", "conv+BN fused", "fused + int8 linear", "50% pruned"]
    assert all(r["latency_bs1_p50_ms"] > 0 and r["throughput_bs64_img_s"] > 0 for r in rows)
    md = to_markdown(rows, {"model": "small_cnn", "parameters": count_parameters(model), "threads": 1, "torch": torch.__version__})
    assert "| fused + int8 linear |" in md


def test_latency_percentiles_are_ordered():
    lat = latency_ms(DepthwiseCNN(), batch_size=1, runs=20, warmup=2)
    assert 0 < lat["p50"] <= lat["p95"]


def test_profiler_table_mentions_convolution():
    assert "conv" in profile_top_ops(SmallCNN(), batch_size=4).lower()
