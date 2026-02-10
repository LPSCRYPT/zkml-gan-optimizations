"""
Benchmark stock vs ZK-optimized models: parameter counts, MACs, nonlinear
activations, normalization layer census, and ONNX export size.

Usage:
    python benchmark_models.py
"""
import json
import os
import sys

import torch
import torch.nn as nn

from models.stock import StockClassifier, StockGenerator, StockDiscriminator
from models.zk_optimized import (
    ZKClassifier, ZKGenerator, ZKDiscriminator, strip_spectral_norm
)
from models.common import (
    count_parameters, model_summary, estimate_mac_count,
    count_nonlinear_activations, count_normalization_ops
)


def benchmark_model(model, name, input_shape):
    """Collect all ZK-relevant metrics for a model."""
    params = count_parameters(model)
    macs = estimate_mac_count(model, input_shape)
    nl_acts = count_nonlinear_activations(model, input_shape)
    norms = count_normalization_ops(model)

    # ONNX export size (in-memory)
    onnx_size = None
    try:
        import onnx
        import io
        dummy = torch.randn(1, *input_shape)
        buf = io.BytesIO()
        # Handle models that need extra args (GAN G/D need labels)
        torch.onnx.export(model, dummy, buf, opset_version=13,
                          do_constant_folding=True)
        onnx_size = buf.tell()
    except Exception:
        pass

    return {
        "name": name,
        "parameters": params,
        "macs": macs,
        "nonlinear_activations": nl_acts,
        "normalization_layers": norms,
        "onnx_bytes": onnx_size,
    }


def main():
    results = {}

    # ── Classifiers ──────────────────────────────────────────────────────
    input_shape = (3, 32, 32)

    stock_cls = StockClassifier()
    zk_cls = ZKClassifier()

    results["stock_classifier"] = benchmark_model(stock_cls, "stock_classifier", input_shape)
    results["zk_classifier"] = benchmark_model(zk_cls, "zk_classifier", input_shape)

    # ── Generators (need wrapper for single-tensor input) ────────────────
    class GenWrapper(nn.Module):
        """Wrap conditional generator to take a single concatenated input for benchmarking."""
        def __init__(self, gen, latent_dim):
            super().__init__()
            self.gen = gen
            self.latent_dim = latent_dim
        def forward(self, x):
            z = x[:, :self.latent_dim]
            # Use fixed label for shape analysis
            labels = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
            return self.gen(z, labels)

    latent_dim = 128

    stock_gen = StockGenerator(latent_dim=latent_dim)
    zk_gen = ZKGenerator(latent_dim=latent_dim)

    # For generator, measure params directly (wrapper doesn't add params)
    gen_input_shape = (latent_dim + 10,)  # z + one_hot placeholder

    results["stock_generator"] = {
        "name": "stock_generator",
        "parameters": count_parameters(stock_gen),
        "macs": "N/A (conditional input)",
        "nonlinear_activations": "N/A",
        "normalization_layers": count_normalization_ops(stock_gen),
        "onnx_bytes": None,
    }
    results["zk_generator"] = {
        "name": "zk_generator",
        "parameters": count_parameters(zk_gen),
        "macs": "N/A (conditional input)",
        "nonlinear_activations": "N/A",
        "normalization_layers": count_normalization_ops(zk_gen),
        "onnx_bytes": None,
    }

    # ── Discriminators ───────────────────────────────────────────────────
    stock_disc = StockDiscriminator()
    zk_disc = ZKDiscriminator()

    results["stock_discriminator"] = {
        "name": "stock_discriminator",
        "parameters": count_parameters(stock_disc),
        "macs": "N/A (conditional input)",
        "nonlinear_activations": "N/A",
        "normalization_layers": count_normalization_ops(stock_disc),
        "onnx_bytes": None,
    }
    results["zk_discriminator"] = {
        "name": "zk_discriminator",
        "parameters": count_parameters(zk_disc),
        "macs": "N/A (conditional input)",
        "nonlinear_activations": "N/A",
        "normalization_layers": count_normalization_ops(zk_disc),
        "onnx_bytes": None,
    }

    # ── Print Report ─────────────────────────────────────────────────────
    print(f"\n{'='*72}")
    print("ZK-ML ARCHITECTURE BENCHMARK — CIFAR-10 (32×32)")
    print(f"{'='*72}")

    comparisons = [
        ("CLASSIFIER", "stock_classifier", "zk_classifier"),
        ("GENERATOR", "stock_generator", "zk_generator"),
        ("DISCRIMINATOR", "stock_discriminator", "zk_discriminator"),
    ]

    for label, stock_key, zk_key in comparisons:
        s = results[stock_key]
        z = results[zk_key]
        ratio = s["parameters"] / z["parameters"]

        print(f"\n── {label} {'─'*(56-len(label))}")
        print(f"  {'Metric':<28} {'Stock':>14} {'ZK-Opt':>14} {'Ratio':>8}")
        print(f"  {'-'*64}")
        print(f"  {'Parameters':<28} {s['parameters']:>14,} {z['parameters']:>14,} "
              f"{ratio:>7.1f}×")

        if isinstance(s["macs"], int):
            mac_ratio = s["macs"] / z["macs"]
            print(f"  {'MACs':<28} {s['macs']:>14,} {z['macs']:>14,} "
                  f"{mac_ratio:>7.1f}×")

        if isinstance(s["nonlinear_activations"], int):
            nl_ratio = s["nonlinear_activations"] / max(z["nonlinear_activations"], 1)
            print(f"  {'Nonlinear activations':<28} "
                  f"{s['nonlinear_activations']:>14,} "
                  f"{z['nonlinear_activations']:>14,} "
                  f"{nl_ratio:>7.1f}×")

        # Normalization details
        for norm_type in ["BatchNorm", "SpectralNorm"]:
            sv = s["normalization_layers"].get(norm_type, 0)
            zv = z["normalization_layers"].get(norm_type, 0)
            if sv > 0 or zv > 0:
                print(f"  {norm_type + ' layers':<28} {sv:>14} {zv:>14}")

    # ── Combined GAN totals ──────────────────────────────────────────────
    print(f"\n── COMBINED GAN (G + D) {'─'*38}")
    sg = results["stock_generator"]["parameters"]
    sd = results["stock_discriminator"]["parameters"]
    zg = results["zk_generator"]["parameters"]
    zd = results["zk_discriminator"]["parameters"]
    print(f"  {'Total params':<28} {sg+sd:>14,} {zg+zd:>14,} "
          f"{(sg+sd)/(zg+zd):>7.1f}×")

    # ── Save ─────────────────────────────────────────────────────────────
    os.makedirs("benchmarks", exist_ok=True)
    with open("benchmarks/architecture_benchmark.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to benchmarks/architecture_benchmark.json")


if __name__ == "__main__":
    main()
