#!/usr/bin/env python3
"""
Quick test to verify machine config optimizations are working
Tests data loading and model compilation speedups without full training
"""

import torch
import time
from torch.utils.data import DataLoader, TensorDataset
from src.config_loader import (
    load_machine_config,
    apply_machine_config,
    get_dataloader_kwargs,
    compile_model
)


class SimpleGAN(torch.nn.Module):
    """Minimal GAN for testing"""
    def __init__(self):
        super().__init__()
        self.gen = torch.nn.Sequential(
            torch.nn.Linear(128, 256),
            torch.nn.ReLU(),
            torch.nn.Linear(256, 512),
            torch.nn.ReLU(),
            torch.nn.Linear(512, 3*32*32),
            torch.nn.Tanh()
        )
        self.disc = torch.nn.Sequential(
            torch.nn.Conv2d(3, 32, 4, 2, 1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(32, 64, 4, 2, 1),
            torch.nn.ReLU(),
            torch.nn.Flatten(),
            torch.nn.Linear(64*8*8, 1)
        )

    def forward(self, z, x):
        fake = self.gen(z).reshape(-1, 3, 32, 32)
        return self.disc(x), self.disc(fake)


def test_data_loading(batch_size=128, num_iterations=50):
    """Test data loading performance"""
    print("\n" + "="*70)
    print("TEST 1: Data Loading Performance")
    print("="*70)

    # Create dummy dataset
    data = torch.randn(10000, 3, 32, 32)
    labels = torch.randint(0, 10, (10000,))
    dataset = TensorDataset(data, labels)

    # Test 1: Baseline (num_workers=0, no pin_memory)
    print("\nBaseline (num_workers=0, pin_memory=False):")
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                       num_workers=0, pin_memory=False)

    start = time.time()
    for i, (batch, _) in enumerate(loader):
        if i >= num_iterations:
            break
        _ = batch.sum()  # Force data transfer
    baseline_time = time.time() - start
    print(f"  Time: {baseline_time:.2f}s for {num_iterations} batches")
    print(f"  Throughput: {num_iterations/baseline_time:.1f} batches/sec")

    # Test 2: Optimized (from machine config)
    print("\nOptimized (from machine config):")
    config = load_machine_config()
    loader_kwargs = get_dataloader_kwargs(config)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, **loader_kwargs)

    start = time.time()
    for i, (batch, _) in enumerate(loader):
        if i >= num_iterations:
            break
        _ = batch.sum()
    optimized_time = time.time() - start
    print(f"  Time: {optimized_time:.2f}s for {num_iterations} batches")
    print(f"  Throughput: {num_iterations/optimized_time:.1f} batches/sec")

    speedup = baseline_time / optimized_time
    print(f"\n✓ Data Loading Speedup: {speedup:.2f}×")

    return speedup


def test_model_compilation(num_iterations=20):
    """Test torch.compile speedup"""
    print("\n" + "="*70)
    print("TEST 2: Model Compilation Performance")
    print("="*70)

    config = load_machine_config()
    device = apply_machine_config(config)

    # Create model
    model = SimpleGAN().to(device)

    # Dummy data
    z = torch.randn(128, 128).to(device)
    x = torch.randn(128, 3, 32, 32).to(device)

    # Test 1: Baseline (no compilation)
    print(f"\nBaseline (no torch.compile):")
    model_baseline = SimpleGAN().to(device)

    # Warmup
    for _ in range(5):
        _ = model_baseline(z, x)

    start = time.time()
    for _ in range(num_iterations):
        _ = model_baseline(z, x)
        if device.type == 'mps':
            torch.mps.synchronize()
        elif device.type == 'cuda':
            torch.cuda.synchronize()
    baseline_time = time.time() - start
    print(f"  Time: {baseline_time:.3f}s for {num_iterations} iterations")
    print(f"  Throughput: {num_iterations/baseline_time:.1f} iter/sec")

    # Test 2: Compiled
    if not config.get('compilation', {}).get('enabled', False):
        print("\n⚠️  Compilation disabled in config, skipping...")
        return 1.0

    print(f"\nCompiled (torch.compile):")
    model_compiled = compile_model(SimpleGAN().to(device), config)

    # Warmup (compilation happens here)
    print("  Warming up (compiling)...")
    for _ in range(5):
        _ = model_compiled(z, x)

    start = time.time()
    for _ in range(num_iterations):
        _ = model_compiled(z, x)
        if device.type == 'mps':
            torch.mps.synchronize()
        elif device.type == 'cuda':
            torch.cuda.synchronize()
    compiled_time = time.time() - start
    print(f"  Time: {compiled_time:.3f}s for {num_iterations} iterations")
    print(f"  Throughput: {num_iterations/compiled_time:.1f} iter/sec")

    speedup = baseline_time / compiled_time
    print(f"\n✓ Compilation Speedup: {speedup:.2f}×")

    return speedup


def test_combined_speedup():
    """Estimate combined speedup"""
    print("\n" + "="*70)
    print("TEST 3: Combined Speedup Estimate")
    print("="*70)

    data_speedup = test_data_loading()
    compile_speedup = test_model_compilation()

    # Combined speedup (multiplicative for independent optimizations)
    combined = data_speedup * compile_speedup

    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"\nData Loading Speedup:    {data_speedup:.2f}×")
    print(f"Model Compilation Speedup: {compile_speedup:.2f}×")
    print(f"Combined Speedup (estimated): {combined:.2f}×")

    # Expected training time reduction
    baseline_hours = 14  # From measurements
    optimized_hours = baseline_hours / combined

    print(f"\nTraining Time (200 epochs):")
    print(f"  Baseline (unoptimized):  {baseline_hours:.1f} hours")
    print(f"  Optimized:               {optimized_hours:.1f} hours")
    print(f"  Time saved:              {baseline_hours - optimized_hours:.1f} hours")

    print("\n" + "="*70)
    if combined >= 2.5:
        print("✓ Optimizations are working well!")
    elif combined >= 1.5:
        print("⚠️  Some optimizations are working, but not all")
    else:
        print("❌ Optimizations may not be applied correctly")
    print("="*70)


if __name__ == '__main__':
    print("\n" + "="*70)
    print("TESTING MACHINE CONFIG OPTIMIZATIONS")
    print("="*70)
    print("\nThis will measure the actual speedup from:")
    print("  - Parallel data loading (num_workers=4, pin_memory=True)")
    print("  - Torch compilation (torch.compile with reduce-overhead)")
    print("\nRunning quick benchmarks (takes ~2-3 minutes)...")

    test_combined_speedup()
