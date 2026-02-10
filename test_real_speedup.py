#!/usr/bin/env python3
"""
Test speedups with real CIFAR-10 data and actual training loop
This measures the actual benefit from parallel data loading
"""

import torch
import time
from torch.utils.data import DataLoader
from src.models.common import get_cifar10_loaders
from src.config_loader import load_machine_config, apply_machine_config, get_dataloader_kwargs


def mini_training_loop(loader, device, num_batches=100):
    """Simulate a training loop with simple operations"""
    # Simple model for testing
    model = torch.nn.Sequential(
        torch.nn.Conv2d(3, 32, 3, padding=1),
        torch.nn.ReLU(),
        torch.nn.Conv2d(32, 64, 3, padding=1),
        torch.nn.ReLU(),
        torch.nn.AdaptiveAvgPool2d(1),
        torch.nn.Flatten(),
        torch.nn.Linear(64, 10)
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.CrossEntropyLoss()

    model.train()
    total_loss = 0

    for i, (images, labels) in enumerate(loader):
        if i >= num_batches:
            break

        images = images.to(device)
        labels = labels.to(device)

        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        # Synchronize for accurate timing
        if device.type == 'mps':
            torch.mps.synchronize()
        elif device.type == 'cuda':
            torch.cuda.synchronize()

    return total_loss / num_batches


def test_baseline():
    """Test with baseline settings (num_workers=0)"""
    print("\n" + "="*70)
    print("BASELINE TEST (num_workers=0, pin_memory=False)")
    print("="*70)

    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Device: {device}")

    # Load data with baseline settings
    train_loader, _ = get_cifar10_loaders(
        batch_size=128,
        data_dir='data',
        num_workers=0  # Single-threaded
    )

    print(f"\nRunning 100 training batches...")
    start = time.time()
    avg_loss = mini_training_loop(train_loader, device, num_batches=100)
    baseline_time = time.time() - start

    print(f"  Time: {baseline_time:.2f}s")
    print(f"  Throughput: {100/baseline_time:.2f} batches/sec")
    print(f"  Avg loss: {avg_loss:.4f}")

    return baseline_time


def test_optimized():
    """Test with optimized settings from machine config"""
    print("\n" + "="*70)
    print("OPTIMIZED TEST (from machine config)")
    print("="*70)

    config = load_machine_config()
    device = apply_machine_config(config)

    # Load data with optimized settings
    loader_kwargs = get_dataloader_kwargs(config)
    num_workers = loader_kwargs['num_workers']

    print(f"\nDataLoader settings:")
    print(f"  num_workers: {num_workers}")
    print(f"  pin_memory: {loader_kwargs['pin_memory']}")
    print(f"  persistent_workers: {loader_kwargs['persistent_workers']}")
    print(f"  prefetch_factor: {loader_kwargs['prefetch_factor']}")

    train_loader, _ = get_cifar10_loaders(
        batch_size=128,
        data_dir='data',
        num_workers=num_workers
    )

    print(f"\nRunning 100 training batches...")
    start = time.time()
    avg_loss = mini_training_loop(train_loader, device, num_batches=100)
    optimized_time = time.time() - start

    print(f"  Time: {optimized_time:.2f}s")
    print(f"  Throughput: {100/optimized_time:.2f} batches/sec")
    print(f"  Avg loss: {avg_loss:.4f}")

    return optimized_time


def main():
    print("\n" + "="*70)
    print("REAL-WORLD SPEEDUP TEST")
    print("="*70)
    print("\nTesting with actual CIFAR-10 data and training loop")
    print("This measures the benefit of parallel data loading (num_workers)")
    print("\nNote: torch.compile is not yet supported on MPS backend")
    print("      Expected speedup: ~2-2.5× from data loading alone")
    print("\nRunning tests (takes ~3-4 minutes)...")

    baseline_time = test_baseline()
    optimized_time = test_optimized()

    # Calculate speedup
    speedup = baseline_time / optimized_time

    print("\n" + "="*70)
    print("RESULTS")
    print("="*70)
    print(f"\nBaseline time:   {baseline_time:.2f}s (100 batches)")
    print(f"Optimized time:  {optimized_time:.2f}s (100 batches)")
    print(f"\n✓ Speedup: {speedup:.2f}×")

    # Project to full training
    batches_per_epoch = 390  # CIFAR-10 train set / batch_size=128
    epochs = 200

    baseline_hours = (baseline_time / 100) * batches_per_epoch * epochs / 3600
    optimized_hours = (optimized_time / 100) * batches_per_epoch * epochs / 3600

    print(f"\nProjected training time (200 epochs):")
    print(f"  Baseline:   {baseline_hours:.1f} hours")
    print(f"  Optimized:  {optimized_hours:.1f} hours")
    print(f"  Time saved: {baseline_hours - optimized_hours:.1f} hours")

    print("\n" + "="*70)
    if speedup >= 2.0:
        print("✓ Excellent! Optimizations are working well")
        print("  Data loading parallelization is providing significant speedup")
    elif speedup >= 1.5:
        print("✓ Good! Optimizations are providing moderate speedup")
    elif speedup >= 1.2:
        print("⚠️  Modest speedup - optimizations are partially working")
    else:
        print("❌ Limited speedup - may need to check settings")

    print("\nNote: When torch.compile adds MPS support, expect an additional")
    print("      1.3-1.5× speedup on top of this for combined ~3-3.5× total")
    print("="*70)


if __name__ == '__main__':
    main()
