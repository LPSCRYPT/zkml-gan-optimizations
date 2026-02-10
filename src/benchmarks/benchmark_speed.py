#!/usr/bin/env python3
"""
Benchmark training speed with different optimization levels.
Quick test with nano variant (smallest, fastest to test).
"""
import time
import sys
import torch

from src.models.zk_optimized import ZKGenerator, NanoDiscriminator
from src.models.common import get_cifar10_loaders
from src.training.utils import train_gan, get_device


def benchmark(name, num_workers=4, use_compile=True, epochs=5):
    """Run a quick training benchmark."""
    print(f"\n{'='*70}")
    print(f"BENCHMARK: {name}")
    print(f"  num_workers={num_workers}, compile={use_compile}, epochs={epochs}")
    print(f"{'='*70}\n")

    device = get_device()
    print(f"Device: {device}")

    # Data loading with specified workers
    train_loader, _ = get_cifar10_loaders(batch_size=128, num_workers=num_workers)

    # Models
    gen = ZKGenerator(latent_dim=128, ch=256)
    disc = NanoDiscriminator(ch=32)

    # Disable compile if requested
    if not use_compile and hasattr(torch, 'compile'):
        # Monkey patch to disable
        original_compile = torch.compile
        torch.compile = lambda x, **kwargs: x

    t_start = time.time()

    try:
        result = train_gan(
            gen=gen, disc=disc,
            name=f"benchmark_{name}",
            train_loader=train_loader,
            epochs=epochs,
            latent_dim=128,
            lr_g=2e-4, lr_d=2e-4,
            device=device,
            loss_type="hinge",
            n_dis=3,
            beta1=0.0, beta2=0.9,
        )
        t_end = time.time()
        elapsed = t_end - t_start

        print(f"\n{'='*70}")
        print(f"BENCHMARK COMPLETE: {name}")
        print(f"  Total time: {elapsed:.1f}s ({elapsed/60:.1f} min)")
        print(f"  Time per epoch: {elapsed/epochs:.1f}s")
        print(f"  Estimated 200 epochs: {elapsed/epochs*200/60:.1f} min")
        print(f"{'='*70}\n")

        return elapsed

    finally:
        # Restore compile
        if not use_compile and hasattr(torch, 'compile'):
            torch.compile = original_compile


if __name__ == "__main__":
    print("Training Speed Benchmark")
    print("Using nano discriminator (1.4M MACs) for quick testing")
    print("="*70)

    # Test configurations
    results = {}

    # Baseline: single-threaded, no compile
    if '--baseline' in sys.argv or '--all' in sys.argv:
        print("\n[1/4] Testing BASELINE (num_workers=0, no compile)...")
        results['baseline'] = benchmark(
            "baseline",
            num_workers=0,
            use_compile=False,
            epochs=5
        )

    # Optimization 1: Parallel data loading
    if '--workers' in sys.argv or '--all' in sys.argv:
        print("\n[2/4] Testing PARALLEL DATA LOADING (num_workers=4)...")
        results['workers'] = benchmark(
            "workers",
            num_workers=4,
            use_compile=False,
            epochs=5
        )

    # Optimization 2: + Torch compile
    if '--compile' in sys.argv or '--all' in sys.argv:
        print("\n[3/4] Testing + TORCH.COMPILE...")
        results['compile'] = benchmark(
            "compile",
            num_workers=4,
            use_compile=True,
            epochs=5
        )

    # Quick default test
    if not any(arg in sys.argv for arg in ['--baseline', '--workers', '--compile', '--all']):
        print("\nRunning default: optimized configuration")
        print("(Use --all to test all configurations)\n")
        results['optimized'] = benchmark(
            "optimized",
            num_workers=4,
            use_compile=True,
            epochs=5
        )

    # Summary
    if len(results) > 1:
        print("\n" + "="*70)
        print("BENCHMARK SUMMARY")
        print("="*70)
        baseline_time = results.get('baseline', list(results.values())[0])
        for name, elapsed in results.items():
            speedup = baseline_time / elapsed
            print(f"  {name:20s}: {elapsed:6.1f}s  ({speedup:4.2f}× speedup)")
        print("="*70)
