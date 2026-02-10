#!/usr/bin/env python3
"""
Train HybridTinyDiscriminator with all optimizations enabled.
Expected: ~1.5 hours for 200 epochs (vs ~5 hours baseline)
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.zk_optimized import ZKGenerator, HybridTinyDiscriminator
from models.common import get_cifar10_loaders
from train_utils import train_gan, get_device

if __name__ == '__main__':
    print("="*70)
    print("OPTIMIZED TRAINING: HybridTinyDiscriminator")
    print("="*70)
    print("\nOptimizations enabled:")
    print("  ✓ Parallel data loading (num_workers=4)")
    print("  ✓ Pinned memory (fast CPU→GPU)")
    print("  ✓ Prefetch batches (reduce waiting)")
    print("  ✓ Torch.compile (kernel fusion)")
    print("\nExpected speedup: ~3-4× vs baseline")
    print("Expected time: ~1.5 hours for 200 epochs")
    print("="*70 + "\n")

    device = get_device()
    print(f"Device: {device}\n")

    # Fast data loading (optimizations in get_cifar10_loaders)
    train_loader, _ = get_cifar10_loaders(
        batch_size=128,
        num_workers=4,  # Parallel workers
    )

    # Models
    print("Creating models...")
    gen = ZKGenerator(latent_dim=128, ch=256)
    disc = HybridTinyDiscriminator(ch=64)

    print(f"Generator params: {sum(p.numel() for p in gen.parameters()):,}")
    print(f"Discriminator params: {sum(p.numel() for p in disc.parameters()):,}")

    # Train (compile happens inside train_gan)
    train_gan(
        gen=gen, disc=disc,
        name="hybrid_optimized",
        train_loader=train_loader,
        epochs=200,
        latent_dim=128,
        lr_g=2e-4, lr_d=2e-4,
        device=device,
        loss_type="hinge",
        n_dis=3,
        beta1=0.0, beta2=0.9,
    )

    print("\n" + "="*70)
    print("TRAINING COMPLETE!")
    print("="*70)
    print("\nNext steps:")
    print("  1. Check samples: runs/*/samples/")
    print("  2. View loss curves: runs/*/metrics/results.json")
    print("  3. Compile to EZKL: python export_onnx.py")
    print("="*70)
