#!/usr/bin/env python3
"""
Train SNGAN with multiple discriminator variants.

All variants share the same full SNGAN generator (ch=256).
Each discriminator targets < 5M constraints for ZK tractability.

Original Variants (3-layer):
  A. MinimalDiscriminator     — baseline, 3 stride-2 convs, ch=64→128→256, ~9.8M MACs
  B. DepthwiseSepDiscriminator — depthwise separable convs, ~1.5M MACs
  C. DeeperNarrowDiscriminator — 4 layers at ch=32, more nonlinear capacity, ~7.3M MACs
  D. PatchDiscriminator        — PatchGAN-style, no FC layer, 4×4 output grid, ~17.6M MACs
  E. ZKDiscriminator (SNGAN)   — full SNGAN ResBlock D for quality reference, ~254M MACs

Ultra-Minimal Variants (2-layer, ZK-first design):
  F. TinyDiscriminator         — 2 layers, ch=64→128, ~1.2M MACs
  G. NanoDiscriminator         — 2 layers, ch=32→64, ~310K MACs
  H. MicroDiscriminator        — 2 layers, ch=16→32, ~81K MACs (extreme, may be too weak)
  I. HybridTinyDiscriminator   — 2 layers, standard + dwsep, ~180K MACs (best of both worlds)
"""
import os
import sys
import argparse

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.zk_optimized import (
    ZKGenerator, ZKDiscriminator,
    MinimalDiscriminator, DepthwiseSepDiscriminator,
    DeeperNarrowDiscriminator, PatchDiscriminator,
    TinyDiscriminator, NanoDiscriminator,
    MicroDiscriminator, HybridTinyDiscriminator,
)
from models.common import (
    count_parameters, estimate_mac_count,
    count_nonlinear_activations, count_normalization_ops,
    get_cifar10_loaders,
)
from train_utils import train_gan, get_device, d_loss_hinge, g_loss_hinge


VARIANTS = {
    # Original variants
    "minimal":   lambda: MinimalDiscriminator(ch=64),
    "dwsep":     lambda: DepthwiseSepDiscriminator(ch=64),
    "deep":      lambda: DeeperNarrowDiscriminator(ch=32),
    "patch":     lambda: PatchDiscriminator(ch=64),
    "sngan":     lambda: ZKDiscriminator(ch=128),

    # Ultra-minimal variants (2-layer architectures)
    "tiny":      lambda: TinyDiscriminator(ch=64),       # 2-layer, ch=64→128
    "nano":      lambda: NanoDiscriminator(ch=32),       # 2-layer, ch=32→64
    "micro":     lambda: MicroDiscriminator(ch=16),      # 2-layer, ch=16→32 (extreme)
    "hybrid":    lambda: HybridTinyDiscriminator(ch=64), # 2-layer, dwsep on 2nd
}


def profile_discriminator(disc, name):
    """Print ZK-relevant metrics for a discriminator."""
    params = count_parameters(disc)
    macs = estimate_mac_count(disc, (3, 32, 32))
    acts = count_nonlinear_activations(disc, (3, 32, 32))
    norms = count_normalization_ops(disc)

    print(f"\n  [{name}]")
    print(f"    Params:          {params:>10,}")
    print(f"    MACs:            {macs:>10,}")
    print(f"    ReLU activations:{acts:>10,}")
    print(f"    Est. constraints:~{macs + acts * 2:,}")
    print(f"    Norms: {norms}")
    return {"name": name, "params": params, "macs": macs, "activations": acts}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", type=str, default="minimal",
                        choices=list(VARIANTS.keys()) + ["all"],
                        help="Which discriminator variant to train. "
                             "'all' runs minimal, deep, patch sequentially.")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--profile-only", action="store_true",
                        help="Just print model profiles, don't train")
    args = parser.parse_args()

    device = get_device()
    print(f"Device: {device}")

    # ── Profile all variants ──
    print("\n" + "=" * 60)
    print("DISCRIMINATOR VARIANT PROFILES")
    print("=" * 60)

    profiles = {}
    for name, make_disc in VARIANTS.items():
        d = make_disc()
        profiles[name] = profile_discriminator(d, name)

    # Summary table
    print("\n" + "-" * 70)
    print(f"  {'Variant':<12} {'Params':>10} {'MACs':>12} {'Est. constr.':>14}")
    print(f"  {'-'*12} {'-'*10} {'-'*12} {'-'*14}")
    for name, p in profiles.items():
        est = p['macs'] + p['activations'] * 2
        print(f"  {name:<12} {p['params']:>10,} {p['macs']:>12,} {est:>14,}")
    print("-" * 70)

    if args.profile_only:
        return

    # ── Select variants to train ──
    if args.variant == "all":
        # Train most promising variants (excludes sngan - too large, and micro - likely too weak)
        to_train = ["hybrid", "nano", "tiny", "dwsep", "minimal"]
    else:
        to_train = [args.variant]

    # ── Data ──
    print("\n" + "=" * 60)
    print("LOADING DATA")
    print("=" * 60)
    train_loader, _ = get_cifar10_loaders(batch_size=128)
    print(f"  Train batches: {len(train_loader)}")

    latent_dim = 128

    # ── Train each variant ──
    for variant_name in to_train:
        print(f"\n{'='*60}")
        print(f"TRAINING VARIANT: {variant_name}")
        print(f"{'='*60}")

        gen = ZKGenerator(latent_dim=latent_dim, ch=256)
        disc = VARIANTS[variant_name]()

        # PatchGAN needs modified loss (average over spatial output)
        if variant_name == "patch":
            result = train_gan(
                gen=gen, disc=disc,
                name=f"variant_{variant_name}",
                train_loader=train_loader,
                epochs=args.epochs,
                latent_dim=latent_dim,
                lr_g=2e-4, lr_d=2e-4,
                device=device,
                loss_type="hinge",
                conditional=False,
                n_dis=3,
                beta1=0.0, beta2=0.9,
            )
        elif variant_name == "sngan":
            # SNGAN uses n_dis=5 (paper standard)
            result = train_gan(
                gen=gen, disc=disc,
                name=f"variant_{variant_name}",
                train_loader=train_loader,
                epochs=args.epochs,
                latent_dim=latent_dim,
                lr_g=2e-4, lr_d=2e-4,
                device=device,
                loss_type="hinge",
                conditional=False,
                n_dis=5,
                beta1=0.0, beta2=0.9,
            )
        else:
            result = train_gan(
                gen=gen, disc=disc,
                name=f"variant_{variant_name}",
                train_loader=train_loader,
                epochs=args.epochs,
                latent_dim=latent_dim,
                lr_g=2e-4, lr_d=2e-4,
                device=device,
                loss_type="hinge",
                conditional=False,
                n_dis=3,
                beta1=0.0, beta2=0.9,
            )

        print(f"\n  ✓ {variant_name} complete: {result['run_dir']}")
        print(f"    G params: {result['g_params']:,}, D params: {result['d_params']:,}")
        print(f"    Time: {result['training_time_s']:.0f}s")


if __name__ == "__main__":
    main()
