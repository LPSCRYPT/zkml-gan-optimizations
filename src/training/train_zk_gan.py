"""
Train ZK-optimized SNGAN on CIFAR-10.
Uses spectral normalization, hinge loss, ResBlocks — all ZK-friendly.

SNGAN paper defaults:
  - Hinge loss
  - n_dis=5 (5 D updates per 1 G update)
  - Adam(lr=2e-4, beta1=0.0, beta2=0.9)
  - 100K generator iterations ≈ 500 epochs at batch 64

Usage:
    python train_zk_gan.py [--epochs 200] [--batch-size 64]
"""
import os
# MPS fallback for spectral norm vdot operation
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import argparse
from models.zk_optimized import ZKGenerator, ZKDiscriminator
from models.common import get_cifar10_loaders
from train_utils import get_device, train_gan, make_run_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr-g", type=float, default=2e-4)
    parser.add_argument("--lr-d", type=float, default=2e-4)
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--n-dis", type=int, default=5,
                        help="D updates per G update (SNGAN default: 5)")
    parser.add_argument("--g-ch", type=int, default=256,
                        help="Generator channel width")
    parser.add_argument("--d-ch", type=int, default=128,
                        help="Discriminator channel width")
    parser.add_argument("--data-dir", type=str, default="data")
    args = parser.parse_args()

    device = get_device()
    print(f"Device: {device}")

    train_loader, _ = get_cifar10_loaders(
        data_dir=args.data_dir, batch_size=args.batch_size, normalize=True
    )

    run_dir = make_run_dir("zk_sngan")

    gen = ZKGenerator(latent_dim=args.latent_dim, ch=args.g_ch)
    disc = ZKDiscriminator(ch=args.d_ch)

    train_gan(
        gen, disc, "zk_sngan", train_loader,
        epochs=args.epochs, latent_dim=args.latent_dim,
        lr_g=args.lr_g, lr_d=args.lr_d, device=device,
        run_dir=run_dir,
        loss_type="hinge",
        conditional=False,
        n_dis=args.n_dis,
        beta1=0.0, beta2=0.9,
    )


if __name__ == "__main__":
    main()
