"""
Train stock (baseline) unconditional DCGAN on CIFAR-10.
Uses BatchNorm, ConvTranspose — standard DCGAN recipe.
Expected FID ~42 (DCGAN ceiling on CIFAR-10).

Usage:
    python train_stock_gan.py [--epochs 100] [--batch-size 128]
"""
import argparse
from models.stock import StockGenerator, StockDiscriminator
from models.common import get_cifar10_loaders
from train_utils import get_device, train_gan, make_run_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr-g", type=float, default=2e-4)
    parser.add_argument("--lr-d", type=float, default=2e-4)
    parser.add_argument("--latent-dim", type=int, default=100)
    parser.add_argument("--ngf", type=int, default=64)
    parser.add_argument("--ndf", type=int, default=64)
    parser.add_argument("--data-dir", type=str, default="data")
    args = parser.parse_args()

    device = get_device()
    print(f"Device: {device}")

    train_loader, _ = get_cifar10_loaders(
        data_dir=args.data_dir, batch_size=args.batch_size, normalize=True
    )

    run_dir = make_run_dir("stock_dcgan")

    gen = StockGenerator(latent_dim=args.latent_dim, ngf=args.ngf)
    disc = StockDiscriminator(ndf=args.ndf)

    train_gan(
        gen, disc, "stock_dcgan", train_loader,
        epochs=args.epochs, latent_dim=args.latent_dim,
        lr_g=args.lr_g, lr_d=args.lr_d, device=device,
        run_dir=run_dir,
        loss_type="bce",
        conditional=False,
        n_dis=1,
        beta1=0.5, beta2=0.999,
    )


if __name__ == "__main__":
    main()
