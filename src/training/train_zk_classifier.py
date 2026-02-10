"""
Train ZK-optimized classifier on CIFAR-10.
Uses SpectralNorm, stride-2 conv, GlobalAvgPool.

Usage:
    python train_zk_classifier.py [--epochs 50] [--batch-size 128]
"""
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"  # must be before torch import

import argparse
from models.zk_optimized import ZKClassifier
from models.common import get_cifar10_loaders
from train_utils import get_device, make_run_dir
from train_classifier_utils import train_classifier


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--data-dir", type=str, default="data")
    args = parser.parse_args()

    device = get_device()
    print(f"Device: {device}")

    train_loader, test_loader = get_cifar10_loaders(
        data_dir=args.data_dir, batch_size=args.batch_size, normalize=True
    )

    run_dir = make_run_dir("zk_classifier")

    model = ZKClassifier(num_classes=10)
    train_classifier(
        model, "zk_classifier", train_loader, test_loader,
        epochs=args.epochs, lr=args.lr, device=device,
        run_dir=run_dir
    )


if __name__ == "__main__":
    main()
