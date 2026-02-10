"""
Train stock (baseline) classifier on CIFAR-10.
Uses BatchNorm, MaxPool, flatten→dense head.

Usage:
    python train_stock_classifier.py [--epochs 50] [--batch-size 128]
"""
import argparse
from models.stock import StockClassifier
from models.common import get_cifar10_loaders
from train_utils import get_device
from train_classifier_utils import train_classifier
from train_utils import make_run_dir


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

    run_dir = make_run_dir("stock_classifier")

    model = StockClassifier(num_classes=10)
    train_classifier(
        model, "stock_classifier", train_loader, test_loader,
        epochs=args.epochs, lr=args.lr, device=device,
        run_dir=run_dir
    )


if __name__ == "__main__":
    main()
