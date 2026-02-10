"""
Train stock vs ZK-optimized classifiers on CIFAR-10.
Compares accuracy, parameter count, and ZK-relevant metrics.

Usage:
    python train_classifier.py [--epochs 50] [--batch-size 128] [--data-dir data]
"""
import argparse
import json
import os
import time

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from models.stock import StockClassifier
from models.zk_optimized import ZKClassifier
from models.common import (
    count_parameters, model_summary, estimate_mac_count,
    count_nonlinear_activations, count_normalization_ops,
    get_cifar10_loaders
)


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="  Train", leave=False)
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)
        pbar.set_postfix(loss=f"{total_loss/total:.4f}", acc=f"{100.*correct/total:.1f}%")

    return total_loss / total, 100.0 * correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="  Eval ", leave=False)
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)
        pbar.set_postfix(acc=f"{100.*correct/total:.1f}%")

    return total_loss / total, 100.0 * correct / total


def train_classifier(model, name, train_loader, test_loader,
                     epochs, lr, device, save_dir="checkpoints"):
    print(f"\n{'='*60}")
    print(f"Training: {name}")
    print(f"{'='*60}")

    # Model stats
    params = count_parameters(model)
    input_shape = (3, 32, 32)
    macs = estimate_mac_count(model, input_shape)
    nl_acts = count_nonlinear_activations(model, input_shape)
    norm_ops = count_normalization_ops(model)

    print(f"  Parameters:           {params:,}")
    print(f"  MACs (per inference): {macs:,}")
    print(f"  Nonlinear activations:{nl_acts:,}")
    print(f"  Normalization layers: {norm_ops}")
    print()

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = 0.0
    history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}

    t_start = time.time()
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)

        if test_acc > best_acc:
            best_acc = test_acc
            os.makedirs(save_dir, exist_ok=True)
            torch.save(model.state_dict(),
                       os.path.join(save_dir, f"{name}.pt"))

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{epochs} | "
                  f"Train {train_acc:5.1f}% | Test {test_acc:5.1f}% | "
                  f"Loss {test_loss:.4f}")

    t_elapsed = time.time() - t_start
    print(f"\n  Best test accuracy: {best_acc:.2f}%")
    print(f"  Training time: {t_elapsed:.1f}s ({t_elapsed/epochs:.1f}s/epoch)")

    return {
        "name": name,
        "params": params,
        "macs": macs,
        "nonlinear_activations": nl_acts,
        "normalization_layers": norm_ops,
        "best_test_acc": best_acc,
        "final_test_acc": history["test_acc"][-1],
        "training_time_s": t_elapsed,
        "history": history,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--data-dir", type=str, default="data")
    args = parser.parse_args()

    # MPS lacks aten::vdot needed by spectral_norm — enable CPU fallback
    if torch.backends.mps.is_available():
        import os
        os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

    device = (
        torch.device("mps") if torch.backends.mps.is_available()
        else torch.device("cuda") if torch.cuda.is_available()
        else torch.device("cpu")
    )
    print(f"Device: {device}")

    # Load data (normalized to [-1, 1])
    # For classifiers we actually want [0, 1] with standard normalization,
    # but for simplicity and GAN compatibility we'll use [-1, 1] throughout.
    train_loader, test_loader = get_cifar10_loaders(
        data_dir=args.data_dir, batch_size=args.batch_size, normalize=True
    )

    # ── Train both variants ──────────────────────────────────────────────
    results = []

    # Stock classifier
    stock_model = StockClassifier(num_classes=10)
    r = train_classifier(
        stock_model, "stock_classifier", train_loader, test_loader,
        epochs=args.epochs, lr=args.lr, device=device
    )
    results.append(r)

    # ZK-optimized classifier
    zk_model = ZKClassifier(num_classes=10)
    r = train_classifier(
        zk_model, "zk_classifier", train_loader, test_loader,
        epochs=args.epochs, lr=args.lr, device=device
    )
    results.append(r)

    # ── Summary ──────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("COMPARISON SUMMARY")
    print(f"{'='*60}")
    print(f"{'Metric':<30} {'Stock':>12} {'ZK-Opt':>12} {'Ratio':>8}")
    print("-" * 62)

    s, z = results[0], results[1]
    print(f"{'Parameters':<30} {s['params']:>12,} {z['params']:>12,} "
          f"{s['params']/z['params']:>7.1f}×")
    print(f"{'MACs':<30} {s['macs']:>12,} {z['macs']:>12,} "
          f"{s['macs']/z['macs']:>7.1f}×")
    print(f"{'Nonlinear activations':<30} {s['nonlinear_activations']:>12,} "
          f"{z['nonlinear_activations']:>12,} "
          f"{s['nonlinear_activations']/max(z['nonlinear_activations'],1):>7.1f}×")
    print(f"{'BatchNorm layers':<30} "
          f"{s['normalization_layers']['BatchNorm']:>12} "
          f"{z['normalization_layers']['BatchNorm']:>12}")
    print(f"{'SpectralNorm layers':<30} "
          f"{s['normalization_layers']['SpectralNorm']:>12} "
          f"{z['normalization_layers']['SpectralNorm']:>12}")
    print(f"{'Best test accuracy':<30} {s['best_test_acc']:>11.2f}% "
          f"{z['best_test_acc']:>11.2f}%")
    print(f"{'Training time':<30} {s['training_time_s']:>11.1f}s "
          f"{z['training_time_s']:>11.1f}s")

    # Save results
    os.makedirs("benchmarks", exist_ok=True)
    # Strip history for JSON (keep it small)
    for r in results:
        r["normalization_layers"] = {
            k: v for k, v in r["normalization_layers"].items()
        }
    with open("benchmarks/classifier_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to benchmarks/classifier_results.json")


if __name__ == "__main__":
    main()
