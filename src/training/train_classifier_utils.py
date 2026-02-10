"""
Shared classifier training loop.
"""
import os
import time
import json

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from models.common import (
    count_parameters, estimate_mac_count,
    count_nonlinear_activations, count_normalization_ops
)
from train_utils import make_run_dir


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
                     epochs, lr, device, run_dir=None):
    """Train a classifier. If run_dir is None, creates one automatically."""
    if run_dir is None:
        run_dir = make_run_dir(name)

    ckpt_dir = os.path.join(run_dir, "checkpoints")
    metrics_dir = os.path.join(run_dir, "metrics")

    print(f"\n{'='*60}")
    print(f"Training: {name}")
    print(f"Run directory: {run_dir}")
    print(f"{'='*60}")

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

    # Save run config
    config = {
        "name": name, "epochs": epochs, "lr": lr,
        "device": str(device), "params": params, "macs": macs,
        "nonlinear_activations": nl_acts,
        "normalization_layers": {k: v for k, v in norm_ops.items()},
    }
    with open(os.path.join(metrics_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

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
            torch.save(model.state_dict(),
                       os.path.join(ckpt_dir, "best.pt"))

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{epochs} | "
                  f"Train {train_acc:5.1f}% | Test {test_acc:5.1f}% | "
                  f"Loss {test_loss:.4f}")

    t_elapsed = time.time() - t_start

    # Save final checkpoint
    torch.save(model.state_dict(), os.path.join(ckpt_dir, "final.pt"))

    print(f"\n  Best test accuracy: {best_acc:.2f}%")
    print(f"  Training time: {t_elapsed:.1f}s ({t_elapsed/epochs:.1f}s/epoch)")
    print(f"  Run saved to: {run_dir}")

    result = {
        "name": name,
        "run_dir": run_dir,
        "params": params,
        "macs": macs,
        "nonlinear_activations": nl_acts,
        "normalization_layers": {k: v for k, v in norm_ops.items()},
        "best_test_acc": best_acc,
        "final_test_acc": history["test_acc"][-1],
        "training_time_s": t_elapsed,
        "history": history,
    }

    with open(os.path.join(metrics_dir, "results.json"), "w") as f:
        json.dump(result, f, indent=2, default=str)

    return result
