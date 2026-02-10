"""
Train stock vs ZK-optimized conditional GANs on CIFAR-10.

Usage:
    python train_gan.py [--epochs 100] [--batch-size 128] [--data-dir data]
"""
import argparse
import json
import os
import time

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from tqdm import tqdm

from models.stock import StockGenerator, StockDiscriminator
from models.zk_optimized import ZKGenerator, ZKDiscriminator
from models.common import (
    count_parameters, estimate_mac_count, count_nonlinear_activations,
    count_normalization_ops, get_cifar10_loaders
)


def save_image_grid(images, path, nrow=8):
    """Save a grid of images. Images should be in [-1, 1]."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    images = (images.cpu().detach() + 1) / 2  # [-1,1] → [0,1]
    images = images.clamp(0, 1)
    n = min(images.size(0), nrow * nrow)
    fig, axes = plt.subplots(nrow, nrow, figsize=(nrow, nrow))
    for i in range(nrow):
        for j in range(nrow):
            idx = i * nrow + j
            ax = axes[i][j] if nrow > 1 else axes[j]
            if idx < n:
                img = images[idx].permute(1, 2, 0).numpy()
                ax.imshow(img)
            ax.axis("off")
    plt.tight_layout(pad=0.1)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def train_gan(gen, disc, name, train_loader, epochs, latent_dim,
              lr_g, lr_d, device, save_dir="checkpoints", img_dir="outputs"):
    print(f"\n{'='*60}")
    print(f"Training GAN: {name}")
    print(f"{'='*60}")

    input_shape_g = None  # Generator has variable input
    input_shape_d = (4, 32, 32)  # img_channels + 1 class channel

    g_params = count_parameters(gen)
    d_params = count_parameters(disc)
    d_norms = count_normalization_ops(disc)

    print(f"  Generator params:     {g_params:,}")
    print(f"  Discriminator params: {d_params:,}")
    print(f"  Total params:         {g_params + d_params:,}")
    print(f"  Disc normalization:   {d_norms}")
    print()

    gen = gen.to(device)
    disc = disc.to(device)

    criterion = nn.BCEWithLogitsLoss()
    opt_g = optim.Adam(gen.parameters(), lr=lr_g, betas=(0.5, 0.999))
    opt_d = optim.Adam(disc.parameters(), lr=lr_d, betas=(0.5, 0.999))

    # Fixed noise for visual tracking
    n_vis = 64
    fixed_z = torch.randn(n_vis, latent_dim, device=device)
    fixed_labels = torch.arange(10, device=device).repeat(n_vis // 10 + 1)[:n_vis]

    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(save_dir, exist_ok=True)

    history = {"d_loss": [], "g_loss": [], "d_real_acc": [], "d_fake_acc": []}

    t_start = time.time()
    for epoch in range(1, epochs + 1):
        gen.train()
        disc.train()
        epoch_d_loss = 0.0
        epoch_g_loss = 0.0
        epoch_d_real = 0.0
        epoch_d_fake = 0.0
        n_batches = 0

        pbar = tqdm(train_loader, desc=f"  Epoch {epoch}/{epochs}", leave=False)
        for real_images, real_labels in pbar:
            batch_size = real_images.size(0)
            real_images = real_images.to(device)
            real_labels = real_labels.to(device)

            real_target = torch.ones(batch_size, 1, device=device)
            fake_target = torch.zeros(batch_size, 1, device=device)

            # ── Train Discriminator ──────────────────────────────────
            opt_d.zero_grad()

            # Real
            d_real = disc(real_images, real_labels)
            loss_real = criterion(d_real, real_target)

            # Fake
            z = torch.randn(batch_size, latent_dim, device=device)
            fake_labels = torch.randint(0, 10, (batch_size,), device=device)
            fake_images = gen(z, fake_labels).detach()
            d_fake = disc(fake_images, fake_labels)
            loss_fake = criterion(d_fake, fake_target)

            d_loss = loss_real + loss_fake
            d_loss.backward()
            opt_d.step()

            # Discriminator accuracy
            d_real_acc = (d_real > 0).float().mean().item()
            d_fake_acc = (d_fake < 0).float().mean().item()

            # ── Train Generator ──────────────────────────────────────
            opt_g.zero_grad()

            z = torch.randn(batch_size, latent_dim, device=device)
            fake_labels = torch.randint(0, 10, (batch_size,), device=device)
            fake_images = gen(z, fake_labels)
            d_fake_for_g = disc(fake_images, fake_labels)
            g_loss = criterion(d_fake_for_g, real_target)
            g_loss.backward()
            opt_g.step()

            epoch_d_loss += d_loss.item()
            epoch_g_loss += g_loss.item()
            epoch_d_real += d_real_acc
            epoch_d_fake += d_fake_acc
            n_batches += 1
            pbar.set_postfix(
                D=f"{epoch_d_loss/n_batches:.3f}",
                G=f"{epoch_g_loss/n_batches:.3f}",
                Dr=f"{epoch_d_real/n_batches:.2f}",
                Df=f"{epoch_d_fake/n_batches:.2f}"
            )

        # Epoch averages
        epoch_d_loss /= n_batches
        epoch_g_loss /= n_batches
        epoch_d_real /= n_batches
        epoch_d_fake /= n_batches

        history["d_loss"].append(epoch_d_loss)
        history["g_loss"].append(epoch_g_loss)
        history["d_real_acc"].append(epoch_d_real)
        history["d_fake_acc"].append(epoch_d_fake)

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{epochs} | "
                  f"D_loss {epoch_d_loss:.4f} | G_loss {epoch_g_loss:.4f} | "
                  f"D(real) {epoch_d_real:.2f} | D(fake) {epoch_d_fake:.2f}")

            # Save sample images
            gen.eval()
            with torch.no_grad():
                samples = gen(fixed_z, fixed_labels)
            save_image_grid(samples, os.path.join(img_dir, f"{name}_epoch{epoch:03d}.png"))

    t_elapsed = time.time() - t_start

    # Save final models
    torch.save(gen.state_dict(), os.path.join(save_dir, f"{name}_gen.pt"))
    torch.save(disc.state_dict(), os.path.join(save_dir, f"{name}_disc.pt"))

    # Final samples
    gen.eval()
    with torch.no_grad():
        final_samples = gen(fixed_z, fixed_labels)
    save_image_grid(final_samples, os.path.join(img_dir, f"{name}_final.png"))

    print(f"\n  Training time: {t_elapsed:.1f}s ({t_elapsed/epochs:.1f}s/epoch)")

    return {
        "name": name,
        "g_params": g_params,
        "d_params": d_params,
        "total_params": g_params + d_params,
        "d_normalization": count_normalization_ops(disc),
        "training_time_s": t_elapsed,
        "history": history,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr-g", type=float, default=2e-4)
    parser.add_argument("--lr-d", type=float, default=2e-4)
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--zk-only", action="store_true",
                        help="Skip stock GAN, train only ZK-optimized")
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

    train_loader, _ = get_cifar10_loaders(
        data_dir=args.data_dir, batch_size=args.batch_size, normalize=True
    )

    results = []

    # ── Stock GAN ────────────────────────────────────────────────────────
    if not args.zk_only:
        stock_gen = StockGenerator(latent_dim=args.latent_dim)
        stock_disc = StockDiscriminator()
        r = train_gan(
            stock_gen, stock_disc, "stock_gan", train_loader,
            epochs=args.epochs, latent_dim=args.latent_dim,
            lr_g=args.lr_g, lr_d=args.lr_d, device=device
        )
        results.append(r)

    # ── ZK-Optimized GAN ────────────────────────────────────────────────
    zk_gen = ZKGenerator(latent_dim=args.latent_dim)
    zk_disc = ZKDiscriminator()
    r = train_gan(
        zk_gen, zk_disc, "zk_gan", train_loader,
        epochs=args.epochs, latent_dim=args.latent_dim,
        lr_g=args.lr_g, lr_d=args.lr_d, device=device
    )
    results.append(r)

    # ── Summary ──────────────────────────────────────────────────────────
    if len(results) == 2:
        print(f"\n{'='*60}")
        print("GAN COMPARISON SUMMARY")
        print(f"{'='*60}")
        print(f"{'Metric':<30} {'Stock':>12} {'ZK-Opt':>12} {'Ratio':>8}")
        print("-" * 62)

        s, z = results[0], results[1]
        print(f"{'Generator params':<30} {s['g_params']:>12,} {z['g_params']:>12,} "
              f"{s['g_params']/z['g_params']:>7.1f}×")
        print(f"{'Discriminator params':<30} {s['d_params']:>12,} {z['d_params']:>12,} "
              f"{s['d_params']/z['d_params']:>7.1f}×")
        print(f"{'Total params':<30} {s['total_params']:>12,} {z['total_params']:>12,} "
              f"{s['total_params']/z['total_params']:>7.1f}×")
        print(f"{'D BatchNorm layers':<30} "
              f"{s['d_normalization']['BatchNorm']:>12} "
              f"{z['d_normalization']['BatchNorm']:>12}")
        print(f"{'D SpectralNorm layers':<30} "
              f"{s['d_normalization']['SpectralNorm']:>12} "
              f"{z['d_normalization']['SpectralNorm']:>12}")
        print(f"{'Training time':<30} {s['training_time_s']:>11.1f}s "
              f"{z['training_time_s']:>11.1f}s")

    # Save results
    os.makedirs("benchmarks", exist_ok=True)
    for r in results:
        r["d_normalization"] = {
            k: v for k, v in r["d_normalization"].items()
        }
    with open("benchmarks/gan_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to benchmarks/gan_results.json")


if __name__ == "__main__":
    main()
