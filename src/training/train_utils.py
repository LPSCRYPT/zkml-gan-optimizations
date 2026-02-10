"""
Shared GAN training loop and utilities.
Supports both conditional (DCGAN-style) and unconditional (SNGAN-style) GANs.
Supports BCE loss and hinge loss.
"""
import os
import time
import json
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from models.common import count_parameters, count_normalization_ops


def make_run_dir(name: str, base: str = "runs") -> str:
    """Create a timestamped run directory: runs/<YYYYMMDD_HHMMSS>_<n>/
    Returns the path. Subdirs: checkpoints/, samples/, metrics/
    """
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"{ts}_{name}"
    run_dir = os.path.join(base, run_id)
    for sub in ("checkpoints", "samples", "metrics"):
        os.makedirs(os.path.join(run_dir, sub), exist_ok=True)
    return run_dir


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


def get_device():
    """Select best available device, with MPS fallback for spectral norm."""
    if torch.backends.mps.is_available():
        os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ─── Loss functions ──────────────────────────────────────────────────────────

def d_loss_hinge(d_real, d_fake):
    """Hinge loss for discriminator (SNGAN standard)."""
    return torch.relu(1.0 - d_real).mean() + torch.relu(1.0 + d_fake).mean()


def g_loss_hinge(d_fake):
    """Hinge loss for generator (SNGAN standard)."""
    return -d_fake.mean()


# ─── Main training loop ─────────────────────────────────────────────────────

def train_gan(gen, disc, name, train_loader, epochs, latent_dim,
              lr_g, lr_d, device, run_dir=None,
              loss_type="hinge", conditional=False, n_dis=5,
              beta1=0.0, beta2=0.9):
    """Train a GAN with configurable loss and conditioning.

    Args:
        loss_type: "hinge" (SNGAN default) or "bce" (DCGAN default)
        conditional: if True, models receive labels (G(z, y), D(x, y))
        n_dis: discriminator updates per generator update (SNGAN uses 5)
        beta1, beta2: Adam betas (SNGAN uses 0.0, 0.9; DCGAN uses 0.5, 0.999)
    """
    if run_dir is None:
        run_dir = make_run_dir(name)

    ckpt_dir = os.path.join(run_dir, "checkpoints")
    sample_dir = os.path.join(run_dir, "samples")
    metrics_dir = os.path.join(run_dir, "metrics")

    print(f"\n{'='*60}")
    print(f"Training GAN: {name}")
    print(f"Run directory: {run_dir}")
    print(f"{'='*60}")

    g_params = count_parameters(gen)
    d_params = count_parameters(disc)
    d_norms = count_normalization_ops(disc)

    print(f"  Generator params:     {g_params:,}")
    print(f"  Discriminator params: {d_params:,}")
    print(f"  Total params:         {g_params + d_params:,}")
    print(f"  Disc normalization:   {d_norms}")
    print(f"  Loss: {loss_type} | Conditional: {conditional} | n_dis: {n_dis}")
    print(f"  Adam betas: ({beta1}, {beta2})")
    print()

    # Save run config
    config = {
        "name": name, "epochs": epochs, "latent_dim": latent_dim,
        "lr_g": lr_g, "lr_d": lr_d, "device": str(device),
        "g_params": g_params, "d_params": d_params,
        "loss_type": loss_type, "conditional": conditional,
        "n_dis": n_dis, "beta1": beta1, "beta2": beta2,
        "d_normalization": {k: v for k, v in d_norms.items()},
    }
    with open(os.path.join(metrics_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    gen = gen.to(device)
    disc = disc.to(device)

    # Compile models for speed (PyTorch 2.0+)
    # On MPS, use default mode instead of reduce-overhead to avoid inductor issues
    use_compile = hasattr(torch, 'compile')
    if use_compile:
        compile_mode = 'default' if device.type == 'mps' else 'reduce-overhead'
        print(f"  Compiling models with torch.compile mode='{compile_mode}' (first epoch will be slow)...")
        try:
            gen = torch.compile(gen, mode=compile_mode)
            disc = torch.compile(disc, mode=compile_mode)
            print("  ✓ Compilation successful")
        except Exception as e:
            print(f"  ✗ Compilation failed: {e}")
            print("  Falling back to eager mode")
            use_compile = False

    opt_g = optim.Adam(gen.parameters(), lr=lr_g, betas=(beta1, beta2))
    opt_d = optim.Adam(disc.parameters(), lr=lr_d, betas=(beta1, beta2))

    # BCE setup (only for DCGAN)
    criterion = None
    if loss_type == "bce":
        criterion = nn.BCEWithLogitsLoss()

    # Fixed noise for visual tracking
    n_vis = 64
    fixed_z = torch.randn(n_vis, latent_dim, device=device)
    fixed_labels = None
    if conditional:
        fixed_labels = torch.arange(10, device=device).repeat(n_vis // 10 + 1)[:n_vis]

    history = {"d_loss": [], "g_loss": [], "d_real": [], "d_fake": []}

    t_start = time.time()
    global_step = 0

    for epoch in range(1, epochs + 1):
        gen.train()
        disc.train()
        epoch_d_loss = 0.0
        epoch_g_loss = 0.0
        epoch_d_real = 0.0
        epoch_d_fake = 0.0
        n_g_updates = 0

        pbar = tqdm(train_loader, desc=f"  Epoch {epoch}/{epochs}", leave=False)
        for real_images, real_labels in pbar:
            batch_size = real_images.size(0)
            real_images = real_images.to(device)
            real_labels = real_labels.to(device)

            # ── Train Discriminator ──────────────────────────────────
            opt_d.zero_grad()

            # Real
            if conditional:
                d_real_out = disc(real_images, real_labels)
            else:
                d_real_out = disc(real_images)

            # Fake
            z = torch.randn(batch_size, latent_dim, device=device)
            if conditional:
                fake_labels = torch.randint(0, 10, (batch_size,), device=device)
                fake_images = gen(z, fake_labels).detach()
                d_fake_out = disc(fake_images, fake_labels)
            else:
                fake_images = gen(z).detach()
                d_fake_out = disc(fake_images)

            # D loss
            if loss_type == "hinge":
                d_loss = d_loss_hinge(d_real_out, d_fake_out)
            else:  # bce
                real_target = torch.ones(batch_size, 1, device=device)
                fake_target = torch.zeros(batch_size, 1, device=device)
                d_loss = criterion(d_real_out, real_target) + criterion(d_fake_out, fake_target)

            d_loss.backward()
            opt_d.step()

            d_real_mean = d_real_out.mean().item()
            d_fake_mean = d_fake_out.mean().item()

            epoch_d_loss += d_loss.item()

            global_step += 1

            # ── Train Generator (every n_dis steps) ─────────────────
            if global_step % n_dis == 0:
                opt_g.zero_grad()
                z = torch.randn(batch_size, latent_dim, device=device)
                if conditional:
                    fake_labels = torch.randint(0, 10, (batch_size,), device=device)
                    fake_images = gen(z, fake_labels)
                    d_fake_for_g = disc(fake_images, fake_labels)
                else:
                    fake_images = gen(z)
                    d_fake_for_g = disc(fake_images)

                if loss_type == "hinge":
                    g_loss = g_loss_hinge(d_fake_for_g)
                else:  # bce
                    real_target = torch.ones(batch_size, 1, device=device)
                    g_loss = criterion(d_fake_for_g, real_target)

                g_loss.backward()
                opt_g.step()

                epoch_g_loss += g_loss.item()
                n_g_updates += 1

            epoch_d_real += d_real_mean
            epoch_d_fake += d_fake_mean

            pbar.set_postfix(
                D=f"{d_loss.item():.3f}",
                G=f"{g_loss.item() if n_g_updates > 0 else 0:.3f}",
                Dr=f"{d_real_mean:.2f}",
                Df=f"{d_fake_mean:.2f}"
            )

        # Epoch averages
        n_batches = len(train_loader)
        epoch_d_loss /= n_batches
        epoch_g_loss /= max(n_g_updates, 1)
        epoch_d_real /= n_batches
        epoch_d_fake /= n_batches

        history["d_loss"].append(epoch_d_loss)
        history["g_loss"].append(epoch_g_loss)
        history["d_real"].append(epoch_d_real)
        history["d_fake"].append(epoch_d_fake)

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{epochs} | "
                  f"D_loss {epoch_d_loss:.4f} | G_loss {epoch_g_loss:.4f} | "
                  f"D(real) {epoch_d_real:.2f} | D(fake) {epoch_d_fake:.2f}")

            gen.eval()
            with torch.no_grad():
                if conditional:
                    samples = gen(fixed_z, fixed_labels)
                else:
                    samples = gen(fixed_z)
            save_image_grid(samples, os.path.join(sample_dir, f"epoch{epoch:03d}.png"))

    t_elapsed = time.time() - t_start

    # Save final models
    torch.save(gen.state_dict(), os.path.join(ckpt_dir, "generator.pt"))
    torch.save(disc.state_dict(), os.path.join(ckpt_dir, "discriminator.pt"))

    gen.eval()
    with torch.no_grad():
        if conditional:
            final_samples = gen(fixed_z, fixed_labels)
        else:
            final_samples = gen(fixed_z)
    save_image_grid(final_samples, os.path.join(sample_dir, "final.png"))

    print(f"\n  Training time: {t_elapsed:.1f}s ({t_elapsed/epochs:.1f}s/epoch)")
    print(f"  Run saved to: {run_dir}")

    result = {
        "name": name,
        "run_dir": run_dir,
        "g_params": g_params,
        "d_params": d_params,
        "total_params": g_params + d_params,
        "d_normalization": {k: v for k, v in count_normalization_ops(disc).items()},
        "training_time_s": t_elapsed,
        "history": history,
    }

    with open(os.path.join(metrics_dir, "results.json"), "w") as f:
        json.dump(result, f, indent=2, default=str)

    return result
