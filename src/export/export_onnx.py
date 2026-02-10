"""
Export trained models to ONNX format for EZKL proving.

Usage:
    python export_onnx.py [--checkpoint-dir checkpoints] [--output-dir outputs]
"""
import argparse
import os

import torch
import torch.nn as nn

from models.zk_optimized import (
    ZKClassifier, ZKGenerator, ZKDiscriminator, strip_spectral_norm
)


def export_classifier(checkpoint_path: str, output_path: str):
    """Export ZK classifier to ONNX."""
    model = ZKClassifier(num_classes=10)
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True))
    model = strip_spectral_norm(model)
    model.eval()

    dummy = torch.randn(1, 3, 32, 32)
    torch.onnx.export(
        model, dummy, output_path,
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes=None,  # Fixed batch size for EZKL
        opset_version=13,
        do_constant_folding=True,
    )
    size_kb = os.path.getsize(output_path) / 1024
    print(f"  Exported classifier: {output_path} ({size_kb:.1f} KB)")


def export_generator(checkpoint_path: str, output_path: str,
                     latent_dim: int = 128):
    """Export ZK generator to ONNX.
    The generator takes (z, label) as input. For ONNX, we flatten this:
    input is [latent_dim + 1] where the last element is the integer label.
    """
    model = ZKGenerator(latent_dim=latent_dim, num_classes=10)
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True))
    model = strip_spectral_norm(model)
    model.eval()

    # Wrapper to take single flat input
    class GenExport(nn.Module):
        def __init__(self, gen, latent_dim):
            super().__init__()
            self.gen = gen
            self.latent_dim = latent_dim

        def forward(self, x):
            z = x[:, :self.latent_dim]
            label = x[:, self.latent_dim].long()
            return self.gen(z, label)

    wrapper = GenExport(model, latent_dim)
    dummy = torch.randn(1, latent_dim + 1)
    torch.onnx.export(
        wrapper, dummy, output_path,
        input_names=["z_and_label"],
        output_names=["image"],
        dynamic_axes=None,
        opset_version=13,
        do_constant_folding=True,
    )
    size_kb = os.path.getsize(output_path) / 1024
    print(f"  Exported generator: {output_path} ({size_kb:.1f} KB)")


def export_discriminator(checkpoint_path: str, output_path: str):
    """Export ZK discriminator to ONNX.
    Input: [3072 + 1] flattened image pixels + integer class label.
    """
    model = ZKDiscriminator(num_classes=10)
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True))
    model = strip_spectral_norm(model)
    model.eval()

    class DiscExport(nn.Module):
        def __init__(self, disc):
            super().__init__()
            self.disc = disc

        def forward(self, x):
            img = x[:, :3072].view(-1, 3, 32, 32)
            label = x[:, 3072].long()
            return self.disc(img, label)

    wrapper = DiscExport(model)
    dummy = torch.randn(1, 3072 + 1)
    torch.onnx.export(
        wrapper, dummy, output_path,
        input_names=["image_and_label"],
        output_names=["score"],
        dynamic_axes=None,
        opset_version=13,
        do_constant_folding=True,
    )
    size_kb = os.path.getsize(output_path) / 1024
    print(f"  Exported discriminator: {output_path} ({size_kb:.1f} KB)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("Exporting ZK-optimized models to ONNX...")
    print("(Spectral norm parametrizations are stripped — weights are baked in)\n")

    # Classifier
    cls_ckpt = os.path.join(args.checkpoint_dir, "zk_classifier.pt")
    if os.path.exists(cls_ckpt):
        export_classifier(cls_ckpt, os.path.join(args.output_dir, "zk_classifier.onnx"))
    else:
        print(f"  [skip] Classifier checkpoint not found: {cls_ckpt}")

    # Generator
    gen_ckpt = os.path.join(args.checkpoint_dir, "zk_gan_gen.pt")
    if os.path.exists(gen_ckpt):
        export_generator(gen_ckpt, os.path.join(args.output_dir, "zk_generator.onnx"))
    else:
        print(f"  [skip] Generator checkpoint not found: {gen_ckpt}")

    # Discriminator
    disc_ckpt = os.path.join(args.checkpoint_dir, "zk_gan_disc.pt")
    if os.path.exists(disc_ckpt):
        export_discriminator(disc_ckpt, os.path.join(args.output_dir, "zk_discriminator.onnx"))
    else:
        print(f"  [skip] Discriminator checkpoint not found: {disc_ckpt}")

    print("\nDone. ONNX models ready for EZKL compilation (Phase 2).")


if __name__ == "__main__":
    main()
