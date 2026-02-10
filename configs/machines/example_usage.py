#!/usr/bin/env python3
"""
Example: How to use machine configs in your training scripts

This demonstrates the three ways to load and apply machine configurations.
"""

import sys
from pathlib import Path

# Add src to path (if running from configs/machines/ directory)
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import torch
from torch.utils.data import DataLoader, TensorDataset
from src.config_loader import (
    load_machine_config,
    apply_machine_config,
    get_dataloader_kwargs,
    compile_model,
    get_training_mode_config
)


def example_1_explicit_config():
    """Example 1: Explicitly specify config file"""
    print("="*70)
    print("EXAMPLE 1: Explicit Config Path")
    print("="*70)

    config = load_machine_config('configs/machines/local_mps.yaml')
    device = apply_machine_config(config)

    print(f"\nDevice: {device}")
    print(f"DataLoader kwargs: {get_dataloader_kwargs(config)}")
    print(f"Training config: {get_training_mode_config(config)}")


def example_2_environment_variable():
    """Example 2: Use environment variable"""
    print("\n" + "="*70)
    print("EXAMPLE 2: Environment Variable")
    print("="*70)
    print("\nSet environment variable first:")
    print("  export ZKML_MACHINE_CONFIG=configs/machines/a100_cloud.yaml")
    print("\nThen load config:")
    print("  config = load_machine_config()  # Will use env var")


def example_3_auto_detect():
    """Example 3: Auto-detect hardware"""
    print("\n" + "="*70)
    print("EXAMPLE 3: Auto-Detect Hardware")
    print("="*70)

    # This will auto-detect based on available hardware
    config = load_machine_config()
    device = apply_machine_config(config)

    print(f"\nAuto-detected device: {device}")


def example_4_full_training_setup():
    """Example 4: Complete training setup with machine config"""
    print("\n" + "="*70)
    print("EXAMPLE 4: Complete Training Setup")
    print("="*70)

    # Load config
    config = load_machine_config('configs/machines/local_mps.yaml')
    device = apply_machine_config(config)

    # Create dummy dataset
    dummy_data = torch.randn(1000, 3, 32, 32)
    dummy_labels = torch.randint(0, 10, (1000,))
    dataset = TensorDataset(dummy_data, dummy_labels)

    # Create DataLoader with machine-optimized settings
    loader_kwargs = get_dataloader_kwargs(config)
    train_loader = DataLoader(
        dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        **loader_kwargs
    )

    print(f"\n✓ DataLoader created with {loader_kwargs['num_workers']} workers")

    # Create and compile model
    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 16, 3, padding=1)
            self.fc = torch.nn.Linear(16 * 32 * 32, 10)

        def forward(self, x):
            x = torch.relu(self.conv(x))
            x = x.flatten(1)
            return self.fc(x)

    model = DummyModel().to(device)
    model = compile_model(model, config)

    print(f"✓ Model created and compiled")

    # Get training mode config
    train_config = get_training_mode_config(config, quick=False)
    print(f"\n✓ Training for {train_config['epochs']} epochs")
    print(f"  - Save images every {train_config['save_images_every']} epochs")
    print(f"  - Log every {train_config['log_every']} steps")

    # Show memory settings
    if 'memory' in config:
        mem = config['memory']
        print(f"\n✓ Memory settings:")
        print(f"  - Empty cache every {mem.get('empty_cache_frequency', 0)} epochs")
        print(f"  - Gradient accumulation: {mem.get('gradient_accumulation_steps', 1)} steps")


def example_5_quick_validation_mode():
    """Example 5: Quick validation mode for architecture testing"""
    print("\n" + "="*70)
    print("EXAMPLE 5: Quick Validation Mode")
    print("="*70)

    config = load_machine_config('configs/machines/local_mps.yaml')

    # Get quick validation config
    quick_config = get_training_mode_config(config, quick=True)
    print(f"\nQuick validation: {quick_config['epochs']} epochs")
    print("Use this for fast architecture testing before full 200-epoch runs")

    # Or enable in YAML file:
    print("\nAlternatively, set in YAML:")
    print("  quick_validation:")
    print("    enabled: true")
    print("    epochs: 20")


def example_6_mixed_precision():
    """Example 6: Using mixed precision training"""
    print("\n" + "="*70)
    print("EXAMPLE 6: Mixed Precision Training")
    print("="*70)

    config = load_machine_config('configs/machines/a100_cloud.yaml')
    device = apply_machine_config(config)

    if config.get('precision', {}).get('enabled', False):
        dtype = config['precision']['dtype']
        print(f"\n✓ Mixed precision enabled: {dtype}")

        # Example usage with autocast
        print("\nUsage in training loop:")
        print(f"  dtype = torch.{dtype}")
        print("  with torch.autocast(device_type='cuda', dtype=dtype):")
        print("      output = model(input)")
        print("      loss = criterion(output, target)")
    else:
        print("\n⚠️  Mixed precision not enabled in this config")


if __name__ == '__main__':
    print("\nMachine Config Usage Examples")
    print("="*70)

    # Run examples
    example_1_explicit_config()
    example_2_environment_variable()
    example_3_auto_detect()
    example_4_full_training_setup()
    example_5_quick_validation_mode()
    example_6_mixed_precision()

    print("\n" + "="*70)
    print("✓ All examples completed!")
    print("="*70)
    print("\nNext steps:")
    print("1. Copy patterns from these examples into your training scripts")
    print("2. Create custom machine configs for your hardware")
    print("3. Run quick validation (20 epochs) before full training")
    print("4. Export to ONNX and check EZKL constraints")
