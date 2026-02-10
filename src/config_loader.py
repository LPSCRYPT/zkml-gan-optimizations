"""
Machine configuration loader for hardware-specific optimizations
"""

import yaml
import os
from pathlib import Path
from typing import Dict, Any, Optional
import torch


def load_machine_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load machine-specific configuration from YAML file.

    Priority:
    1. Explicitly provided config_path
    2. ZKML_MACHINE_CONFIG environment variable
    3. Auto-detect based on available hardware

    Args:
        config_path: Optional path to config file

    Returns:
        Dictionary with machine configuration
    """
    # Priority 1: Explicit path
    if config_path:
        config_file = Path(config_path)
        if not config_file.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")

    # Priority 2: Environment variable
    elif 'ZKML_MACHINE_CONFIG' in os.environ:
        config_file = Path(os.environ['ZKML_MACHINE_CONFIG'])
        if not config_file.exists():
            raise FileNotFoundError(f"Config file not found: {config_file}")

    # Priority 3: Auto-detect
    else:
        config_dir = Path(__file__).parent.parent / 'configs' / 'machines'

        if torch.cuda.is_available():
            # Check GPU name
            gpu_name = torch.cuda.get_device_name(0).lower()
            if 'a100' in gpu_name:
                config_file = config_dir / 'a100_cloud.yaml'
            else:
                # Default CUDA config
                config_file = config_dir / 'a100_cloud.yaml'
                print(f"⚠️  Detected CUDA GPU: {gpu_name}")
                print(f"   Using A100 config as default. Create custom config if needed.")

        elif torch.backends.mps.is_available():
            config_file = config_dir / 'local_mps.yaml'

        else:
            raise RuntimeError(
                "No GPU detected. Please specify a machine config explicitly:\n"
                "  --machine-config configs/machines/local_mps.yaml\n"
                "Or set environment variable:\n"
                "  export ZKML_MACHINE_CONFIG=configs/machines/local_mps.yaml"
            )

    # Load YAML
    with open(config_file) as f:
        config = yaml.safe_load(f)

    print(f"✓ Loaded machine config: {config_file.name}")
    print(f"  Device: {config['machine']['device']}")
    print(f"  Description: {config['machine']['description']}")

    return config


def apply_machine_config(config: Dict[str, Any]) -> torch.device:
    """
    Apply machine configuration settings to PyTorch.

    Args:
        config: Machine configuration dictionary

    Returns:
        torch.device object
    """
    machine_cfg = config['machine']
    device_name = machine_cfg['device']

    # Set device
    device = torch.device(device_name)

    # Apply CUDA-specific settings
    if device_name == 'cuda' and 'cuda' in config:
        cuda_cfg = config['cuda']

        torch.backends.cudnn.benchmark = cuda_cfg.get('benchmark', True)
        torch.backends.cudnn.deterministic = cuda_cfg.get('deterministic', False)
        torch.backends.cuda.matmul.allow_tf32 = cuda_cfg.get('allow_tf32', True)
        torch.backends.cudnn.allow_tf32 = cuda_cfg.get('allow_tf32', True)

        print(f"  ✓ CUDA optimizations enabled")
        print(f"    - cuDNN benchmark: {cuda_cfg.get('benchmark', True)}")
        print(f"    - TF32: {cuda_cfg.get('allow_tf32', True)}")

    # Apply compilation settings
    if config.get('compilation', {}).get('enabled', False):
        compile_cfg = config['compilation']
        print(f"  ✓ Torch compile enabled (mode: {compile_cfg.get('mode', 'default')})")

    # Apply precision settings
    if config.get('precision', {}).get('enabled', False):
        precision_cfg = config['precision']
        dtype = precision_cfg.get('dtype', 'float32')
        print(f"  ✓ Mixed precision enabled (dtype: {dtype})")

    return device


def get_dataloader_kwargs(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract DataLoader kwargs from machine config.

    Args:
        config: Machine configuration dictionary

    Returns:
        Dictionary of kwargs for torch.utils.data.DataLoader
    """
    dl_cfg = config.get('dataloader', {})

    return {
        'num_workers': dl_cfg.get('num_workers', 4),
        'pin_memory': dl_cfg.get('pin_memory', True),
        'persistent_workers': dl_cfg.get('persistent_workers', True) if dl_cfg.get('num_workers', 0) > 0 else False,
        'prefetch_factor': dl_cfg.get('prefetch_factor', 2) if dl_cfg.get('num_workers', 0) > 0 else None,
        'drop_last': dl_cfg.get('drop_last', True),
    }


def compile_model(model, config: Dict[str, Any]):
    """
    Optionally compile model with torch.compile based on config.

    Args:
        model: PyTorch model
        config: Machine configuration dictionary

    Returns:
        Compiled model (or original if compilation disabled)
    """
    compile_cfg = config.get('compilation', {})

    if not compile_cfg.get('enabled', False):
        return model

    if not hasattr(torch, 'compile'):
        print("⚠️  torch.compile not available in this PyTorch version")
        return model

    mode = compile_cfg.get('mode', 'default')
    fullgraph = compile_cfg.get('fullgraph', False)
    dynamic = compile_cfg.get('dynamic', False)

    print(f"  Compiling model (mode={mode})...")
    compiled = torch.compile(
        model,
        mode=mode,
        fullgraph=fullgraph,
        dynamic=dynamic
    )

    return compiled


def get_training_mode_config(config: Dict[str, Any], quick: bool = False) -> Dict[str, Any]:
    """
    Get training mode configuration (quick validation vs full training).

    Args:
        config: Machine configuration dictionary
        quick: Whether to use quick validation mode

    Returns:
        Training configuration dictionary
    """
    if quick or config.get('quick_validation', {}).get('enabled', False):
        mode_cfg = config.get('quick_validation', {})
        print("  Training mode: Quick Validation (20 epochs)")
    else:
        mode_cfg = config.get('full_training', {})
        print("  Training mode: Full Training")

    return {
        'epochs': mode_cfg.get('epochs', 200),
        'save_images_every': mode_cfg.get('save_images_every', 20),
        'log_every': mode_cfg.get('log_every', 100),
    }


# Example usage
if __name__ == '__main__':
    # Auto-detect
    config = load_machine_config()
    device = apply_machine_config(config)

    print(f"\nDevice: {device}")
    print(f"DataLoader config: {get_dataloader_kwargs(config)}")
    print(f"Training config: {get_training_mode_config(config)}")
