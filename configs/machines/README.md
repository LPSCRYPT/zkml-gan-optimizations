# Machine-Specific Optimization Configurations

This directory contains hardware-specific optimization configurations for different training environments.

## Available Configurations

### `local_mps.yaml` - Apple Silicon (MPS)
- **Hardware**: MacBook Pro / iMac with Apple Silicon (M1/M2/M3/M4)
- **Optimizations**: Phase 1-2 (parallel data loading + torch.compile)
- **Expected speedup**: 3.75× (14 hours → 3.7 hours for 200 epochs)
- **Limitations**: No mixed precision (limited MPS support)

### `a100_cloud.yaml` - NVIDIA A100 GPU
- **Hardware**: Cloud GPU (AWS, GCP, Lambda Labs, etc.)
- **Optimizations**: All phases (data loading + compile + mixed precision + CUDA)
- **Expected speedup**: 6-10× vs unoptimized MPS (~20 minutes for 200 epochs)
- **Features**: BFloat16, TF32, channels_last, fused optimizers

## Usage

### Option 1: Command-line flag
```bash
python src/training/train_gan.py --machine-config configs/machines/local_mps.yaml
```

### Option 2: Environment variable
```bash
export ZKML_MACHINE_CONFIG=configs/machines/a100_cloud.yaml
python src/training/train_gan.py
```

### Option 3: In Python code
```python
import yaml
from pathlib import Path

# Load machine config
config_path = Path("configs/machines/local_mps.yaml")
with open(config_path) as f:
    machine_config = yaml.safe_load(f)

# Apply settings
device = machine_config['machine']['device']
num_workers = machine_config['dataloader']['num_workers']
# ... etc
```

## Quick Validation Mode

For testing new architectures before committing to full training:

```bash
# Edit config file and set:
quick_validation:
  enabled: true
  epochs: 20

# Then run training - it will do a 20-epoch test (~1.5 hours on MPS, ~3 minutes on A100)
```

## Expected Performance

| Hardware | Unoptimized | With Optimizations | Training Time (200 epochs) |
|----------|-------------|-------------------|---------------------------|
| MPS (M2) | Baseline | Phase 1-2 (3.75×) | 14 hrs → 3.7 hrs |
| A100 | ~2 hours raw | All phases (6-10×) | ~20 minutes |

## Adding New Configurations

To add support for another machine (e.g., H100, TPU, V100):

1. Copy an existing config as template
2. Adjust parameters for the hardware
3. Update device/backend settings
4. Add entry to this README

## Notes

- **MPS**: Apple Silicon support is improving, but some features (like full mixed precision) aren't yet available
- **A100**: Take advantage of BFloat16 and TF32 for best performance
- **Spot instances**: Enable `cost.save_spot_checkpoints: true` for A100 cloud to survive interruptions
- **Validation first**: Always run 20-epoch quick validation before full training to verify constraint budgets
