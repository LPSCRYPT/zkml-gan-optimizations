# Migration Guide

This document explains the repository reorganization and how to update any existing scripts or workflows.

## What Changed (February 2026)

The repository has been reorganized from a flat structure with many top-level scripts to a professional project structure with clear separation of concerns.

### Directory Changes

| Old Location | New Location | Notes |
|--------------|--------------|-------|
| `models/` | `src/models/` | Moved into src package |
| `train_*.py` | `src/training/train_*.py` | All training scripts consolidated |
| `benchmark_*.py` | `src/benchmarks/benchmark_*.py` | Benchmarking scripts |
| `export_onnx.py` | `src/export/export_onnx.py` | Export utilities |
| `download_data.sh` | `scripts/download_data.sh` | Shell scripts moved |
| `runs/` | `experiments/runs/` | All experiment outputs consolidated |
| `checkpoints/` | `experiments/checkpoints/` | Shared checkpoints |
| `outputs/` | `experiments/outputs/` | Exported models |
| `benchmarks/` | `experiments/benchmark_results/` | Benchmark data |
| `papers/` | `docs/papers/` | Documentation |
| `*.md` (docs) | `docs/*.md` | Documentation files |

### New Additions

- **`configs/`** - Configuration files
  - `configs/machines/` - Hardware-specific optimization configs (MPS, A100)
  - `configs/models/` - Model architecture configs (future use)
  - `configs/training/` - Training hyperparameter configs (future use)
- **`src/config_loader.py`** - Utility for loading machine configs
- **`scripts/`** - Shell scripts and automation

## Updating Your Code

### Import Statements

**Old:**
```python
from models.stock import StockClassifier
from models.zk_optimized import ZKOptimizedClassifier
from models.common import get_dataloaders
```

**New:**
```python
from src.models.stock import StockClassifier
from src.models.zk_optimized import ZKOptimizedClassifier
from src.models.common import get_dataloaders
```

### Running Scripts

**Old:**
```bash
python train_stock_gan.py --epochs 100
python benchmark_models.py
bash download_data.sh
```

**New:**
```bash
python src/training/train_stock_gan.py --epochs 100
python src/benchmarks/benchmark_models.py
bash scripts/download_data.sh
```

### Checkpoint Paths

**Old:**
```python
checkpoint_path = 'runs/20260208_143022_zk_gan/checkpoints/generator.pt'
```

**New:**
```python
checkpoint_path = 'experiments/runs/20260208_143022_zk_gan/checkpoints/generator.pt'
```

## Using Machine Configs

The new machine config system allows easy switching between hardware environments:

### Local Apple Silicon (MPS)

```bash
# Automatic detection
python src/training/train_gan.py

# Or explicit
python src/training/train_gan.py --machine-config configs/machines/local_mps.yaml
```

### Cloud A100

```bash
# Set environment variable
export ZKML_MACHINE_CONFIG=configs/machines/a100_cloud.yaml
python src/training/train_gan.py
```

### In Python Code

```python
from src.config_loader import load_machine_config, apply_machine_config, get_dataloader_kwargs

# Load config
config = load_machine_config('configs/machines/local_mps.yaml')

# Apply to PyTorch
device = apply_machine_config(config)

# Get DataLoader settings
loader_kwargs = get_dataloader_kwargs(config)
train_loader = DataLoader(dataset, batch_size=128, **loader_kwargs)
```

## Benefits of New Structure

1. **Cleaner top-level** - Only README, requirements.txt, and major directories visible
2. **Clear organization** - Code in `src/`, data in `experiments/`, docs in `docs/`
3. **Machine-specific optimizations** - Easily swap between MPS and A100 configs
4. **Professional structure** - Follows Python project best practices
5. **Scalability** - Easy to add new model configs, training strategies, etc.

## Quick Reference

### Training Commands

```bash
# Classifiers (50 epochs, ~5-10 min)
python src/training/train_stock_classifier.py --epochs 50
python src/training/train_zk_classifier.py --epochs 50

# GANs - Quick validation (20 epochs, ~1.5 hours MPS)
python src/training/train_zk_gan.py --epochs 20 --quick

# GANs - Full training (200 epochs, ~3.7 hours optimized MPS)
python src/training/train_stock_gan.py --epochs 200
python src/training/train_zk_gan.py --epochs 200

# With machine config
python src/training/train_zk_gan.py --machine-config configs/machines/local_mps.yaml

# Export to ONNX
python src/export/export_onnx.py
```

### Benchmarking

```bash
# Model architecture analysis
python src/benchmarks/benchmark_models.py

# Training speed benchmarks
python src/benchmarks/benchmark_speed.py
```

## Rollback (if needed)

If you need to temporarily access the old structure:

```bash
git log --all --oneline  # Find commit before reorganization
git checkout <commit-hash>
```

However, we recommend updating to the new structure for better maintainability.

## Questions?

- Check `configs/machines/README.md` for machine config details
- Check `docs/TRAINING_SPEED_OPTIMIZATIONS.md` for optimization strategies
- Check `docs/AGENTS.md` for project status and architecture details
