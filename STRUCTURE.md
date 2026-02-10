# Repository Structure

Complete file tree for the ZKML Optimizations project.

```
zkml_optimizations/
│
├── README.md                      # Main project documentation
├── MIGRATION.md                   # Guide for updating from old structure
├── STRUCTURE.md                   # This file
├── requirements.txt               # Python dependencies
├── .gitignore                     # Git ignore rules
│
├── configs/                       # Configuration files
│   ├── machines/                  # Hardware-specific optimizations
│   │   ├── README.md             # Machine config documentation
│   │   ├── local_mps.yaml        # Apple Silicon (M1/M2/M3/M4) config
│   │   └── a100_cloud.yaml       # NVIDIA A100 cloud config
│   ├── models/                    # Model architecture configs (future)
│   └── training/                  # Training configs (future)
│
├── src/                           # Source code
│   ├── __init__.py
│   ├── config_loader.py          # Machine config loader utility
│   │
│   ├── models/                    # Neural network architectures
│   │   ├── __init__.py
│   │   ├── README.md             # Architecture documentation
│   │   ├── stock.py              # Baseline architectures (BatchNorm, MaxPool)
│   │   ├── zk_optimized.py       # ZK-friendly architectures (SpectralNorm)
│   │   └── common.py             # Shared utilities (dataloaders, metrics)
│   │
│   ├── training/                  # Training scripts
│   │   ├── __init__.py
│   │   ├── train_gan.py          # Main GAN training
│   │   ├── train_classifier.py   # Main classifier training
│   │   ├── train_stock_gan.py    # Stock GAN variant
│   │   ├── train_zk_gan.py       # ZK-optimized GAN variant
│   │   ├── train_stock_classifier.py
│   │   ├── train_zk_classifier.py
│   │   ├── train_minimal_d.py    # Minimal discriminator
│   │   ├── train_hybrid_optimized.py
│   │   ├── utils.py              # Shared training utilities
│   │   └── train_classifier_utils.py
│   │
│   ├── benchmarks/                # Performance benchmarking
│   │   ├── __init__.py
│   │   ├── benchmark_models.py   # Architecture analysis (params, MACs)
│   │   └── benchmark_speed.py    # Training speed benchmarks
│   │
│   └── export/                    # Model export utilities
│       ├── __init__.py
│       └── export_onnx.py        # Export to ONNX for EZKL
│
├── experiments/                   # All training and benchmark outputs
│   ├── runs/                     # Training run outputs (timestamped)
│   │   └── 20260208_143022_zk_gan/
│   │       ├── checkpoints/      # Saved model weights
│   │       │   ├── generator.pt
│   │       │   └── discriminator.pt
│   │       ├── samples/          # Generated images per epoch
│   │       │   ├── epoch010.png
│   │       │   ├── epoch020.png
│   │       │   └── final.png
│   │       └── metrics/          # Logs and results
│   │           ├── config.json
│   │           └── results.json
│   ├── checkpoints/              # Shared/best checkpoints
│   ├── outputs/                  # Exported models (ONNX, etc.)
│   └── benchmark_results/        # Benchmark data
│
├── docs/                          # Documentation
│   ├── AGENTS.md                 # Project status and ground truth data
│   ├── OPTIMIZATION_MATRIX.md    # Comprehensive optimization techniques
│   ├── TRAINING_SPEED_OPTIMIZATIONS.md  # Training speedup strategies
│   ├── ULTRA_MINIMAL_VARIANTS.md # Ultra-minimal architecture variants
│   └── papers/                   # Research papers and writeups
│       ├── README.md
│       ├── zkml-architectures.tex  # LaTeX whitepaper
│       └── ZKML_OPTIMIZATION_RESEARCH_2026.md
│
├── scripts/                       # Shell scripts and automation
│   └── download_data.sh          # Download CIFAR-10 dataset
│
├── data/                          # CIFAR-10 dataset
│   └── cifar-10-batches-py/      # Downloaded data files
│
├── notebooks/                     # Jupyter notebooks for exploration
│
└── zk/                           # EZKL proof pipeline (Phase 2)
    └── README.md                 # ZK proving documentation
```

## Key Design Principles

### 1. Separation of Concerns
- **`src/`** - All source code, organized by function
- **`configs/`** - All configuration, separated by type
- **`experiments/`** - All outputs, timestamped and reproducible
- **`docs/`** - All documentation in one place

### 2. Machine-Agnostic Code
- Training scripts work on any hardware
- Machine-specific optimizations in separate config files
- Easy to add new hardware profiles (H100, TPU, etc.)

### 3. Clean Top Level
- Only essential files visible: README, requirements, MIGRATION
- Everything else organized into semantic directories
- No clutter from training scripts or intermediate files

### 4. Reproducibility
- All runs are timestamped and self-contained
- Configs saved with each run
- Easy to compare experiments

### 5. Scalability
- Easy to add new models (`src/models/`)
- Easy to add new training scripts (`src/training/`)
- Easy to add new machine configs (`configs/machines/`)

## Usage Patterns

### Training a Model
```bash
python src/training/train_zk_gan.py \
    --machine-config configs/machines/local_mps.yaml \
    --epochs 200
```

### Benchmarking
```bash
python src/benchmarks/benchmark_models.py
python src/benchmarks/benchmark_speed.py
```

### Exporting for EZKL
```bash
python src/export/export_onnx.py
```

### Quick Validation (20 epochs)
```bash
python src/training/train_zk_gan.py --epochs 20 --quick
```

## File Naming Conventions

- **Configs**: `lowercase_with_underscores.yaml`
- **Python modules**: `lowercase_with_underscores.py`
- **Documentation**: `UPPERCASE_WITH_UNDERSCORES.md`
- **Run directories**: `YYYYMMDD_HHMMSS_name/`

## Adding New Components

### New Machine Config
1. Copy existing config from `configs/machines/`
2. Modify parameters for your hardware
3. Save as `configs/machines/<hardware_name>.yaml`
4. Update `configs/machines/README.md`

### New Model Architecture
1. Add class to `src/models/zk_optimized.py` or `src/models/stock.py`
2. Create training script in `src/training/`
3. Update documentation in `src/models/README.md`

### New Training Variant
1. Create `src/training/train_<variant>.py`
2. Import from `src.models` and use `src.training.utils`
3. Document in appropriate markdown file

## Notes

- All Python imports use absolute paths from project root
- Machine configs use auto-detection by default
- Training outputs always go to timestamped `experiments/runs/` directories
- Checkpoints can be saved to `experiments/checkpoints/` for sharing
