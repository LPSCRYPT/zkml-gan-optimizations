# ZKML Optimized Models

ZK-friendly neural network architectures for verifiable inference on CIFAR-10, benchmarked against standard (ZK-hostile) baselines.

## What This Is

Zero-knowledge machine learning (ZKML) lets you prove a neural network inference was computed correctly without revealing the model weights or input data. The problem: standard neural network architectures are **terrible** for ZK proving. Operations like BatchNorm, Softmax, and Sigmoid translate into enormously expensive constraint systems that dominate proving time and memory.

This repo implements **ZK-optimized** alternatives to standard architectures — classifiers, generators, and discriminators — that achieve comparable ML accuracy while being 5–20× cheaper to prove in Plonkish ZK-SNARK systems (Halo2/EZKL).

### The Core Insight

> Architecture choices dominate proving cost far more than raw parameter count. A 5K-parameter dense network generates ~2.5M non-linear constraints, while an equivalent 5K-parameter CNN generates ~25K — a **100× difference**. Choosing the right layers matters more than shrinking the model.

## Project Structure

```
zkml_optimizations/
├── configs/                    # Configuration files
│   ├── machines/              # Hardware-specific optimizations (MPS, A100, etc.)
│   ├── models/                # Model architecture configs
│   └── training/              # Training hyperparameter configs
├── src/                       # Source code
│   ├── models/                # Architecture definitions
│   │   ├── stock.py          # Baseline (BatchNorm, MaxPool, etc.)
│   │   ├── zk_optimized.py   # ZK-friendly (SpectralNorm, no BN)
│   │   └── common.py         # CIFAR-10 loader, metrics
│   ├── training/              # Training scripts
│   │   ├── train_gan.py      # Main GAN training
│   │   ├── train_classifier.py
│   │   ├── train_*.py        # Variant-specific trainers
│   │   └── utils.py          # Shared training utilities
│   ├── benchmarks/            # Performance benchmarking
│   │   ├── benchmark_models.py
│   │   └── benchmark_speed.py
│   ├── export/                # Model export utilities
│   │   └── export_onnx.py    # Export to ONNX for EZKL
│   └── config_loader.py       # Machine config loader
├── experiments/               # All training outputs
│   ├── runs/                 # Timestamped training runs
│   │   └── 20260208_143022_zk_gan/
│   │       ├── checkpoints/  # Model weights
│   │       ├── samples/      # Generated images
│   │       └── metrics/      # Logs and results
│   ├── checkpoints/          # Shared checkpoints
│   ├── outputs/              # Exported models
│   └── benchmark_results/    # Benchmark data
├── docs/                      # Documentation
│   ├── papers/               # LaTeX whitepaper
│   ├── AGENTS.md             # Project status
│   ├── OPTIMIZATION_MATRIX.md
│   ├── TRAINING_SPEED_OPTIMIZATIONS.md
│   └── ULTRA_MINIMAL_VARIANTS.md
├── scripts/                   # Shell scripts
│   └── download_data.sh      # Download CIFAR-10
├── data/                      # CIFAR-10 dataset
├── notebooks/                 # Jupyter notebooks
├── zk/                        # EZKL proof pipeline (Phase 2)
└── requirements.txt
```

## Setup

### Prerequisites
- Python 3.10+ (tested on 3.11, 3.12)
- ~2.5 GB free RAM for training
- ~200 MB disk for CIFAR-10 dataset
- macOS (MPS), Linux (CUDA), or CPU — training scripts auto-detect the best available device

### Installation

```bash
git clone <repo-url>
cd zkml_optimizations
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install pyyaml  # For machine configs
bash scripts/download_data.sh
```

If you open a new terminal, re-activate the venv before running anything: `source .venv/bin/activate`

### Verify setup

```bash
# Instant — no training, no GPU needed. Prints parameter counts and ZK metrics.
python src/benchmarks/benchmark_models.py
```

You should see a table comparing all 6 models (stock vs ZK-opt × classifier/generator/discriminator).

## Machine-Specific Optimizations

This repo includes hardware-specific optimization configs for different training environments:

- **`configs/machines/local_mps.yaml`** - Apple Silicon (M1/M2/M3/M4) with Phase 1-2 optimizations
  - 3.75× speedup (14 hours → 3.7 hours for 200 epochs)
  - Parallel data loading + torch.compile

- **`configs/machines/a100_cloud.yaml`** - NVIDIA A100 with full optimizations
  - 6-10× speedup vs unoptimized MPS (~20 minutes for 200 epochs)
  - Data loading + compile + mixed precision + CUDA optimizations

### Using Machine Configs

```bash
# Option 1: Explicit config
python src/training/train_gan.py --machine-config configs/machines/local_mps.yaml

# Option 2: Environment variable
export ZKML_MACHINE_CONFIG=configs/machines/a100_cloud.yaml
python src/training/train_gan.py

# Option 3: Auto-detect (uses local_mps on Apple Silicon, a100_cloud on CUDA)
python src/training/train_gan.py
```

See `configs/machines/README.md` for more details on creating custom configs.

## Training

Each model has its own training script. All print live progress bars and save checkpoints + results automatically.

### Classifiers

```bash
python src/training/train_stock_classifier.py --epochs 50
python src/training/train_zk_classifier.py --epochs 50
```

- **Time:** ~5–10 min each on MPS/CUDA, ~15–30 min CPU
- **Run output:** `experiments/runs/<timestamp>_<name>/` containing `checkpoints/best.pt`, `checkpoints/final.pt`, `metrics/results.json`
- **What to expect:** Stock ~88–91% test accuracy, ZK-opt ~83–87%.

### GANs

```bash
# Quick validation (20 epochs, ~1.5 hours on MPS, ~3 min on A100)
python src/training/train_zk_gan.py --epochs 20 --quick

# Full training (200 epochs)
python src/training/train_stock_gan.py --epochs 200
python src/training/train_zk_gan.py --epochs 200
```

- **Time (unoptimized MPS):** ~14 hours for 200 epochs
- **Time (optimized MPS):** ~3.7 hours for 200 epochs (with machine config)
- **Time (A100):** ~20 minutes for 200 epochs (with machine config)
- **Run output:** `experiments/runs/<timestamp>_<name>/` containing `checkpoints/generator.pt`, `checkpoints/discriminator.pt`, `samples/epoch*.png`, `metrics/results.json`
- **What to expect:** ZK-opt should train more stably thanks to spectral normalization.

**Recommended workflow for new architectures:**
1. Run quick validation (20 epochs) to verify training works
2. Export to ONNX and compile with EZKL to measure actual constraint counts
3. Only proceed with full 200-epoch training if constraints are within budget

### CLI options

All scripts accept:
```
--epochs N          Number of training epochs
--batch-size N      Batch size (default: 128)
--data-dir PATH     Path to data/ directory (default: data)
--lr FLOAT          Learning rate (classifiers, default: 1e-3)
--lr-g / --lr-d     Generator/discriminator learning rates (GANs, default: 2e-4)
--latent-dim N      GAN latent vector size (default: 128)
```

### Export to ONNX

After training, export the ZK-optimized models for EZKL proving:

```bash
python src/export/export_onnx.py
```

This strips spectral norm parametrizations (baking normalized weights into the model) and exports to ONNX opset 13. Output files go to `experiments/outputs/*.onnx`.

### Troubleshooting

| Problem | Fix |
|---------|-----|
| `FileNotFoundError: CIFAR-10 not found` | Run `bash scripts/download_data.sh` first |
| `ModuleNotFoundError: No module named 'models'` | Update imports: `from src.models import ...` |
| Training is slow | Use machine configs: `--machine-config configs/machines/local_mps.yaml` |
| Training is VERY slow | Check device printout at start — should say `mps` or `cuda`, not `cpu` |
| MPS errors on older macOS | Add `--device cpu` or set `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0` |
| Out of memory | Reduce batch size in machine config or use `--batch-size 64` |


## Architecture Comparison

### Why Standard Architectures Are ZK-Hostile

| Operation | Why It's Expensive in ZK | Our Replacement |
|-----------|-------------------------|-----------------|
| **BatchNorm** | Division by σ requires multiplicative inverse in 𝔽ₚ. EZKL docs warn of "higher quantization error." | **Spectral Normalization** — applied at training only. Zero cost at inference, zero ZK overhead. |
| **MaxPool** | Requires comparison trees (if/else branching). | **Stride-2 convolution** — pure multiply-accumulate. |
| **Flatten → Dense** | Creates massive weight matrices that scale quadratically with image resolution. | **Global Average Pooling → small Linear** — resolution-independent. |
| **ConvTranspose** | Overlapping output regions create redundant constraints. | **Nearest-neighbor upsample + Conv** — upsample is free (index copy). |
| **Sigmoid / Softmax** | Exponentiation + division. Most expensive single operations in ZK. | **ReLU** (hidden layers), raw logits at output. Tanh only at generator output. |

### Parameter Counts (32×32 CIFAR-10)

| Component | Stock | ZK-Optimized | Reduction |
|-----------|-------|-------------|-----------|
| Classifier | ~180K | ~18K | **10×** |
| Generator | ~520K | ~55K | **9.5×** |
| Discriminator | ~280K | ~25K | **11×** |
| **GAN (G+D)** | **~800K** | **~80K** | **10×** |

### Design Principles

1. **P1: Eliminate runtime normalization.** Spectral norm at train time → baked into weights at inference.
2. **P2: ReLU only.** Single smooth nonlinearity (Tanh) only at generator output.
3. **P3: Convolutions over dense layers.** Weight sharing → fewer unique multiplications.
4. **P4: Global average pooling.** Eliminates the flatten→dense layer that dominates proving cost.
5. **P5: Narrow channels.** SpectralNorm stabilizes training at half the channel width BatchNorm needs.

## Phases

### Phase 1: Pure ML (current)
Train and compare stock vs ZK-optimized models on standard ML metrics:
- Classification accuracy on CIFAR-10 test set
- GAN sample quality (visual + loss curves)
- Parameter counts, MACs, nonlinear activation counts
- Training stability comparison

### Phase 2: ZK Proving
Export to ONNX → compile through EZKL → benchmark proving:
- Constraint count and logrows
- Proving key size
- Proof generation time (CPU and GPU)
- Verification time
- Proof composition (GAN → Classifier chain with KZG commitment linking)

## Key References

- Miyato et al., "Spectral Normalization for GANs" (ICLR 2018) — SN on discriminator equals/beats BatchNorm
- Kurach et al., "A Large-Scale Study on Regularization and Normalization in GANs" (ICML 2019) — SN "consistently improves sample quality"; BN in discriminator "hurts performance"
- Liu et al., "zkCNN" (ACM CCS 2021) — linear-time sumcheck for convolutions
- Maheri et al., "TeleSparse" (PETS 2025) — 67% memory / 46% proving time reduction via sparsification + neural teleportation under Halo2
- EZKL documentation — BatchNorm produces "higher quantization error"

## Dataset

CIFAR-10: 60,000 32×32 RGB images across 10 classes.
- Download: `bash download_data.sh` (fetches from https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz)
- Loaded directly from the Python pickle format (no torchvision dependency for data loading)
- Normalized to [-1, 1] for both classifier and GAN training
