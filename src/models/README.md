# Model Architectures

This directory contains the neural network definitions for both **stock** (baseline) and **ZK-optimized** architectures.

## Files

| File | Contents |
|------|----------|
| `stock.py` | Standard architectures using BatchNorm, MaxPool, ConvTranspose — the operations that are expensive in ZK circuits |
| `zk_optimized.py` | ZK-friendly replacements: SpectralNorm, stride-2 conv, GlobalAvgPool, nearest-neighbor upsample |
| `common.py` | CIFAR-10 data loading, parameter counting, MAC estimation, normalization layer census, nonlinear activation counting |

## Architecture Details

### Stock Classifier (`StockClassifier`)
```
Conv2d(3→32, k=3) → BN → ReLU → MaxPool(2)
Conv2d(32→64, k=3) → BN → ReLU → MaxPool(2)
Conv2d(64→128, k=3) → BN → ReLU → MaxPool(2)
Conv2d(128→256, k=3) → BN → ReLU → MaxPool(2)
Flatten(256×2×2=1024) → Linear(1024→256) → ReLU → Dropout → Linear(256→10)
```
~180K params. 4 BatchNorm layers. MaxPool comparisons. Large final dense layer.

### ZK Classifier (`ZKClassifier`)
```
Conv2d(3→16, k=3, stride=2, SN) → ReLU
Conv2d(16→32, k=3, stride=2, SN) → ReLU
Conv2d(32→64, k=3, stride=2, SN) → ReLU
Conv2d(64→128, k=3, stride=2, SN) → ReLU
GlobalAvgPool → Linear(128→10)
```
~18K params. 0 BatchNorm layers. 0 MaxPool. Final linear is 128→10 = 1,290 params regardless of input resolution. Spectral normalization is stripped at export time (weights are pre-normalized).

**Why this works:** SpectralNorm constrains the Lipschitz constant of each layer, providing the same training stabilization as BatchNorm without any runtime computation. At inference, the normalized weights are static constants — zero constraint overhead.

### Stock Generator (`StockGenerator`)
```
[z ‖ class_embed] → Linear → BN1d → ReLU → Reshape(256, 4, 4)
ConvTranspose2d(256→128, k=4, s=2) → BN2d → ReLU    (4→8)
ConvTranspose2d(128→64, k=4, s=2) → BN2d → ReLU     (8→16)
ConvTranspose2d(64→3, k=4, s=2) → Tanh               (16→32)
```
~520K params. 3 BatchNorm layers. Transposed convolutions with overlapping outputs.

### ZK Generator (`ZKGenerator`)
```
[z ‖ class_embed] → Linear(SN) → ReLU → Reshape(128, 4, 4)
Upsample(nearest, 2×) → Conv2d(128→64, k=3, SN) → ReLU    (4→8)
Upsample(nearest, 2×) → Conv2d(64→32, k=3, SN) → ReLU     (8→16)
Upsample(nearest, 2×) → Conv2d(32→32, k=3, SN) → ReLU     (16→32)
Conv2d(32→3, k=3, SN) → Tanh
```
~55K params. 0 BatchNorm layers. Nearest-neighbor upsample is free in ZK (index duplication). Half channel widths.

### Discriminators

Same pattern: stock uses BN + LeakyReLU + flatten→dense, ZK-optimized uses SN + ReLU + GlobalAvgPool. Stock ~280K params, ZK-opt ~25K params.

## ZK Metrics Tracked

`common.py` provides functions to measure what matters for proving cost:

- **`count_parameters()`** — total trainable params (rough size proxy)
- **`estimate_mac_count()`** — multiply-accumulate operations (linear constraint proxy)
- **`count_nonlinear_activations()`** — total activation elements through ReLU/Sigmoid/Tanh (lookup table cost proxy, dominant factor in Plonkish circuits)
- **`count_normalization_ops()`** — census of BatchNorm vs SpectralNorm layers (BN = expensive division; SN = free at inference)

## Spectral Norm and ONNX Export

SpectralNorm is implemented as a PyTorch parametrization (weight wrapper). Before ONNX export, `strip_spectral_norm()` removes the wrapper and bakes the normalized weights into the model. The exported ONNX model contains plain Conv2d/Linear layers with pre-normalized weight tensors — no normalization computation to prove.
