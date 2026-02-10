# ZK Proving Pipeline

**Phase 2** — not yet implemented. This directory will contain the EZKL compilation and proving pipeline.

## Planned Contents

```
zk/
├── compile.py              # ONNX → EZKL circuit compilation
├── prove.py                # Witness generation + proof generation
├── verify.py               # Proof verification
├── proof_chain.py          # GAN→Classifier composite proof with KZG linking
├── benchmark_zk.py         # Measure: logrows, constraint count, PK size, prove/verify time
└── configs/                # EZKL settings per model
```

## Pipeline

1. **Export** (Phase 1, already done): `python export_onnx.py` produces ONNX models in `outputs/`
2. **Calibrate**: Generate EZKL settings with quantization calibration
3. **Compile**: ONNX → compiled EZKL circuit (`.ezkl` file)
4. **Setup**: Generate proving key (PK) and verification key (VK) from structured reference string (SRS)
5. **Prove**: Given a witness (model weights + input), generate a ZK proof
6. **Verify**: Check the proof against the VK

## What We Expect to See

Based on the architecture analysis (see whitepaper), the ZK-optimized models should show:

| Metric | Stock (projected) | ZK-Optimized (projected) |
|--------|-------------------|--------------------------|
| Classifier logrows | ~20–22 | ~14–16 |
| Classifier PK size | ~40–80 GB | ~2–8 GB |
| Classifier prove time (CPU) | ~30–180 min | ~1–5 min |
| GAN logrows | ~24 | ~18–20 |

The logrows parameter determines circuit size exponentially — each increment doubles memory and proving time. Reducing logrows by 4–6 (which the architecture optimizations should achieve) means 16–64× smaller circuits.

## Prerequisites

- EZKL binary: https://github.com/zkonduit/ezkl/releases
- Or Python bindings: `pip install ezkl`
- Significant RAM (16+ GB for ZK-optimized models, 150+ GB for stock models)

## Key Concept: Proof Composition

For the GAN→Classifier proof chain:
1. Generator proof: "I generated image X from latent Z using committed weights W_G"
2. Classifier proof: "Image X classifies as class Y using committed weights W_D"
3. The intermediate image X is **private** — bound by KZG polynomial commitments
4. Generator output commitment = Classifier input commitment (cryptographic linking)

This proves the entire pipeline without revealing the image, the latent code, or either model's weights.
