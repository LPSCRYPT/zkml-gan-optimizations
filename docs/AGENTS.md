# AGENTS.md — ZKML Optimizations Repository

> Last updated: 2026-02-10
> For AI agents working on this codebase. Read this before doing anything.

## What This Project Is

We are designing neural network architectures that can be **proved in zero-knowledge** using EZKL (Halo2/Plonkish arithmetization). The goal is a GAN whose discriminator can be verified on-chain — proving that an image was accepted as "real" by a specific model, without revealing the image or weights.

The core research question: **what is the smallest discriminator that still trains a good generator, while remaining provable in under 2 minutes?**

This repo (`zkml_optimizations`) is the training and architecture exploration side. There is a sibling repo at `/Users/bot/code/proof_chain/` (the "Proof-of-Frog" project) that contains the actual EZKL compilation, proving pipeline, and on-chain Solidity verifier deployment. The proof_chain repo provides our ground-truth data on what constraint counts are actually tractable.

## The Hard Constraint Budget (from proof_chain)

These are **measured numbers**, not estimates:

| What | Constraints/rows | logrows | Proving time | Outcome |
|------|-----------------|---------|-------------|---------|
| ZK classifier (AvgPool, sequential) | ~4M | 17 | 45 seconds | ✅ Deployed on-chain, verified |
| GAN generator (DCGAN-style + Tanh) | ~128M rows | 17 | 3.5 minutes | ✅ Proved, verified |
| Stock classifier (MaxPool) | 14,360 einsum ops | ~23 | 3+ hours | ❌ Undeployable |
| 60-layer CNN (13 conv, from EZKL GitHub) | 71M | 26 | ~10,000 seconds | ❌ Research only |

**Our target: logrows ≤ 17-18, proving time ≤ 2 minutes, < 5M constraints.**

The relationship between logrows and time is roughly exponential — each +1 logrows doubles proving time. logrows 17 = ~45s. logrows 20 = ~6 minutes. logrows 23 = hours.

## What Actually Reduces Constraints (ranked by measured impact)

1. **Architecture pattern** (100-400×): MaxPool→AvgPool/stride-2 conv was 435× in proof_chain. ResBlocks vs sequential stacks is 10-100×. This is the biggest lever by far.
2. **Channel width** (4-16×): Conv(128→128, 3×3) = 147K MACs/position. Conv(32→32, 3×3) = 9K. Spectral norm lets you get away with narrower channels.
3. **Global average pool instead of FC** (1000×+): Linear(1024→512) = 524K multiplications. GAP→Linear(256→1) = 256. Eliminates the FC explosion.
4. **Activation function** (1.5-3× on nonlinear portion): ReLU ≈ 2 constraints/element. Tanh = large lookup table. But activations are NOT the bottleneck — conv MACs are.
5. **Post-training optimizations** (1.5-2×): Pruning, teleportation, QAT. Useful but can't rescue a too-large architecture.

**Bionetta** (R1CS weights-as-constants, 4.5× for public-weight models) looked promising but is closed-source, so not usable.

## Current Architecture Variants

All defined in `models/zk_optimized.py`. All share these properties:
- Spectral normalization on all layers (zero inference cost, stripped at ONNX export)
- NO BatchNorm in discriminator
- ReLU only (no smooth activations)
- No sigmoid output (raw logits with hinge loss)
- Stride-2 convolutions (no pooling layers)
- Global average pool → small linear head

### Generator (shared across all experiments)

`ZKGenerator` — Full SNGAN ResBlock generator, ch=256, ~4.3M params. Three GenBlock(256→256) upsample blocks (4→8→16→32), BN→ReLU→Conv→Tanh output. This stays large because we're optimizing the discriminator for ZK — the generator doesn't need to be proved (or if it does, that's a separate harder problem).

### Discriminator variants

| Name | Class | Params | Est. MACs | Architecture | Hypothesis |
|------|-------|--------|-----------|-------------|-----------|
| `minimal` | `MinimalDiscriminator` | ~370K | ~6M | 3× SN-Conv2d stride-2 (ch 64→128→256), GAP, Linear(256,1) | Baseline. Closest to the proof_chain classifier that worked. |
| `deep` | `DeeperNarrowDiscriminator` | ~similar | ~6M | 4× SN-Conv2d (ch 32→64→128→256, last stride-1), GAP, Linear(256,1) | More nonlinear boundaries (4 ReLU vs 3) at same MAC budget. |
| `patch` | `PatchDiscriminator` | ~similar | ~6.5M | 3× SN-Conv2d 4×4 kernel stride-2 (ch 64→128→256), SN-Conv2d 1×1→1×4×4 output | PatchGAN — outputs grid of scores, no FC layer at all. Better at detecting local texture artifacts. |
| `dwsep` | `DepthwiseSepDiscriminator` | ~less | ~1.5M | Standard first conv, then 2× depthwise-separable (MobileNet-style), GAP, Linear | ~4× fewer MACs. Unknown if discriminator quality holds with factored convolutions. |
| `sngan` | `ZKDiscriminator` | 774K | ~large | SNGAN paper Table 1: ResBlocks with skip connections, ch=128 | Quality reference. Too large for ZK (~logrows 20-23) but establishes quality ceiling. |

## Repo Structure

```
zkml_optimizations/
├── models/
│   ├── zk_optimized.py        # All discriminator variants + SNGAN generator
│   ├── stock.py               # DCGAN baseline (BatchNorm, MaxPool — ZK-hostile)
│   └── common.py              # CIFAR-10 loader, MAC counter, activation counter
├── train_minimal_d.py         # Main training script — runs variant ablation
├── train_utils.py             # GAN training loop (hinge loss, n_dis, checkpointing)
├── train_zk_gan.py            # Older script, trains full SNGAN G+D
├── train_stock_gan.py         # Stock DCGAN baseline
├── export_onnx.py             # Strip SN parametrizations → ONNX for EZKL
├── benchmark_models.py        # Static analysis (params, MACs, no training)
├── papers/
│   └── zkml-architectures.tex # Whitepaper (needs updating with proof_chain findings)
├── runs/                      # All training runs (see below)
├── zk/                        # EZKL proving pipeline (Phase 2, not yet implemented)
└── data/                      # CIFAR-10 dataset
```

## Training Runs (chronological)

| Run | Directory | G | D | Status | Notes |
|-----|-----------|---|---|--------|-------|
| 001 | `001_stock_gan_v1` | Pre-DCGAN | Pre-DCGAN | ❌ Failed | Linear projection, mode collapse. Pre-rewrite. |
| 002 | `002_zk_gan_v1` | Pre-DCGAN ZK | Pre-DCGAN ZK | ❌ Failed | Same structural problems. Destabilized after epoch 50. |
| 003 | `20260208_180340_stock_gan` | DCGAN | DCGAN (BN, 2.6M params) | ✅ Complete (100ep, 25448s) | BCE loss, DCGAN architecture. Stock baseline. |
| 004 | `20260209_013642_zk_sngan` | SNGAN ch=256 | SNGAN ResBlock ch=128 (774K) | ⚠️ Incomplete (~110ep) | Hinge loss, n_dis=5. Full SNGAN. Interrupted. |
| 005 | `20260209_030110_minimal_d_sngan` | SNGAN ch=256 | MinimalDiscriminator ch=64 (370K) | ⚠️ Incomplete (~140ep) | First minimal D attempt. n_dis=3. Interrupted. |
| 006 | `20260209_032241_variant_minimal` | SNGAN ch=256 | MinimalDiscriminator ch=64 (370K) | ⚠️ Incomplete (~140ep) | Via train_minimal_d.py. n_dis=3. Interrupted. |

None of the minimal D runs completed 200 epochs. No results.json or final.png for those runs. Sample images exist up to ~epoch 140.

## How to Train

```bash
cd /Users/bot/code/zkml_optimizations
source .venv/bin/activate

# Profile all variants (instant, no training):
python train_minimal_d.py --profile-only

# Train one variant:
python train_minimal_d.py --variant minimal --epochs 200

# Train all 5 sequentially (minimal → deep → patch → dwsep → sngan):
python train_minimal_d.py --variant all --epochs 200

# Individual variants: minimal, deep, patch, dwsep, sngan
```

Training hyperparameters:
- **Optimizer**: Adam(lr=2e-4, betas=(0.0, 0.9)) — SNGAN standard
- **Loss**: Hinge loss (not BCE)
- **n_dis**: 3 for small discriminators, 5 for full SNGAN
- **Batch size**: 128
- **Device**: Auto-detects MPS (Mac), CUDA, or CPU

Runs save to `runs/<timestamp>_<name>/` with:
- `checkpoints/generator.pt`, `checkpoints/discriminator.pt`
- `samples/epoch{N}.png` every 10 epochs + `final.png`
- `metrics/config.json`, `metrics/results.json`

## How to Evaluate Results

1. **Visual quality**: Look at `samples/` PNGs. CIFAR-10 at 32×32 should show recognizable objects by epoch 50-100.
2. **Training stability**: Check D(real) and D(fake) scores in results.json history. For hinge loss, healthy training has D(real) ≈ 0.5-1.0 and D(fake) ≈ -0.5 to -1.0, with neither saturating.
3. **Mode collapse**: If all generated images look identical or there are only 1-2 visual modes, the discriminator is too weak.
4. **D domination**: If D(real) → large positive and D(fake) → large negative early and stays there, the generator can't learn. May need to reduce n_dis or increase G learning rate.

FID scoring is not yet implemented in this repo. Visual inspection + loss curves are the current evaluation method.

## Next Steps After Training

1. **Pick the best discriminator variant** based on training stability and sample quality.
2. **ONNX export**: `python export_onnx.py` strips spectral norm and exports.
3. **EZKL compilation** (in `zk/` or using proof_chain tooling):
   - `ezkl gen-settings`, `ezkl calibrate-settings` → get actual logrows and constraint count
   - `ezkl compile-circuit` → compile to Halo2 circuit
   - `ezkl prove` → generate proof, measure time
4. **Compare actual proving time** against the 45-second proof_chain baseline.
5. **On-chain deployment**: Generate Solidity verifier, deploy, verify proof on-chain.

## Key Files to Read

| File | What it tells you |
|------|-------------------|
| `models/zk_optimized.py` | All architecture definitions with detailed docstrings explaining ZK rationale |
| `models/common.py` | `estimate_mac_count()` and `count_nonlinear_activations()` — the ZK cost proxies |
| `train_utils.py` | The shared GAN training loop — loss functions, checkpointing, image grid saving |
| `train_minimal_d.py` | The main entry point — variant selection, profiling, training orchestration |
| `/Users/bot/code/proof_chain/settings.json` | Real EZKL settings from a compiled model — ground truth logrows/constraints |
| `/Users/bot/code/proof_chain/CLASSIFIER_OPTIMIZATION.md` | The full story of how MaxPool→AvgPool gave 94% verifier size reduction |

## Relationship to proof_chain

`/Users/bot/code/proof_chain/` is the earlier "Proof-of-Frog" project that:
- Trained a conditional GAN (DCGAN-style, class-conditional) on CIFAR-10
- Trained a ZK-optimized classifier (Conv→ReLU→AvgPool sequential stack)
- Compiled both through EZKL, generated proofs, deployed Solidity verifiers on testnet
- Achieved 45-second classifier proving, 3.5-minute GAN proving
- Successfully verified both proofs on-chain (GAN: 663K gas, classifier: 561K gas)

This repo (`zkml_optimizations`) builds on proof_chain's findings by:
- Using the proven constraint budget (logrows ≤ 17) as a design target
- Exploring discriminator architectures within that budget
- Targeting unconditional SNGAN instead of conditional DCGAN
- Pairing a full-quality generator with a minimal provable discriminator
- Running systematic variant ablation instead of one-off experiments

## What the Paper Should Say (gap analysis)

The whitepaper (`papers/zkml-architectures.tex`) needs updating:
1. **Lead with the constraint budget**, not spectral normalization. The difference between deployable and not is architecture pattern (sequential vs ResBlock, AvgPool vs MaxPool), not SN specifically.
2. **Add proof_chain empirical data**: real logrows, proving times, gas costs. The paper currently uses estimated constraint counts.
3. **Framework choice section**: Bionetta R1CS weights-as-constants is the biggest single optimization for public-weight models (4.5×) but is closed-source. Should be discussed as future work.
4. **Knowledge distillation**: Not mentioned at all. Standard technique for compressing discriminators post-training.
5. **zkPyTorch benchmarks**: VGG-16 in 2.2 seconds is a concrete recent number worth citing.

## Conversation History

Detailed transcripts of all design sessions are in `/mnt/transcripts/` (accessible from the container bash tool). Key sessions:

| Date | File | Summary |
|------|------|---------|
| 2026-02-07 | `programmable-crypto-curriculum-fhe-zkml-comparison.txt` | Initial curriculum design, FHE vs ZKML comparison |
| 2026-02-08 AM | `zkml-gan-architecture-optimization.txt` | Layer selection, SN benefits, parameter sizing |
| 2026-02-08 AM | `zkml-architecture-optimization-repo.txt` | Repo creation, TeleSparse research, benchmark design |
| 2026-02-08 AM | `zkml-training-setup.txt` | READMEs, LaTeX paper, training script prep |
| 2026-02-08 PM | `zkml-gan-training-refactor.txt` | Run directory structure, MPS debugging, stock GAN failure analysis |
| 2026-02-08 PM | `gan-architecture-debugging-sngan-discovery.txt` | DCGAN limitations discovery, pivot to SNGAN |
| 2026-02-08 PM | `sngan-implementation-constraint-analysis.txt` | SNGAN implementation, hinge loss, constraint estimates |
| 2026-02-08 PM | `zkml-optimization-research-bionetta-discovery.txt` | Comprehensive ZKML optimization research, Bionetta insight, optimization matrix |

## Common Pitfalls

- **Spectral norm on MPS**: Requires `PYTORCH_ENABLE_MPS_FALLBACK=1` (set automatically in `get_device()`). Without it, some SN operations fail silently on Apple Silicon.
- **BatchNorm in generator is fine**: BN uses running statistics at inference (fixed constants). It's BN in the discriminator that's ZK-hostile. The generator BN is standard SNGAN practice.
- **Hinge loss output shape**: The training loop uses `.mean()` which handles both scalar output (MinimalD, DeepD) and spatial output (PatchD: 1×4×4) correctly. No special loss function needed.
- **n_dis tuning**: Full SNGAN uses n_dis=5 (5 D updates per G update). Smaller discriminators may need n_dis=3 or even n_dis=1 to avoid D domination. Watch D(real)/D(fake) scores.
- **Don't confuse MACs with constraints**: MACs are a proxy. EZKL's actual constraint count depends on quantization scale, lookup table size, and circuit layout. Always verify with `ezkl calibrate-settings` on the actual ONNX export.
- **logrows is the number that matters**: Not params, not MACs, not FLOPs. The proving time is ~exponential in logrows. Get the real logrows from EZKL calibration before making claims.
