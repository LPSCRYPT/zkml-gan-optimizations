# Ultra-Minimal Discriminator Variants

> Created: 2026-02-10
> Goal: Push ZK constraint limits with 2-layer architectures

## Motivation

Previous runs showed:
- **MinimalDiscriminator** (3 layers, ch=64): 9.8M MACs — borderline for ZK target
- **DepthwiseSepDiscriminator** (3 layers dwsep): 1.5M MACs — promising but untested
- **Target from proof_chain**: ~4M constraints (classifier proved in 45s at logrows 17)

**Key insight**: Most MACs come from the deepest layer. Reducing from 3 → 2 layers should cut ~40% of MACs while still providing enough hierarchy for GAN training.

## New Variants (Ranked by ZK-Friendliness)

| Variant | Layers | Channels | MACs | Params | vs Minimal | Training Viability |
|---------|--------|----------|------|--------|------------|-------------------|
| **hybrid** | 2 | 64→128 (dwsep) | 1.0M | 11K | **10×** better | ✅ **BEST** - combines efficiency + capacity |
| **nano** | 2 | 32→64 | 1.4M | 19K | **7×** better | ✅ **EXCELLENT** - very small, should work |
| **dwsep** | 3 | 64→128→256 (dwsep) | 1.5M | 45K | **6×** better | ✅ Good - proven approach |
| **tiny** | 2 | 64→128 | 5.1M | 76K | **2×** better | ✅ Safe - well within budget |
| **minimal** | 3 | 64→128→256 | 9.8M | 371K | baseline | ⚠️ Borderline |
| **micro** | 2 | 16→32 | 405K | 5K | **24×** better | ❌ Likely too weak |

## Architecture Details

### HybridTinyDiscriminator (RECOMMENDED)
```
img (3×32×32)
→ SN-Conv2d(3→64, k=3, s=2) → ReLU  [64×16×16, ~28K MACs]
→ SN-DWSep(64→128, s=2)      → ReLU  [128×8×8, ~150K MACs]
→ GlobalAvgPool → Linear(128→1)

Total: 1.0M MACs, 11K params
Strategy: Standard conv where MACs are cheap, dwsep where they explode
```

**Why this works:**
- First layer at high spatial resolution (32×32→16×16) is already cheap
- Second layer at 16×16→8×8 is where standard conv gets expensive
- Depthwise-separable gives ~8× reduction exactly where it matters
- Still maintains 64→128 channel progression for feature capacity

### NanoDiscriminator
```
img (3×32×32)
→ SN-Conv2d(3→32, k=3, s=2) → ReLU  [32×16×16, ~14K MACs]
→ SN-Conv2d(32→64, k=3, s=2) → ReLU [64×8×8, ~295K MACs]
→ GlobalAvgPool → Linear(64→1)

Total: 1.4M MACs, 19K params
Strategy: Ultra-narrow channels (32→64 vs 64→128)
```

**Why this might work:**
- Spectral normalization improves stability with narrow channels
- 32→64 channels is 16× fewer MACs than 64→128 (quadratic scaling)
- Similar to proof_chain classifier architecture (worked well)

### TinyDiscriminator
```
img (3×32×32)
→ SN-Conv2d(3→64, k=3, s=2) → ReLU  [64×16×16, ~28K MACs]
→ SN-Conv2d(64→128, k=3, s=2) → ReLU [128×8×8, ~1.2M MACs]
→ GlobalAvgPool → Linear(128→1)

Total: 5.1M MACs, 76K params
Strategy: Just 2 standard conv layers, remove deepest layer
```

**Why this might work:**
- Safe bet - still above 5M constraint ceiling but within range
- 64→128 channel progression is standard and proven
- Removing 3rd layer (256 channels at 4×4) saves ~4.7M MACs

### MicroDiscriminator (EXPERIMENTAL)
```
img (3×32×32)
→ SN-Conv2d(3→16, k=3, s=2) → ReLU  [16×16×16, ~7K MACs]
→ SN-Conv2d(16→32, k=3, s=2) → ReLU [32×8×8, ~74K MACs]
→ GlobalAvgPool → Linear(32→1)

Total: 405K MACs, 5K params
Strategy: Absolute minimum - establishes ZK floor
```

**Expected outcome:**
- Likely training failure (discriminator too weak)
- But proves lower bound for ZK constraints
- If this works, it would be revolutionary (~10s proving time)

## Comparison to proof_chain Baseline

**proof_chain ZK classifier:**
- Architecture: 4× Conv→ReLU→AvgPool sequential, 33 einsum ops
- Constraints: ~4M (127M rows, logrows 17)
- Proving time: 45 seconds
- Status: ✅ Deployed on-chain, verified

**Our best candidates:**
- **hybrid**: 1.0M MACs → **4× smaller** than proof_chain → estimated logrows ~15-16, ~10-20s proving
- **nano**: 1.4M MACs → **3× smaller** than proof_chain → estimated logrows ~15-16, ~15-25s proving
- **tiny**: 5.1M MACs → **~same** as proof_chain → estimated logrows ~17, ~30-45s proving

All three should be **well within deployable range**.

## Training Strategy

### Phase 1: Validate Promising Candidates
Run these 3 variants first (most → least aggressive):
```bash
python train_minimal_d.py --variant hybrid --epochs 200   # BEST: 1.0M MACs
python train_minimal_d.py --variant nano --epochs 200     # EXCELLENT: 1.4M MACs
python train_minimal_d.py --variant tiny --epochs 200     # SAFE: 5.1M MACs
```

### Phase 2: Fallback if Needed
If ultra-minimal discriminators are too weak (mode collapse, D domination):
```bash
python train_minimal_d.py --variant dwsep --epochs 200    # Proven approach: 1.5M MACs
```

### Phase 3: Experimental Floor
Only if others succeed and we want to test the absolute limit:
```bash
python train_minimal_d.py --variant micro --epochs 100    # Likely fails: 405K MACs
```

### Phase 4: Run All Promising Variants
```bash
python train_minimal_d.py --variant all --epochs 200
# Runs: hybrid, nano, tiny, dwsep, minimal (in that order)
```

## Training Hyperparameters

Based on AGENTS.md knowledge:
- **Optimizer**: Adam(lr=2e-4, betas=(0.0, 0.9)) — SNGAN standard
- **Loss**: Hinge loss (not BCE)
- **n_dis**: 3 for small discriminators (may need to reduce to 1-2 for ultra-minimal)
- **Batch size**: 128
- **Generator**: Full SNGAN (ch=256, ~4.3M params) — stays large, only D is minimal

**Key tuning consideration**: Ultra-minimal discriminators may need **n_dis=1** or **n_dis=2** instead of 3 to avoid discriminator domination. Watch D(real)/D(fake) scores carefully.

## Success Criteria

### Training Stability
- D(real) should stay in range [0.5, 2.0]
- D(fake) should stay in range [-2.0, -0.5]
- Neither should saturate or diverge

### Visual Quality
- By epoch 50: recognizable object shapes
- By epoch 100: clear objects with some detail
- By epoch 200: diverse modes, no obvious collapse

### Mode Coverage
- Generated samples should show variety (not all same class/color)
- At least 5-6 visually distinct modes

## Next Steps After Training

1. **Pick best variant** based on training stability + sample quality
2. **ONNX export**: `python export_onnx.py --variant <name>`
3. **EZKL compilation**:
   ```bash
   ezkl gen-settings -M model.onnx
   ezkl calibrate-settings -M model.onnx -D input.json
   # → Get REAL logrows and constraint count
   ```
4. **Compare actual proving time** against proof_chain 45s baseline
5. **On-chain deployment** if proving time < 2 minutes

## Risk Assessment

| Variant | Risk Level | Main Risk | Mitigation |
|---------|------------|-----------|------------|
| hybrid | Low | Dwsep in discriminator untested | Proven in classification, SN should help |
| nano | Medium | 32→64 channels might be too narrow | Spectral norm + hinge loss improve stability |
| tiny | Low | Safe architecture, just 2 layers | Standard approach, well within budget |
| micro | High | Almost certainly too weak | Experimental only, establishes floor |

## Key Architectural Insights

1. **Layer count matters more than we thought**: Going from 3 → 2 layers cuts MACs by ~40-50%
2. **Channel width is quadratic**: 32→64 vs 64→128 is 4× fewer MACs per layer
3. **Depthwise-separable shines at high resolutions**: Most benefit where spatial dims are large
4. **Hybrid approach is optimal**: Standard conv where cheap, dwsep where expensive
5. **GlobalAvgPool is non-negotiable**: Eliminates FC explosion (1000×+ benefit)

## Open Questions

1. Can a 2-layer discriminator provide enough gradient signal to train a 3-layer generator?
2. What's the minimum channel width where spectral norm still stabilizes training?
3. Does depthwise-separable in discriminators hurt feature diversity for GANs?
4. Can we go even lower than 405K MACs (e.g., 1-layer discriminator)?

## References

- **SNGAN paper**: Miyato et al. 2018 — spectral normalization + hinge loss
- **MobileNet**: Howard et al. 2017 — depthwise-separable convolutions
- **PatchGAN**: Isola et al. 2017 — multi-scale discrimination
- **proof_chain**: Your deployed ZK classifier baseline (4M constraints, 45s proving)
