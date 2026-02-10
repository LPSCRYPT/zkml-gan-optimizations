# ZKML Optimization Approaches: Comprehensive Matrix

## Context
This matrix covers all known approaches to reducing the cost of proving neural network inference in zero-knowledge, organized by *where* the optimization acts: architecture, weights, activations, compiler, or proving system. Cross-referenced against our paper (`papers/zkml-architectures.tex`) and current SNGAN implementation.

---

## 1. ARCHITECTURE-LEVEL (Design-time choices)

| Approach | What it does | ZK Constraint Reduction | Quality Impact | Status in our work | Priority |
|----------|-------------|------------------------|----------------|-------------------|----------|
| **Spectral Norm → replace BatchNorm in D** | SN constrains weights at train time; zero cost at inference. BN requires division by σ at inference. | Eliminates all normalization constraints in D (Tier 5 → Tier 0) | Improves quality (Miyato 2018, Kurach 2019: SN > BN for discriminators) | ✅ IMPLEMENTED in zk_optimized.py | — |
| **BN in G with running stats** | Generator BN uses frozen running mean/var at inference → just multiply by constant + add constant | Linear-only ops (Tier 1), no division | Standard practice, no quality loss | ✅ IMPLEMENTED | — |
| **ReLU-only activations** | Avoid sigmoid/tanh/GELU in hidden layers. ReLU = simple comparison (Tier 2 lookup). | ~2 constraints per element vs 50-100+ for tanh | No quality loss for CNNs; tanh only at G output | ✅ IMPLEMENTED | — |
| **AvgPool instead of MaxPool** | AvgPool = additions + constant division. MaxPool = comparison tree. | Additions (Tier 1) vs comparisons (Tier 3) | Slight quality loss for classifiers; standard in ResNets | ✅ IMPLEMENTED | — |
| **Stride-2 conv instead of MaxPool** | Learnable downsampling replaces fixed pooling | Same as conv (Tier 1); avoids comparison entirely | Often better quality (all-conv nets) | ❌ NOT YET — our D uses AvgPool | Medium |
| **Global Average Pool → Linear** | Replaces Flatten→Dense head. GAP outputs C values regardless of spatial size. | Eliminates huge FC layer that scales with resolution² | Standard for modern CNNs | ✅ IMPLEMENTED (global sum pool in D) | — |
| **Nearest-neighbor upsample + Conv** | Replaces ConvTranspose2d. NN upsample = index copying (free). | Avoids overlapping output regions of transposed conv | Equivalent quality, avoids checkerboard artifacts | ✅ IMPLEMENTED in G | — |
| **Narrow channel widths** | Half the channels (128 vs 256 in D). SN stabilizes training with fewer channels. | ~4× fewer params per conv layer → ~4× fewer mult constraints | Minor quality loss; SN compensates | ✅ IMPLEMENTED (D: ch=128) | — |
| **Depth reduction** | Fewer ResBlocks (e.g., 2 instead of 3 in D) | Proportional reduction in all constraints | Quality degrades; need to test empirically | ❌ NOT YET | Low |
| **Replace Tanh with hard_tanh or clamp** | hard_tanh = two comparisons. Real tanh = polynomial approx or large LUT. | ~2 constraints vs ~50+ per element. Only 3072 elements at 32×32 output. | Slight quality difference in generated images | ❌ NOT YET | Medium |
| **Depthwise separable convolutions** | Factor Conv(C_in, C_out, k) into Depthwise(C_in, k) + Pointwise(C_in, C_out, 1). | ~8-9× fewer MACs for 3×3 kernels | Quality loss for small models; works well in MobileNet | ❌ NOT YET | Low-Medium |

### What our paper covers but we haven't implemented:
- Clipped ReLU (ReLU6): bounds activation range, helps quantization. Paper mentions it (Tier 3, two comparisons). Trade-off unclear.
- Residual connections: implemented but paper doesn't emphasize that skip connections are "free" (additions only) — this is a selling point.

---

## 2. WEIGHT-LEVEL (Post-training or training-aware)

| Approach | What it does | ZK Constraint Reduction | Quality Impact | Status in our work | Priority |
|----------|-------------|------------------------|----------------|-------------------|----------|
| **Structured pruning (TeleSparse)** | Remove zero weights → remove corresponding mult constraints from circuit. Sound under Halo2 (TeleSparse PETS 2025 proof). | At 50% sparsity: ~50% fewer linear constraints. TeleSparse: 46% proving time reduction on ResNet-20. | ~1% accuracy loss on CIFAR-100 at 50% sparsity | ❌ NOT IMPLEMENTED | **HIGH** |
| **Unstructured pruning** | Same idea but individual weights. Less hardware-friendly but more flexible. | Same proportional reduction. | Slightly better accuracy at same sparsity vs structured | ❌ NOT IMPLEMENTED | Medium |
| **Knowledge distillation** | Train large "teacher" model, distill into small "student" that's ZK-friendly. | Student can be 5-10× smaller → proportional constraint reduction | Student recovers 95-99% of teacher accuracy typically | ❌ NOT IMPLEMENTED | **HIGH** |
| **Quantization-aware training (QAT)** | Train with simulated quantization noise so model is robust to fixed-point arithmetic in the circuit. | Enables lower bit-width → smaller lookup tables, tighter field elements | Prevents accuracy cliff when EZKL quantizes the model | ❌ NOT IMPLEMENTED | **HIGH** |
| **Weight clustering** | K-means cluster weights to few centroids. Bionetta uses this approach. | Fewer unique weight values → potential for lookup-based multiplication | Minor quality loss | ❌ NOT IMPLEMENTED | Low |
| **Low-rank factorization** | Factor weight matrices W ≈ UV^T where U,V have lower rank | Fewer multiplications proportional to rank reduction | Depends on inherent rank of the layer | ❌ NOT IMPLEMENTED | Low |

### What our paper covers:
- Mentions QAT and structured sparsification (TeleSparse section). Does NOT mention knowledge distillation — **this is a gap**.

---

## 3. ACTIVATION-LEVEL (Reducing lookup table cost)

| Approach | What it does | ZK Constraint Reduction | Quality Impact | Status in our work | Priority |
|----------|-------------|------------------------|----------------|-------------------|----------|
| **Neural teleportation (TeleSparse)** | Find equivalent weight config W_l·D^{-1}, D·W_{l+1} that minimizes activation range at each layer. Smaller range → smaller lookup tables for ReLU. | 34% additional memory reduction on top of sparsification (TeleSparse). LUT size: 2^b → 2^{b'} where b' < b. | Zero quality loss (mathematically equivalent network) | ❌ NOT IMPLEMENTED | **HIGH** |
| **Activation clipping** | Clamp activations to [-C, C]. Reduces outliers that blow up LUT size. | Prevents extreme quantization scale; tighter LUTs | Minimal if C chosen well (e.g., ReLU6) | ❌ NOT IMPLEMENTED | Medium |
| **Batch normalization folding** | Fold BN into preceding conv: W' = W·γ/σ, b' = β - μ·γ/σ | Eliminates BN division at inference | Introduces quantization error during folding. EZKL docs warn about this. | N/A (we avoid BN in D entirely) | — |

### What our paper covers:
- Extensive section on neural teleportation. Implementation is missing.

---

## 4. COMPILER/FRAMEWORK-LEVEL (How the circuit is built)

| Approach | What it does | ZK Constraint Reduction | Quality Impact | Relevance to us | Priority |
|----------|-------------|------------------------|----------------|-----------------|----------|
| **Bionetta: weights as circuit constants (R1CS)** | In R1CS, multiplication by a *constant* is FREE. Embed all weights as constants instead of signals. Linear layers cost zero constraints. Only nonlinearities cost constraints. | For public-weight models: ALL linear ops free. Circuit size = O(nonlinearities) not O(parameters). | None (exact same computation) | Game-changing IF weights are public. Our use case (art provenance) has public discriminator → **perfect fit**. | **CRITICAL** |
| **EZKL Plonkish compilation** | Automatic ONNX → Halo2 circuit. Weights as signals (not constants). Every multiplication is a gate. | Standard approach. Circuit size = O(parameters + activations). | None | Current default path. Well-supported, flexible. | Baseline |
| **zkPyTorch + Expander** | Hierarchical optimizer: FFT-based convolutions, batch processing, parallel circuits. VGG-16 on CIFAR-10 in 2.2 seconds. | FFT convolutions much faster than naive. Parallel sub-circuits. | None | Very promising but newer, less battle-tested than EZKL. | Medium |
| **DeepProve (GKR-based)** | Sumcheck protocol instead of Plonkish. 50-150× faster than EZKL. Linear prover time. | Near-linear proving time for structured computations like matrix mult. | None | Best raw performance but less mature, larger proofs. | Watch |
| **zkCNN (sumcheck + FFT)** | Specialized protocol for CNN inference. Linear prover time O(n²) for n×n inputs. | Asymptotically optimal for convolutions. | None | Research prototype, not production-ready yet. | Watch |
| **Circuit splitting** | Split large model into sub-circuits, prove each independently, aggregate. | Enables proving models that exceed single-machine memory. | None | EZKL supports this. Useful if our models are too large. | Low |

### What our paper covers:
- Mentions zkCNN and FFT-based convolution proving. Does NOT mention Bionetta's "weights as constants" insight or zkPyTorch. **These are significant gaps.**

---

## 5. PROVING SYSTEM LEVEL (Cryptographic backend)

| Approach | What it does | Impact | Relevance | Priority |
|----------|-------------|--------|-----------|----------|
| **Groth16 (R1CS)** | Constant-size proofs (320 bytes), constant verification time. Trusted setup required. | Best for on-chain verification. Bionetta uses this. | If we want EVM verification → strong choice | Medium |
| **Halo2 (Plonkish)** | No trusted setup. Lookup arguments. Larger proofs (~KB). | EZKL default. More flexible, worse constants. | Current path | Baseline |
| **GPU acceleration (Icicle)** | Offload MSM/NTT to GPU. ~98% reduction in MSM time, ~35% total proof time reduction. | Hardware-level speedup. | Orthogonal to architecture optimization. | Low (our focus is architecture) |
| **UltraGroth (Bionetta)** | Groth16 + lookup tables for nonlinearities. Best of both worlds. | Enables efficient ReLU in Groth16 context. | Novel, promising | Watch |

---

## 6. WHAT WE'RE MISSING (Gap analysis vs paper)

### Critical gaps:
1. **Bionetta's "weights as constants" insight**: Our paper doesn't mention that in R1CS, multiplying by constants is free. For public-weight models (our art provenance use case), this means circuit size depends ONLY on the number of nonlinear activations, not on parameter count. This completely changes the optimization target: minimize activations, not parameters.

2. **Knowledge distillation**: Not mentioned in our paper at all. Train a large high-quality SNGAN, then distill the discriminator into a tiny student network. The student inherits quality judgment but with 5-10× fewer activations.

3. **zkPyTorch benchmarks**: VGG-16 on CIFAR-10 in 2.2 seconds is a concrete, recent benchmark we should cite. Much more relevant than our speculative proving time estimates.

4. **Framework choice matters more than architecture**: The difference between EZKL (hours for large models), DeepProve (minutes), and Bionetta (seconds on mobile) dwarfs the difference between stock vs ZK-friendly architectures. Our paper overemphasizes architecture and underemphasizes framework selection.

### Medium gaps:
5. **Empirical constraint counts**: We have zero actual EZKL measurements. Everything in the paper is estimated. Phase 2 should produce real numbers.

6. **Quantization-aware training**: Mentioned but not implemented. EZKL's quantization is the #1 source of accuracy loss in practice.

7. **Structured pruning + teleportation**: Mentioned (TeleSparse section) but not implemented. TeleSparse code is available on GitHub.

### Already strong:
- Spectral normalization analysis (thorough, well-cited)
- Cost hierarchy table (accurate, useful reference)
- Resolution scaling analysis
- BN folding caveats

---

## 7. REVISED OPTIMIZATION PRIORITY STACK

For our specific use case (verifiable generative art provenance with public discriminator weights):

### Tier 1: Do now (highest impact, our training is running)
1. **Finish SNGAN training** → establish quality baseline with FID
2. **ONNX export + EZKL constraint measurement** → get real numbers
3. **Quantization-aware fine-tuning** → prevent accuracy cliff in circuit

### Tier 2: Implement next (high impact, code available)
4. **TeleSparse (sparsification + teleportation)** → 46% proving time reduction, code on GitHub
5. **Knowledge distillation** → distill SNGAN discriminator into smaller student
6. **Replace tanh with hard_tanh in generator** → cheap fix, 3072 fewer expensive LUT entries

### Tier 3: Evaluate framework choice (potentially largest single improvement)
7. **Test Bionetta** → if weights are public, linear ops are FREE. Circuit = O(activations only). This could reduce our effective circuit from ~255M constraints to ~220K constraints (just the ReLU activations).
8. **Test zkPyTorch + Expander** → VGG-16 in 2.2s is very competitive

### Tier 4: Research / future work
9. **Depthwise separable convolutions** → need to test quality impact on GANs
10. **Depth reduction** → fewer blocks, quality trade-off
11. **GPU proving acceleration** → orthogonal to architecture work
12. **Custom GKR-based prover** → research frontier

---

## 8. KEY INSIGHT: THE BIONETTA REVELATION

The single most impactful finding from this research is Bionetta's observation that **when model weights are public, all linear operations (conv, matmul, linear) are FREE in R1CS**. The circuit size becomes O(L) where L is the number of nonlinear activations, not O(n) where n is the number of parameters.

For our discriminator:
- Parameters: 774K → would generate ~250M multiplication constraints in Plonkish
- Nonlinear activations (ReLU): ~220K → would generate ~220K × 255 ≈ 56M constraints in Bionetta

That's a potential **4.5× reduction** just from framework choice, with ZERO changes to the architecture.

Combined with TeleSparse (46% reduction): ~30M constraints
Combined with knowledge distillation (5× fewer activations): ~6M constraints
Combined with neural teleportation (smaller LUTs): potentially ~3-4M constraints

From 250M to 3-4M is a **~70× reduction** — turning an hour-long proof into a minute-long one, or a minute into sub-second on GPU.

This reframes our entire research contribution:
- **Architecture choices** (spectral norm, ReLU, etc.): 2-5× improvement
- **Post-training optimization** (pruning, teleportation): 2× improvement  
- **Framework/arithmetization choice** (R1CS with constant weights): 4-5× improvement
- **Combined**: 20-70× improvement

The paper should lead with this stack, not just with spectral normalization.
