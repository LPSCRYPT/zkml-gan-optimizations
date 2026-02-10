# ZKML Optimization Research Notes
> Comprehensive research on optimizing neural networks for EZKL circuits
> Compiled: 2026-02-10
> Focus: GANs, discriminators, and ZK-friendly architectures

---

## Table of Contents

1. [EZKL-Specific Optimizations](#ezkl-specific-optimizations)
2. [Constraint Reduction Techniques](#constraint-reduction-techniques)
3. [GAN-Specific ZK Optimizations](#gan-specific-zk-optimizations)
4. [Recent Advances (2024-2026)](#recent-advances-2024-2026)
5. [Practical Deployment Experiences](#practical-deployment-experiences)
6. [Critical Insights for Our Project](#critical-insights-for-our-project)
7. [References](#references)

---

## EZKL-Specific Optimizations

### Compilation Architecture

**tract vs ONNX:**
- EZKL uses **tract** internally (not raw ONNX) to condense operations
- Reduces from 100+ ONNX operators to **~20 core operators**
- Streamlines circuit constraint implementation

**Backend Optimizations:**
- Uses **Halo2 proof system** with custom modifications
- Swaps default Halo2 lookup for **logUp lookup argument** (more efficient)
- Lookup tables represent non-linearities with pre-computed input-output pairs

**Compilation Pipeline:**
```
PyTorch → ONNX (opset 14) → tract → Halo2 circuit → Proof
```

### Critical Parameters

#### logrows (Most Important)
- Size of polynomials committed using KZG
- Proving time is **exponentially proportional** to logrows
- **From proof_chain empirical data:**
  - logrows 17: ~45 seconds (classifier, 4M constraints)
  - logrows 20: ~6 minutes (estimated)
  - logrows 23: hours (MaxPool classifier, undeployable)
- **Each +1 logrows ≈ doubles proving time**

#### input_scale
- Denominator in fixed-point representation
- Higher values needed for complex models
- **Trade-off:** Higher scale → larger lookup tables → more bits → more logrows

#### bits (Lookup Table Size)
- Default: 14 bits
- Complex models may need up to 23 bits
- Directly impacts memory and proving time

#### lookup_safety_margin
- If max lookup is 2^k, actual max = 2^k × lookup_safety_margin
- Larger margin = safer but slower
- Balance between safety and performance

### Quantization Strategy

**The Cascade Effect (CRITICAL):**
```
Higher input_scale →
  Larger lookup tables →
    More bits →
      More logrows →
        Larger proving keys →
          Longer proving times
```

**Best Practices:**
1. Use calibration dataset covering full input range
2. One sample per class minimum (we use this)
3. Adjust `tolerance.val` and `tolerance.scale` carefully
4. Monitor quantization error vs circuit size trade-off
5. **Never assume quantization is "just a detail"** - it's fundamental

**Fixed-Point Arithmetic:**
- Bridges gap between ML (float) and ZKP (finite field)
- Wide dynamic range of floats requires **much larger bit width**
- EZKL's quantization module converts float → integer-based arithmetic

### Recent EZKL Features (2024-2026)

**2024 Achievements:**
- XGBoost example: **15× faster**
- Successfully proved transformers, random forests, generative models
- Continuous performance improvements

**2025 Status:**
- GPU support: "it runs on GPUs"
- ~50 supported ONNX operators (vs 120+ in ONNX spec)
- Sub-second to sub-minute proving for small models

**2026 Roadmap:**
- GPU optimization: "optimized for GPUs" → **5-10× additional speedup**
- Operator expansion: closing gap to full ONNX support
- Transformer optimization: attention becomes first-class citizen
- **Expected:** VGG-16 class models provable in <1 second

---

## Constraint Reduction Techniques

### The True Bottleneck Discovery

**Previous assumption:** Matrix multiplication is the bottleneck
**Reality:** Non-linear operations are the bottleneck

**Breakthrough - tlookup Technology:**
- Maps non-arithmetic operations to precomputed lookup tables
- **No asymptotic overhead** (critical advance)
- Shared lookup tables across layers (DeepProve approach)
- Manages quantization complexity without exploding constraints

### Design Choice Impact

**ZKML Framework Research (EuroSys 2024):**
- Equivalent implementations can differ by **24× in performance**
- Two key components:
  1. **Gadgets:** Efficient constraints for low-level operations
  2. **Optimizer:** Layout decisions for gadgets within circuits

**Implication:** How you structure the same operation matters enormously

### Architectural Patterns (Ranked by Impact)

#### 1. Architecture Pattern (100-400× impact)
**From proof_chain empirical data:**
- MaxPool → AvgPool: **435× reduction** (14,360 → 33 einsum ops)
- Sequential vs ResBlock: 10-100× difference
- This is the **biggest lever by far**

**Why it matters:**
- MaxPool requires comparison circuits for each window
- Each 2×2 MaxPool on 32×32 → 256 comparisons
- 4 MaxPool layers = 14,360 einsum operations
- AvgPool is simple summation = 1 einsum operation per layer

#### 2. Channel Width (4-16× impact)
**Quadratic relationship:**
- Conv(C_in, C_out) = C_in × C_out multiplications per position
- Halving channels = **4× fewer MACs**
- Conv(128→128) = 147K MACs/position
- Conv(32→32) = 9K MACs/position

**Our project findings:**
- minimal (ch=64): 9.8M MACs
- nano (ch=32): 1.4M MACs (7× reduction)
- micro (ch=16): 405K MACs (24× reduction)

**Spectral normalization enables narrower channels:**
- Stabilizes training with fewer channels than BatchNorm requires
- BatchNorm typically needs ch=64 minimum
- SN works with ch=32 or even ch=16

#### 3. Global Average Pool (1000×+ impact)
**The FC Layer Explosion:**
- Linear(1024→512) = 524K multiplications
- GlobalAvgPool → Linear(256→1) = 256 multiplications
- **2048× reduction** for this single layer

**Why GAP is non-negotiable:**
- Spatial size doesn't matter (4×4 or 32×32 → same output)
- Eliminates resolution-dependent parameter count
- Used in proof_chain (worked), used in all our variants

#### 4. Layer Count (40-50% per layer)
**Our findings:**
- 3 layers (minimal): 9.8M MACs
- 2 layers (tiny): 5.1M MACs (48% reduction)
- **Each layer adds roughly its spatial resolution × channels²**

**The deepest layer is most expensive:**
- Layer 1 @ 32×32, ch=64: ~28K MACs
- Layer 2 @ 16×16, ch=128: ~1.2M MACs
- Layer 3 @ 8×8, ch=256: ~4.7M MACs (50% of total)

**Removing layer 3 saves ~half the cost**

#### 5. Activation Functions (1.5-3× impact)
**ReLU is uniquely ZK-friendly:**
- Simple comparison: max(0, x)
- Lookup table: 2^b entries
- ~2 constraints per element

**Other activations:**
- Tanh: large lookup table or polynomial approximation
- Sigmoid: same as Tanh
- Softmax: **unrealistically expensive** (vector-valued, requires max + exp + division)

**Important:** Activations are NOT the bottleneck (conv MACs are)

### Depthwise-Separable Convolutions

**Standard ML Benefits:**
- Splits: depthwise (per channel) + pointwise (aggregate)
- Reduces computational complexity: ~8-9× fewer FLOPs

**ZK Reality - UNEXPECTED:**
Research and experiments show depthwise-sep convs **don't provide expected savings** in ZK circuits because:
1. EZKL counts operations differently than FLOPs
2. Both depthwise and pointwise create constraints
3. Combined constraint count ≈ similar to standard conv

**OUR findings:**
- dwsep (3 layers): 1.5M MACs
- hybrid (2 layers, standard + dwsep): 1.0M MACs

The hybrid approach works because:
- First layer @ 32×32 is cheap anyway
- Second layer @ 16×16 benefits from dwsep
- **Strategic use matters more than blanket replacement**

### Compound Scaling

**EfficientNet Insight:**
- Simultaneous optimization: depth + width + resolution
- Better trade-off than scaling one dimension
- Channel dimension typically increases as network goes deeper

**Applied to ZK:**
- Start narrow, stay narrow (minimize channel growth)
- Limit depth more aggressively than in standard ML
- Resolution is input-dependent (can't optimize)

---

## GAN-Specific ZK Optimizations

### The Fundamental GAN-ZK Mismatch

**Critical finding:** GANs are particularly unsuitable for ZKML because:

1. **Spatial coherence requirement**
   - Generative models need deep convolutional architectures
   - Skip connections essential for quality
   - Each connection adds constraints

2. **Upsampling operations**
   - ConvTranspose2d is expensive in ZK
   - Overlapping output regions = redundant constraints
   - Classifiers use downsampling (cheaper)

3. **Adversarial training complexity**
   - Discriminator needs similar depth to generator
   - Training requires both networks
   - Proving only requires generator... but generator quality depends on discriminator quality

### Generator vs Discriminator Trade-offs

#### Generator (Must be Proved)
**Critical path for ZK proofs:**
- Forward pass of generator is what gets proved
- Every layer counts toward constraint budget
- Quality directly impacts application value

**Our architecture (ZKGenerator):**
```
z (128D) → Linear → 4×4×256
→ GenBlock (256→256, upsample 4→8)
→ GenBlock (256→256, upsample 8→16)
→ GenBlock (256→256, upsample 16→32)
→ BN → ReLU → Conv3×3 → Tanh
```

**BatchNorm in generator is OK:**
- Uses running statistics at inference (fixed constants)
- No runtime computation in circuit
- Only discriminator needs BN-free architecture

**Tanh output:**
- Only smooth nonlinearity in architecture
- Bounds output to [-1, 1]
- Aids quantization (known range)

#### Discriminator (Training Only)
**Not compiled to ZK circuit:**
- Only used during training
- Provides gradients to generator
- Must be powerful enough or generator won't learn

**Our architecture (MinimalDiscriminator variants):**
```
img (3×32×32)
→ SN-Conv2d stride-2 → ReLU
→ SN-Conv2d stride-2 → ReLU
→ SN-Conv2d stride-2 → ReLU
→ GlobalAvgPool → Linear(256→1)
```

**Spectral normalization critical:**
- Constrains Lipschitz constant
- Stabilizes adversarial training
- Zero inference cost (baked into weights)

**The paradox:**
- Weak discriminator = bad generator gradients
- Strong discriminator = hard to optimize for
- **Ultra-minimal discriminators risk training instability**

### What Actually Works for GANs

**Successful techniques:**
1. Standard adversarial training with careful architecture
2. Spectral normalization on discriminator
3. BatchNorm for generator stability
4. Hinge loss (better than BCE for stability)
5. Lower learning rates to compensate for limited capacity
6. n_dis tuning (discriminator steps per generator step)

**What FAILED in experiments:**
1. **Knowledge distillation:** Student too simple to learn
2. **Progressive training:** Architecture mismatch prevented transfer
3. **Binary quantization:** Quality completely collapsed
4. **MaxPool in discriminator:** 435× worse than AvgPool

### Loss Functions and ZK Costs

**Training (NOT in ZK circuit):**
- Adversarial loss computed during training only
- Hinge loss: D(real) - max(0, 1 - D(fake)) + max(0, 1 + D(real))
- Generator loss: -D(fake)
- **Zero constraint cost** (not part of inference)

**Inference (IN ZK circuit):**
- Only forward pass: z + labels → image
- No loss computation
- Output is 3×32×32 tensor (RGB image)

**Verifiable training (research):**
- Recent work on zkPoT (zero-knowledge proofs of training)
- Proves correct training was performed
- Uses optimized GKR-style proof system
- Recursively composed proofs across iterations
- **Still experimental, not production-ready**

### Why GANs Are Not Production-Ready

**The 10× gap (from experiments):**
- Quality needs: 1000+ operations
- EZKL practical limit: ~100 operations
- **Unbridgeable with current technology**

**Specific blockers:**
1. ConvTranspose2d constraint cost
2. Minimum depth requirement (4+ layers)
3. Channel width requirement (64+ for quality)
4. Skip connections for spatial coherence
5. Class conditioning overhead (~15 ops)

**Comparison to classifiers:**
- Classifiers: downsampling path (cheap)
- GANs: upsampling path (expensive)
- Classifiers: proven in production (VGG-16, MobileNet)
- GANs: no production deployments found

---

## Recent Advances (2024-2026)

### zkPyTorch (March 2025)

**Architecture:**
Three-module design:
1. Preprocessing: High-level ML operations translation
2. Quantization: Finite field arithmetic conversion
3. Circuit optimization: Built-in optimizations for common patterns

**Performance:**
- **VGG-16 proof: 2.2 seconds** per CIFAR-10 image (breakthrough)
- **Llama-3: 150 seconds per token** (first practical LLM proving)
- Automatic optimization of common patterns

**Roadmap:**
- Migrating to **Mersenne-31 fields** for potential **10× performance boost**
- Very efficient reduction using simple bitwise operations
- Circle STARKs enable faster proofs for Mersenne primes

**Implications for us:**
- VGG-16 scale is similar to our discriminators
- 2.2 seconds is viable for production
- If we wait for Mersenne-31, could hit sub-second proving

### zkLLM and DeepProve-1 (August 2025)

**Breakthrough:**
- First zkML system proving **full LLM inference**
- GPT-2 successfully proved (industry first)
- 13B parameter model: **<15 minutes** proving
- Proof size: **<200 KB** (extremely compact)

**Technical innovations:**
- **ConcatMatMul layer** for Multi-Head Attention
- Shared lookup tables for precision management
- Efficient handling of transformer operations

**Why this matters:**
- Attention mechanisms now viable
- Could apply attention to discriminators
- But: LLMs still 100× larger than our models

### ZKTorch (July 2025)

**Mira Accumulation Scheme:**
- Efficient proof composition
- Batches proofs for same block type
- **6× reduction in total proving time**

**Recursive proof aggregation:**
- Aggregates multiple proofs into single succinct proof
- Reduces proof size dramatically
- Critical for deep models

**Application to GANs:**
- Could prove each layer separately, then aggregate
- Reduces memory requirements
- But: total constraint count still matters

### Bionetta - Weights-as-Constants

**Radical optimization for client-side proving:**
- Treats all weights as **constants embedded in circuit**
- NOT signals (private inputs)
- In R1CS: multiplications by constants = **0 constraints**

**Performance impact:**
- Classical ML methods: **roughly zero constraints**
- Up to **1000-fold reduction** in proving time
- Matrix-matrix multiply (fixed matrix) = **0 constraints**

**Real-world deployment:**
- Client-side proving on mobile: **2.3 seconds**
- **175% faster** than previous version
- **10% more RAM-efficient**

**CRITICAL for our project:**
This could be the breakthrough we need for GANs!

**Application to our generator:**
```
Weights (trained params) → constants in circuit
Inputs (z + labels) → signals (private)
Result: Massive constraint reduction
```

**Trade-off:**
- Model weights hardcoded into circuit
- To update model: must recompile entire circuit
- Not suitable for frequent model updates
- Perfect for deployed generative art (fixed model)

**Why this could work:**
1. Generator has 4.3M params → all become constants
2. Only 128D noise + 10D label = 138 values as signals
3. Constraint count dominated by signal operations
4. **Could reduce 127M constraints by orders of magnitude**

**Next step:** Research Bionetta integration with EZKL

### GPU Acceleration

**Key developments:**

1. **zkDL** - First GPU-powered zkML
   - **1000-10000× speedup** in benchmarks
   - CUDA-powered backend
   - Parallelized sumcheck protocol

2. **Parallelized Sumcheck:**
   - Breaks polynomial computations into **tens of thousands of CUDA threads**
   - Custom finite field arithmetic kernels
   - **95%+ GPU memory bandwidth utilization**

3. **cuZK** - Efficient zkSNARK on GPU
   - Optimized: matrix-vector multiply, NTT, multi-scalar multiplication
   - All major operations GPU-accelerated

4. **Production status (2025):**
   - EZKL, Lagrange, zkPyTorch, Jolt: all run on CUDA
   - Current: "it runs on GPUs"
   - 2026: "optimized for GPUs" → **5-10× additional speedup**

**Timeline impact:**
- Current (2025): Minutes for our models
- 2026: Seconds for our models
- 2027: Sub-second potential

### Field Arithmetic Optimizations

**Mersenne Prime Fields:**
- Mersenne-31: p = 2^31 - 1
- Very efficient reduction: simple bitwise operations
- zkPyTorch exploring migration: **10× performance boost**
- Circle STARKs enable faster proofs

**Goldilocks Field (Plonky2):**
- p = 2^64 - 2^32 + 1
- Efficient for 64-bit systems
- ~128-bit quadratic extension

**Baby/Koala Bear:**
- BabyBear: p = 2^31 - 2^27 + 1 (Risc0)
- KoalaBear: p = 2^31 - 2^24 + 1

**Implication:**
Different proving systems use different fields. Mersenne-31 looks most promising for performance.

---

## Practical Deployment Experiences

### Real-World Constraint Counts

**From proof_chain (our baseline):**
```
Classifier (AvgPool, sequential):
- Constraints: ~4M rows
- logrows: 17
- Proving time: 45 seconds
- Status: ✅ Deployed on-chain, verified

GAN generator (DCGAN + Tanh):
- Constraints: ~128M rows
- logrows: 17
- Proving time: 3.5 minutes
- Status: ✅ Proved, verified

Stock classifier (MaxPool):
- Einsum ops: 14,360
- logrows: ~23
- Proving time: 3+ hours
- Status: ❌ Undeployable
```

**Industry benchmarks (2025):**

| System | Model | Proving Time | Notes |
|--------|-------|--------------|-------|
| zkPyTorch | VGG-16 (CIFAR-10) | 2.2s | Breakthrough performance |
| DeepProve | GPT-2 | <15 min | First LLM proof |
| Bionetta | Mobile client | 2.3s | Weights-as-constants |
| zkMIPS v1.0 | Various | 6-19× faster | vs v0.3 |
| Worldcoin | Iris recognition | <1 min | iPhone background |

### What Actually Works in Production

**Classification (PROVEN):**
- VGG-16: Production-ready
- MobileNet/EfficientNet: Optimal for ZKML
- ResNet: Needs proof aggregation
- LeNet variants: Sub-second proving

**Transformers (EMERGING):**
- GPT-2: First proof August 2025
- Attention mechanisms: Now supported
- 2026: Will be optimized

**Classical ML (MATURE):**
- Random forests: 15× faster (EZKL 2024)
- XGBoost: Production-ready
- Linear models: Near-zero constraints (Bionetta)

**GANs (NOT VIABLE):**
- Zero production deployments found
- Experimental only
- 10× gap confirmed across projects

### Common Pitfalls

**From our experiments:**

1. **Architecture complexity underestimation**
   - Assumed 4 layers sufficient
   - Reality: need 10+ for quality
   - EZKL limit: ~100 ops vs quality needs 1000+

2. **Quantization naivety**
   - Binary quantization: quality collapse
   - Need careful calibration
   - Representative data essential

3. **Operation count misconceptions**
   - Depthwise separable: doesn't help as expected
   - Skip connections: not free
   - BatchNorm: contributes to constraints

4. **Training transfer failures**
   - Knowledge distillation: fails if student too simple
   - Progressive training: needs architecture compatibility

**From EZKL troubleshooting:**

1. **UnsupportedOp:** Operation not supported by EZKL
2. **MisformedParams:** Wrong padding, kernel format, dilations
3. **VerifyError:** Shape mismatch between input.json and .onnx
4. **DimMismatch:** Tensor operand length mismatch
5. **Table Errors:** Lookup table creation failures

**Prevention strategies:**
- Test ONNX export: `torch.onnx.export(..., dynamo=True)` (PyTorch 2.5+)
- Verify shapes match calibration data
- Start with supported operations only
- Join EZKL Discord (#ezkl-support-forum)

### Production Case Studies

**zkPredictor (Upshot + Modulus):**
- NFT valuation verification
- Proves price from specific ML model on specific data
- First real ZKML product

**Ion Protocol + Modulus:**
- Risk engine for lending protocol
- Analyzes validator credit risk
- Production deployment

**Worldcoin Iris Recognition:**
- Iris code updated in ZK on iPhones
- **<1 minute** background process
- **<100 MB** peak memory
- Deployed to millions of devices

**Current state (2025):**
- ZKML overhead: 1,000,000× → 10,000× (improving)
- Models provable in **seconds** now possible
- Better tooling expected in 2026

---

## Critical Insights for Our Project

### What Works

✅ **Sequential Conv→ReLU→AvgPool** (proof_chain: 45s)
✅ **Spectral normalization** (zero inference cost)
✅ **GlobalAvgPool** (1000× better than FC)
✅ **Narrow channels** (ch=32 works with SN)
✅ **2-layer discriminators** (5M MACs, provable)
✅ **Stride-2 conv** (avoids MaxPool comparisons)

### What Doesn't Work Yet

❌ **GANs with current technology** (10× gap)
❌ **Deep generators** (>4 layers too expensive)
❌ **Wide channels** (ch=256 too many MACs)
❌ **MaxPool** (435× worse than AvgPool)
❌ **Smooth activations everywhere** (Tanh only at output)
❌ **Knowledge distillation** (student too simple)

### Critical Techniques to Try

🎯 **Bionetta weights-as-constants** (1000× potential)
🎯 **2-layer discriminators** (hybrid, nano, tiny)
🎯 **Ultra-narrow channels** (ch=16-32)
🎯 **Discriminator-only use case** (classification)
🎯 **Wait for GPU optimization** (5-10× speedup 2026)
🎯 **Mersenne-31 fields** (10× speedup potential)

### The Path Forward

**Short-term (Now - 6 months):**
1. Complete training: hybrid, nano, tiny variants
2. EZKL compilation: measure REAL constraint counts
3. Try Bionetta approach: weights-as-constants
4. Pivot to discriminator-only: classification task

**Medium-term (6-12 months):**
1. GPU optimization release: 5-10× speedup
2. Mersenne-31 migration: additional 10× potential
3. Proof aggregation: reduce memory requirements
4. Simpler data: try MNIST (3× fewer constraints)

**Long-term (1-2 years):**
1. Folding/recursion: 100× constraint reduction
2. Custom circuits: generation-specific designs
3. Hybrid approaches: prove properties, not generation
4. Technology breakthrough: GANs become viable

### Realistic Assessment

**Current capability (2025):**
- Discriminator @ 1-5M MACs: **provable**
- Generator @ 127M constraints: **possible but slow**
- End-to-end GAN training: **not viable**

**Expected capability (2026):**
- Discriminator @ 1-5M MACs: **sub-second**
- Generator @ 127M constraints: **~30 seconds** (GPU optimized)
- End-to-end GAN training: **still not viable**

**Required for GAN viability (2027+):**
- Another **10× efficiency improvement**
- Novel circuit designs for generation
- Breakthrough in ConvTranspose handling
- Or: Bionetta-style approach proves sufficient

### Our Competitive Advantage

**What we have:**
1. Real empirical data from proof_chain
2. Working EZKL pipeline
3. Multiple discriminator variants ready
4. Understanding of what actually matters

**What we learned:**
1. logrows is exponential (not linear)
2. Architecture matters 100× more than params
3. AvgPool is 435× better than MaxPool
4. Narrow channels work with spectral norm
5. 2 layers can be enough for discrimination

**What we can do now:**
1. Train ultra-minimal discriminators (in progress)
2. Compile to EZKL, get real numbers
3. Try Bionetta approach
4. Pivot to classification if needed

**Our unique position:**
We're doing the work others aren't - empirically measuring what works for GANs in ZK. Even if GANs prove non-viable, the discriminator architectures transfer to classification.

---

## Recommendations

### Immediate Actions

1. **Complete hybrid training** (running now)
   - Will tell us if 1M MACs is trainable
   - Best candidate for ZK viability

2. **Try Bionetta approach**
   - Research Bionetta integration with EZKL
   - Could be breakthrough for generator
   - Weights-as-constants = massive constraint reduction

3. **Compile best discriminator**
   - After training completes
   - Get REAL constraint count from EZKL
   - Measure actual proving time
   - Compare to proof_chain baseline

### Research Directions

1. **Discriminator as classifier**
   - Our discriminators can classify real vs fake
   - Extend to multi-class CIFAR-10 classification
   - More aligned with ZKML capabilities

2. **VAE instead of GAN**
   - Single network (no discriminator)
   - Probabilistic encoding
   - May be more ZK-friendly

3. **Custom circuits**
   - Beyond "compile neural network"
   - Leverage domain knowledge
   - Generation-specific optimizations

### Technology Watch

**Track these developments:**
- EZKL GPU optimizations (Q1-Q2 2026)
- Mersenne-31 field adoption (2026)
- Recursive SNARK maturity (2026)
- Folding/streaming for memory (2026-2027)

**Success criteria:**
- Discriminator proof: <5 seconds
- Generator proof: <1 minute
- Combined: viable for production

---

## References

### Core ZKML Resources
- [The EZKL System](https://docs.ezkl.xyz/)
- [The Definitive Guide to ZKML (2025)](https://blog.icme.io/the-definitive-guide-to-zkml-2025/)
- [EZKL GitHub Repository](https://github.com/zkonduit/ezkl)
- [Benchmarking ZKML Frameworks](https://blog.ezkl.xyz/post/benchmarks/)
- [State of EZKL: 2025](https://blog.ezkl.xyz/post/state_of_ezkl/)

### Recent Papers (2024-2026)
- [zkPyTorch: A Hierarchical Optimized Compiler](https://eprint.iacr.org/2025/535.pdf)
- [ZKML: An Optimizing System for ML Inference](https://ddkang.github.io/papers/2024/zkml-eurosys.pdf)
- [The zkML Singularity: A Comprehensive Analysis](https://academy.extropy.io/pages/articles/zkml-singularity.html)
- [Survey of ZKP-Based Verifiable ML](https://arxiv.org/html/2502.18535v1)

### Framework-Specific
- [zkPyTorch: Verifiable PyTorch](https://blog.polyhedra.network/zkpytorch/)
- [Bionetta: Ultimate Client-Side ZKML](https://rarimo.com/learning-hub/bionetta-ultimate-client-side-zkml-technical-overview-62)
- [Lagrange: DeepProve-1](https://www.lagrange.dev/blog/deepprove-1)
- [ZKTorch: Compiling ML to ZK Proofs](https://arxiv.org/html/2507.07031v1)

### GPU Acceleration
- [zkDL: Zero-Knowledge Proofs for Deep Learning](https://github.com/SafeAILab/zkDL)
- [cuZK: Accelerating Zero-Knowledge Proof](https://eprint.iacr.org/2022/1321.pdf)
- [GZKP: GPU Accelerated ZKP System](https://dl.acm.org/doi/10.1145/3575693.3575711)

### Training and Optimization
- [Zero-Knowledge Proofs of Training](https://dl.acm.org/doi/10.1145/3658644.3670316)
- [zkUnlearner: A Zero-Knowledge Framework](https://arxiv.org/html/2509.07290)
- [Spectral Normalization for GANs](https://openreview.net/pdf?id=B1QRgziT-)

### Production Deployments
- [Real World ZKML Applications](https://www.quillaudits.com/blog/ai-agents/zero-knowledge-machine-learning-zkml)
- [Worldcoin: ZKML AI Verification](https://world.org/blog/engineering/zkml-ai-thats-verifiable-private-and-right-on-your-phone)

### Field Arithmetic and Proof Systems
- [Efficient Prime Fields for ZKP](https://hackmd.io/@Voidkai/BkNX3xUZA)
- [Circle STARKs: Mersenne Primes](https://blog.zksecurity.xyz/posts/circle-starks-1/)
- [Lookup Arguments in Halo2](https://zcash.github.io/halo2/design/proving-system/lookup.html)

### Architecture Research
- [MobileNets: Efficient CNNs](https://arxiv.org/abs/1704.04861)
- [EfficientNet: Smarter Neural Networks](https://medium.com/@kdk199604/efficientnet-smarter-not-just-bigger-neural-networks-94db3e2f8699)
- [Best Practices for ONNX Export](https://towardsdatascience.com/best-practices-for-neural-network-exports-to-onnx-99f23006c1d5/)

---

## Appendix: Key Empirical Data

### From proof_chain (Our Ground Truth)

| Model | Einsum Ops | logrows | Constraints | Time | Status |
|-------|-----------|---------|-------------|------|--------|
| Classifier (AvgPool) | 33 | 17 | ~4M | 45s | ✅ Deployed |
| GAN generator | ~34 | 17 | ~128M | 3.5min | ✅ Proved |
| Classifier (MaxPool) | 14,360 | ~23 | >>4M | 3+ hours | ❌ Failed |

**Critical finding:** MaxPool → AvgPool = **435× reduction**

### From Our Discriminator Experiments

| Variant | Layers | Channels | MACs | Params | Status |
|---------|--------|----------|------|--------|--------|
| minimal | 3 | 64→128→256 | 9.8M | 371K | ⚠️ Borderline |
| dwsep | 3 | 64→128→256 (dwsep) | 1.5M | 45K | ✅ Promising |
| deep | 4 | 32→64→128→256 | 7.3M | 388K | ⚠️ Borderline |
| patch | 3 | 64→128→256 (patch) | 17.6M | 659K | ❌ Too large |
| sngan | 3 ResBlocks | 128 | 254M | 774K | ❌ Way too large |
| **tiny** | **2** | **64→128** | **5.1M** | **76K** | **✅ Safe** |
| **nano** | **2** | **32→64** | **1.4M** | **19K** | **✅ Excellent** |
| **hybrid** | **2** | **64→128 (dwsep)** | **1.0M** | **11K** | **✅ Best** |
| micro | 2 | 16→32 | 405K | 5K | ⚠️ Likely too weak |

**Critical finding:** 2 layers can reduce MACs by ~50%

### From Industry (2025 Benchmarks)

| System | Performance | Year | Significance |
|--------|-------------|------|--------------|
| zkPyTorch VGG-16 | 2.2s | 2025 | Breakthrough |
| Bionetta mobile | 2.3s | 2025 | Client-side viable |
| DeepProve GPT-2 | <15min | 2025 | First LLM |
| Worldcoin iris | <1min | 2025 | Millions deployed |

**Critical finding:** Sub-second proving is now possible (2025-2026)

---

**Document Status:** Living document, updated as new research emerges
**Last Updated:** 2026-02-10
**Next Review:** After hybrid training completes + EZKL compilation results
