# Architecture Optimization Ideas for ZK-Friendly GANs
> Brainstorming and analysis of novel architectural approaches
> Date: 2026-02-10
> Status: Theoretical exploration with practical grounding

---

## Table of Contents

1. [Constraint Reduction Through Structural Design](#constraint-reduction-through-structural-design)
2. [Activation Function Innovations](#activation-function-innovations)
3. [Novel Convolutional Patterns](#novel-convolutional-patterns)
4. [Information Flow Optimization](#information-flow-optimization)
5. [Quantization-Aware Architecture Design](#quantization-aware-architecture-design)
6. [Hybrid Classical-Neural Approaches](#hybrid-classical-neural-approaches)
7. [Proof Composition Strategies](#proof-composition-strategies)
8. [Hardware-Aware Optimizations](#hardware-aware-optimizations)
9. [Evaluation and Priority Ranking](#evaluation-and-priority-ranking)

---

## Constraint Reduction Through Structural Design

### 1. Pyramid Discriminator with Aggressive Early Pruning

**Concept:**
Instead of uniform channel progression (64→128→256), use aggressive spatial reduction early with minimal channels, then expand only at the end.

**Architecture:**
```
img (3×32×32)
→ Conv2d(3→16, k=5, s=4)          → 16×8×8    [~5K MACs]
→ ReLU
→ Conv2d(16→32, k=3, s=2)         → 32×4×4    [~74K MACs]
→ ReLU
→ Conv2d(32→128, k=3, s=1)        → 128×4×4   [~590K MACs]
→ ReLU
→ GlobalAvgPool → Linear(128→1)
```

**Rationale:**
- Large stride (s=4) immediately reduces spatial dims to 8×8
- Most of the "work" happens at low resolution (cheap)
- Final expansion to 128 channels only at 4×4 (manageable)

**Estimated MACs:** ~670K (33% of nano)

**Trade-offs:**
- May lose fine-grained spatial information with s=4
- Large kernel (k=5) increases params but captures more context
- Risk: too aggressive reduction could hurt discriminative power

**Experiments needed:**
- Compare k=5,s=4 vs k=3,s=2 at first layer
- Test if spatial information loss matters for CIFAR-10 scale

**Likelihood of success:** 60% - aggressive but theoretically sound

---

### 2. Dilated Convolution for Receptive Field Without Depth

**Concept:**
Use dilated (atrous) convolutions to increase receptive field without adding layers or downsampling operations.

**Architecture:**
```
img (3×32×32)
→ Conv2d(3→32, k=3, dilation=1, s=2)   → 32×16×16
→ ReLU
→ Conv2d(32→64, k=3, dilation=2, s=2)  → 64×8×8  (receptive field: 7×7)
→ ReLU
→ GlobalAvgPool → Linear(64→1)
```

**Rationale:**
- Dilation=2 gives receptive field of 7×7 with 3×3 kernel
- Captures more context without additional layers
- Same parameter count, larger effective receptive field

**ZK implications:**
- EZKL treats dilated conv as standard conv (same constraint pattern)
- No additional complexity vs standard conv
- Purely a modeling benefit

**Estimated MACs:** ~1.1M (similar to nano)

**Trade-offs:**
- Dilated convs can create "gridding artifacts" in standard ML
- Unclear if this matters for discrimination task
- May need hybrid: standard + dilated

**Experiments needed:**
- Test dilation=2,3,4 at different layers
- Check if artifacts affect training stability

**Likelihood of success:** 70% - low risk, potential upside

---

### 3. Single-Layer "Perceptual Hash" Discriminator

**Concept:**
Inspired by perceptual hashing - use ONE massive conv layer that directly maps 32×32→1, bypassing hierarchical structure entirely.

**Architecture:**
```
img (3×32×32)
→ Conv2d(3→1, k=32, s=1, padding=0)  → 1×1×1
(Equivalently: Linear(3×32×32 → 1) but as conv for spectral norm)
```

**Rationale:**
- Perceptual hash functions work with simple projections
- Discriminator doesn't need to "understand" - just distinguish
- Spectral norm ensures Lipschitz constraint
- Might be enough signal for generator training

**Estimated MACs:** ~3K (0.7% of micro!)

**Trade-offs:**
- Absurdly simple - probably too weak
- No hierarchical feature learning
- But: for 32×32 images, maybe direct projection works?

**Mathematical justification:**
- Discriminator learns projection W: R^(3×32×32) → R
- With spectral norm, ||W|| ≤ 1 ensures stability
- Generator optimizes to fool this projection

**Experiments needed:**
- Try k=32 (full image), k=16 (half), k=8 (quarter)
- Compare to perceptual hash functions (pHash, dHash)
- Test if generator can train at all

**Likelihood of success:** 20% - radical simplification, likely too weak but worth testing as lower bound

---

### 4. Multi-Scale Parallel Discriminator (Lightweight PatchGAN)

**Concept:**
Process image at multiple scales in parallel with separate lightweight paths, merge at end.

**Architecture:**
```
              ┌─→ Conv(3→16,s=2)→ReLU→Pool→16D ─┐
img (3×32×32)─┼─→ Conv(3→8,s=4)→ReLU→Pool→8D   ─┼→ Concat(48D) → Linear(48→1)
              └─→ Conv(3→24,s=1)→ReLU→Pool→24D ─┘

Scale 1: 32×32→16×16 (fine details)
Scale 2: 32×32→8×8   (mid-level)
Scale 3: 32×32→32×32 (global texture)
```

**Rationale:**
- PatchGAN principle: multi-scale discrimination
- Each path is extremely shallow (1 conv layer)
- Parallel = same depth as single path
- Different strides capture different frequencies

**Estimated MACs:** ~1.5M (3 paths × ~500K each)

**Trade-offs:**
- More paths = more parameters (but shallow)
- Concatenation might be expensive
- Needs careful balancing of channel counts

**ZK implications:**
- Parallel paths don't add depth (good!)
- Concatenation is free (just pointer manipulation)
- GlobalAvgPool on each path is cheap

**Experiments needed:**
- Try 2-path, 3-path, 4-path variants
- Test different stride combinations
- Measure if multi-scale helps vs single scale

**Likelihood of success:** 75% - well-motivated, proven in PatchGAN literature

---

### 5. Bottleneck Discriminator (Inverse of Generator)

**Concept:**
Mimic generator structure but inverted - aggressive compression to bottleneck, then small expansion.

**Architecture:**
```
img (3×32×32)
→ Conv2d(3→32, s=2)     → 32×16×16   [~28K MACs]
→ ReLU
→ Conv2d(32→16, s=2)    → 16×8×8     [~74K MACs]
→ ReLU
→ Conv2d(16→8, s=2)     → 8×4×4      [~18K MACs]
→ ReLU
→ Conv2d(8→32, s=1)     → 32×4×4     [~37K MACs]
→ ReLU
→ GlobalAvgPool → Linear(32→1)
```

**Rationale:**
- Compress to bottleneck (8 channels at 4×4)
- Forces network to find compact representation
- Expansion at end increases discriminative capacity
- AutoEncoder-like structure

**Estimated MACs:** ~160K (similar to hybrid)

**Trade-offs:**
- Bottleneck might lose information
- Expansion at end adds computation
- But: forces learning of compressed features

**Experiments needed:**
- Try different bottleneck sizes (4, 8, 16 channels)
- Test if information loss hurts discrimination
- Compare to monotonic expansion (standard approach)

**Likelihood of success:** 65% - theoretically interesting, needs validation

---

## Activation Function Innovations

### 6. Piecewise Linear Approximation to Smooth Functions

**Concept:**
Instead of Tanh (expensive lookup table), use multi-segment piecewise linear function.

**Mathematical form:**
```
f(x) = { -1        if x < -2
       { 0.5x      if -2 ≤ x < 2
       { 1         if x ≥ 2
```

**Rationale:**
- ReLU is piecewise linear (1 breakpoint)
- Can approximate Tanh with 2-3 breakpoints
- Each comparison = cheap (like ReLU)
- Smoother output than raw ReLU

**ZK implications:**
- Each segment = 1 comparison + 1 multiplication
- 3-segment PWL = 2 comparisons (similar to clipped ReLU)
- Much cheaper than exponential lookup table

**Implementation:**
```python
def piecewise_tanh_approx(x):
    # 3-segment approximation
    return torch.clamp(0.5 * x, -1.0, 1.0)
```

**Experiments needed:**
- Compare 2-segment, 3-segment, 5-segment
- Measure approximation error vs true Tanh
- Test if generator quality suffers

**Likelihood of success:** 80% - low-hanging fruit, easy to implement

---

### 7. Learned Activation Functions with Fixed Breakpoints

**Concept:**
Learn the slope of each segment in piecewise linear function during training, then freeze for inference.

**Architecture:**
```python
class LearnedPWL(nn.Module):
    def __init__(self, num_segments=3):
        super().__init__()
        # Learn slopes, breakpoints fixed
        self.slopes = nn.Parameter(torch.ones(num_segments))

    def forward(self, x):
        # Apply learned piecewise function
        # Breakpoints: [-2, -1, 0, 1, 2]
        ...
```

**Rationale:**
- Adapts activation to data distribution
- Training-time learning, inference-time fixed
- Similar to spectral norm philosophy

**ZK implications:**
- Frozen at inference = no runtime cost
- Just different constants in circuit
- Potentially better approximation than hand-crafted

**Experiments needed:**
- Compare learned vs fixed PWL
- Test if learning improves quality
- Measure constraint count (should be identical)

**Likelihood of success:** 70% - adds complexity but theoretically sound

---

### 8. Activation-Free Discriminator (Pure Linear)

**Concept:**
Remove ALL activations except at very end. Rely purely on spectral norm for stability.

**Architecture:**
```
img (3×32×32)
→ SN-Conv2d(3→32, s=2)    → 32×16×16
→ SN-Conv2d(32→64, s=2)   → 64×8×8
→ SN-Conv2d(64→128, s=2)  → 128×4×4
→ ReLU (only here)
→ GlobalAvgPool → Linear(128→1)
```

**Rationale:**
- ReLU creates non-linearity constraints
- Linear layers are cheaper in ZK
- Spectral norm prevents gradient explosion
- Single ReLU at end for final non-linearity

**Estimated MACs:** ~1.0M (same as nano but fewer activations)

**Trade-offs:**
- Linear discriminator = very weak
- May not provide useful gradients to generator
- But: worth testing as extreme optimization

**Mathematical analysis:**
- Three linear layers + one ReLU = 1 non-linearity
- Effectively: linear projection + thresholding
- Similar to SVM (linear + hinge)

**Experiments needed:**
- Compare to 2-ReLU, 3-ReLU versions
- Test if generator can train at all
- Measure constraint reduction

**Likelihood of success:** 30% - too aggressive, but interesting theoretical question

---

## Novel Convolutional Patterns

### 9. Octave Convolution for Frequency Separation

**Concept:**
Split feature maps into high-frequency (detail) and low-frequency (structure) components, process separately.

**Architecture principle:**
```
Input → Split into [High-res, Low-res]
High-res branch: captures fine details
Low-res branch: captures coarse structure
Merge at end
```

**Rationale:**
- Low-res branch operates at half resolution = 4× fewer MACs
- High-res branch can be narrower (fewer channels)
- Proven effective in OctConv paper (CVPR 2019)

**ZK implications:**
- Split is free (just memory view)
- Most computation in low-res = cheap
- Merge is addition = free

**Estimated savings:** 30-40% MACs vs standard conv at same capacity

**Trade-offs:**
- Added complexity in implementation
- Needs careful balancing of high/low channels
- May not be supported in EZKL directly

**Experiments needed:**
- Implement OctConv in PyTorch
- Test ONNX export (may need custom ops)
- Compare to standard conv at same MAC budget

**Likelihood of success:** 50% - high potential but implementation risk

---

### 10. Grouped Convolutions with Asymmetric Groups

**Concept:**
Use grouped convolutions (like MobileNet) but with different group sizes per layer optimized for ZK constraints.

**Architecture:**
```
img (3×32×32)
→ Conv2d(3→32, groups=1, s=2)    → 32×16×16  [standard conv, preserve info]
→ ReLU
→ Conv2d(32→64, groups=8, s=2)   → 64×8×8    [4 channels per group]
→ ReLU
→ Conv2d(64→128, groups=16, s=2) → 128×4×4   [8 channels per group]
→ ReLU
→ GlobalAvgPool → Linear(128→1)
```

**Rationale:**
- More groups = fewer connections = fewer MACs
- First layer: no grouping (preserve input information)
- Later layers: aggressive grouping (cheap)
- groups=channels = depthwise separable (extreme)

**Estimated MACs:** ~800K (20% less than hybrid)

**Trade-offs:**
- Groups reduce expressiveness
- Need to balance groups vs channels
- May hurt quality

**ZK implications:**
- EZKL supports grouped convolutions
- Same constraint pattern as standard conv, just fewer
- Direct MAC reduction

**Experiments needed:**
- Try groups=[1,4,8], [1,8,16], [1,2,4]
- Compare to depthwise separable
- Measure quality vs efficiency trade-off

**Likelihood of success:** 75% - proven technique, low risk

---

### 11. 1×1 Bottleneck Convolutions (MobileNetV2 Pattern)

**Concept:**
Use 1×1 convolutions to reduce channels before expensive 3×3 convs, then expand again.

**Architecture:**
```
img (3×32×32)
→ Conv2d(3→64, k=3, s=2)          → 64×16×16  [standard entry]
→ ReLU
→ Conv2d(64→16, k=1, s=1)         → 16×16×16  [1×1 bottleneck]
→ ReLU
→ Conv2d(16→16, k=3, s=2)         → 16×8×8    [cheap 3×3 at narrow width]
→ ReLU
→ Conv2d(16→64, k=1, s=1)         → 64×8×8    [1×1 expansion]
→ ReLU
→ GlobalAvgPool → Linear(64→1)
```

**Rationale:**
- 3×3 convs expensive at wide channels
- Compress with 1×1, apply 3×3, expand with 1×1
- Net: same output channels, fewer MACs

**MAC analysis:**
- Without bottleneck: Conv(64→64, k=3) = 36K MACs/position
- With bottleneck: Conv(64→16,k=1) + Conv(16→16,k=3) + Conv(16→64,k=1) = 2.3K MACs/position
- **16× reduction!**

**Trade-offs:**
- Adds depth (more layers)
- 1×1 convs add activations
- But: massive MAC savings

**Experiments needed:**
- Try different bottleneck ratios (1/4, 1/8, 1/16)
- Measure depth vs MAC trade-off
- Compare to inverted residual (MobileNetV2 actual)

**Likelihood of success:** 85% - proven in MobileNet, should transfer

---

### 12. Circular/Periodic Convolution for Wrap-Around

**Concept:**
Use circular padding instead of zero padding - treats image as toroidal surface.

**Rationale:**
- Eliminates edge effects
- More symmetric treatment of spatial positions
- May improve feature learning

**ZK implications:**
- Padding type doesn't affect constraint count
- Just changes which values are multiplied
- Zero additional cost

**Implementation:**
```python
x = F.pad(x, (1,1,1,1), mode='circular')  # wrap-around
x = conv(x)
```

**Trade-offs:**
- Unconventional for natural images
- May not match standard pre-training
- But: for synthetic data (GANs), might help

**Experiments needed:**
- Compare circular vs zero vs reflect padding
- Test if quality improves
- Measure training stability

**Likelihood of success:** 60% - zero cost, might help, worth trying

---

## Information Flow Optimization

### 13. Skip Connection to Final Layer (Residual Discrimination)

**Concept:**
Add skip connection from input directly to final layer, allowing discriminator to use raw pixels alongside learned features.

**Architecture:**
```
                    ┌────────────────────────┐
img (3×32×32) ──┬──→ Conv→ReLU→Conv→ReLU ──┬→ Concat → Linear(3+128→1)
                │                            │
                └──→ AvgPool(8) → 3×4×4 ────┘
```

**Rationale:**
- Discriminator can use both raw pixels and learned features
- Skip connection = addition = free in ZK
- Proven effective in ResNets

**ZK implications:**
- Skip connection = addition constraint (cheap)
- Concatenation = free
- Linear layer slightly larger (3+128 vs 128 inputs)

**Estimated overhead:** ~5% additional MACs

**Trade-offs:**
- Slightly larger final layer
- May help or hurt depending on task
- Risk: discriminator relies too much on raw pixels

**Experiments needed:**
- Compare with/without skip
- Try skip to different layers
- Measure if it improves training stability

**Likelihood of success:** 65% - low cost, potential benefit

---

### 14. Attention Pooling Instead of Global Average Pooling

**Concept:**
Learn attention weights over spatial positions instead of uniform averaging.

**Architecture:**
```
h (128×4×4)
→ Conv2d(128→1, k=1) → Sigmoid      → attention weights (1×4×4)
→ attention weights * h              → weighted features
→ Sum over spatial dims              → 128D
→ Linear(128→1)
```

**Rationale:**
- GAP treats all spatial positions equally
- Attention focuses on discriminative regions
- Proven in attention mechanisms

**ZK implications:**
- Conv2d(128→1) + Sigmoid = lookup table
- Multiplication = cheap
- Sum = free

**Estimated overhead:** ~10% additional MACs (1×1 conv + sigmoid)

**Trade-offs:**
- Sigmoid is expensive in ZK (smooth activation)
- Could use piecewise linear approximation
- May not help for small 4×4 spatial size

**Experiments needed:**
- Compare GAP vs attention pooling
- Try different attention mechanisms
- Measure if quality improves enough to justify cost

**Likelihood of success:** 55% - promising but adds complexity

---

### 15. Dense Connections Within Block (DenseNet Pattern)

**Concept:**
Within a single "block", concatenate outputs of all previous layers to current layer.

**Architecture:**
```
img (3×32×32)
→ Conv1(3→16)        → 16×16×16       (layer 1)
→ ReLU
→ Conv2([3,16]→16)   → 16×8×8         (concat input + layer1, then conv)
→ ReLU
→ Conv3([3,16,16]→16) → 16×4×4        (concat input + layer1 + layer2, then conv)
→ ReLU
→ GlobalAvgPool → Linear(16→1)
```

**Rationale:**
- DenseNet: each layer uses all previous features
- Better gradient flow
- Feature reuse reduces redundancy

**ZK implications:**
- Concatenation = free
- Convolution on concatenated input = more input channels
- Trade-off: fewer output channels but more input channels

**Estimated MACs:** Similar to standard (channels balanced differently)

**Trade-offs:**
- Memory cost increases (concatenation)
- More complex to implement
- May not help for shallow networks

**Experiments needed:**
- Test dense connections within 2-layer discriminator
- Compare to standard feedforward
- Measure if training improves

**Likelihood of success:** 60% - proven in DenseNet but may not scale down

---

## Quantization-Aware Architecture Design

### 16. Power-of-2 Channel Widths for Efficient Quantization

**Concept:**
Use only power-of-2 channel counts (16, 32, 64, 128) to align with fixed-point representations.

**Rationale:**
- Power-of-2 aligns with binary arithmetic
- Simpler fixed-point scaling
- Hardware-friendly (GPU, FPGA)

**Current architectures already use this:**
- nano: 32→64 ✓
- hybrid: 64→128 ✓
- But: could enforce strictly (no 48, 96, etc.)

**ZK implications:**
- Quantization module may optimize for power-of-2
- Alignment with field size (2^31-1, 2^64-2^32+1)
- Potential lookup table optimizations

**Experiments needed:**
- Compare ch=48 vs ch=32,64 (is non-power-of-2 worse?)
- Measure quantization error differences
- Test with different field types

**Likelihood of success:** 70% - aligns with hardware, likely helps

---

### 17. Baked-In Quantization Range (Clipped ReLU with Known Bounds)

**Concept:**
Use clipped ReLU with carefully chosen bounds that align with quantization scales.

**Architecture:**
```python
# Instead of ReLU: max(0, x)
# Use clipped ReLU: max(0, min(x, C))
# Where C = 2^b / input_scale (aligned with quantization)

class ClippedReLU(nn.Module):
    def __init__(self, max_val=6.0):  # ReLU6 standard
        super().__init__()
        self.max_val = max_val

    def forward(self, x):
        return torch.clamp(x, 0, self.max_val)
```

**Rationale:**
- Bounded activation range = smaller lookup tables
- Prevents outlier values that hurt quantization
- ReLU6 standard in mobile networks

**ZK implications:**
- Clipped ReLU = 2 comparisons (like regular ReLU)
- Known bounds = tighter lookup table
- Potential 2-4× lookup table size reduction

**Trade-offs:**
- May hurt expressiveness (clipping can lose info)
- Need to tune max_val
- But: mobile networks prove it works

**Experiments needed:**
- Try ReLU6 (max=6), ReLU4 (max=4), ReLU8 (max=8)
- Measure quality vs lookup table size
- Compare to unbounded ReLU

**Likelihood of success:** 80% - proven in quantized networks

---

### 18. Weight Normalization to Unit Scale

**Concept:**
Normalize weights to have unit Frobenius norm, ensuring consistent scale across layers.

**Implementation:**
```python
class UnitNormConv(nn.Module):
    def forward(self, x):
        w = self.weight / self.weight.norm(p='fro')
        return F.conv2d(x, w, ...)
```

**Rationale:**
- Consistent weight magnitudes across layers
- Easier quantization (all weights in similar range)
- Similar to spectral norm but simpler (Frobenius norm)

**ZK implications:**
- Normalization done at training time
- Inference uses normalized weights (constants)
- Zero runtime cost

**Trade-offs:**
- Less expressive than spectral norm (just rescaling)
- But: simpler, may quantize better
- Could combine with spectral norm

**Experiments needed:**
- Compare Frobenius norm vs spectral norm
- Measure quantization error
- Test if training stability differs

**Likelihood of success:** 70% - simpler than spectral norm, likely works

---

## Hybrid Classical-Neural Approaches

### 19. Feature Extractor + Classical Discriminator

**Concept:**
Use minimal neural network for feature extraction, then classical ML (SVM, logistic regression) for discrimination.

**Architecture:**
```
img (3×32×32)
→ Conv2d(3→32, s=4)   → 32×8×8     [neural feature extractor]
→ ReLU
→ GlobalAvgPool       → 32D features
→ [Export features, train SVM offline]

Inference:
features → SVM(W·features + b) → score
```

**Rationale:**
- Neural network extracts compact features (32D)
- SVM is linear: W·x + b (cheap in ZK)
- Training: train CNN + SVM jointly or sequentially

**ZK implications:**
- Neural feature extraction: ~200K MACs
- SVM: 32 multiplications + 1 addition
- **Total: ~200K MACs** (50% of micro!)

**Trade-offs:**
- Two-stage training more complex
- SVM may not be as expressive as neural discriminator
- But: proven effective in classical ML

**Mathematical justification:**
- SVM with RBF kernel ≈ neural network (Universal Approximation)
- Linear SVM sufficient if features are good

**Experiments needed:**
- Train CNN features, then linear SVM
- Compare to end-to-end neural discriminator
- Measure if quality degrades

**Likelihood of success:** 70% - classical ML proven, worth hybrid approach

---

### 20. Perceptual Loss Network (No Trainable Discriminator)

**Concept:**
Use fixed pretrained features (e.g., first layers of VGG) as discriminator, no training needed.

**Architecture:**
```
# Freeze pretrained VGG layers
vgg_features = torchvision.models.vgg16(pretrained=True).features[:5]
vgg_features.eval()  # freeze

# Generator loss:
real_features = vgg_features(real_images)
fake_features = vgg_features(generated_images)
loss = ||real_features - fake_features||^2
```

**Rationale:**
- Perceptual loss (Johnson et al. 2016) proven effective
- No discriminator training needed
- Fixed features = constants in ZK circuit

**ZK implications:**
- VGG layers = constants (not trained)
- Bionetta weights-as-constants approach
- **Near-zero constraints** for "discriminator"

**Trade-offs:**
- Not adversarial (just perceptual loss)
- May not generate realistic samples
- But: simpler training, much cheaper inference

**Experiments needed:**
- Train generator with perceptual loss only
- Compare quality to adversarial training
- Measure if ZK proving is feasible

**Likelihood of success:** 60% - different paradigm, may work for specific use cases

---

### 21. Ensemble of Weak Discriminators (Boosting Approach)

**Concept:**
Instead of one strong discriminator, train ensemble of ultra-weak discriminators (like AdaBoost).

**Architecture:**
```
# Each weak discriminator:
img → Conv2d(3→8, s=8) → ReLU → GAP → Linear(8→1)
[~2K MACs per weak discriminator]

# Ensemble:
D_ensemble(x) = Σ α_i * D_i(x)
[10 weak discriminators = 20K MACs total]
```

**Rationale:**
- Boosting: many weak learners = strong learner
- Each weak discriminator extremely cheap
- Ensemble in ZK = sum of circuits (linear combination)

**ZK implications:**
- 10 weak discriminators = 10× single circuit
- But: each so simple that 10× is acceptable
- Linear combination = addition = cheap

**Estimated MACs:** 10 discriminators × 2K = 20K MACs (5% of micro!)

**Trade-offs:**
- Training complexity (sequential boosting)
- Need to prove ensemble (not single model)
- May not work for GANs (adversarial training different from boosting)

**Experiments needed:**
- Train weak discriminators sequentially
- Test ensemble performance
- Measure if GAN training works with ensemble

**Likelihood of success:** 40% - interesting theory but GAN training may not align with boosting

---

## Proof Composition Strategies

### 22. Layer-wise Proof Aggregation with Recursive SNARKs

**Concept:**
Instead of proving entire discriminator in one circuit, prove each layer separately and compose proofs recursively.

**Architecture:**
```
Layer 1: Prove img → Conv1 → h1
Layer 2: Prove h1 → Conv2 → h2
Layer 3: Prove h2 → Conv3 → h3
Final: Prove h3 → GAP → Linear → score

Compose: Prove(Layer1) ∘ Prove(Layer2) ∘ Prove(Layer3) ∘ Prove(Final)
```

**Rationale:**
- Each layer proof is smaller
- Composition via recursive SNARKs (ZKTorch Mira scheme)
- Reduces memory requirements
- **6× speedup** proven in ZKTorch paper

**ZK implications:**
- Requires recursive SNARK support (2026 feature)
- More complex proving pipeline
- But: may unlock deeper models

**Trade-offs:**
- Implementation complexity high
- Needs framework support
- Overhead of proof composition

**Experiments needed:**
- Wait for EZKL recursive SNARK support
- Test layer-wise vs monolithic proof
- Measure composition overhead

**Likelihood of success:** 80% (in 2026) - proven technique, framework dependent

---

### 23. Checkpoint-Based Proving (Prove Partial Execution)

**Concept:**
Prove only critical checkpoints in computation, not every single operation.

**Example:**
```
Prove:
1. Input hash matches
2. Layer 1 output hash matches
3. Layer 3 output hash matches
4. Final output is correct

Skip proving:
- Layer 2 computation (trust it)
```

**Rationale:**
- Proving everything expensive
- Proving key checkpoints sufficient for many applications
- Reduces constraint count drastically

**ZK implications:**
- Less trustless (not fully verified)
- But: practical for certain use cases
- Massively reduces proving cost

**Trade-offs:**
- Security: must trust unproven parts
- Application-dependent (ok for some, not others)
- Hybrid approach: prove critical, trust non-critical

**Experiments needed:**
- Implement checkpoint proving
- Measure security vs efficiency trade-off
- Test user acceptance

**Likelihood of success:** 70% - depends on application requirements

---

### 24. Probabilistic Verification (Sample-Based Proving)

**Concept:**
Instead of proving entire image computation, prove random samples of positions.

**Example:**
```
Full image: 3×32×32 = 3072 pixels
Prove: 100 random pixels (3% sample)

Verify:
- Sample positions are random (committed beforehand)
- Computation correct for sampled positions
- High probability entire computation correct
```

**Rationale:**
- Statistical argument: if samples correct, likely all correct
- Reduces proving cost by ~97%
- Similar to probabilistic testing in software

**ZK implications:**
- Much smaller circuit (only sampled positions)
- Sampling mechanism must be verifiable
- Security: probabilistic, not absolute

**Trade-offs:**
- Not fully verifiable (probabilistic)
- May not be acceptable for high-stakes applications
- But: practical for many use cases

**Experiments needed:**
- Implement sampling-based proving
- Measure error rate vs sample size
- Test if 1%, 5%, 10% sampling sufficient

**Likelihood of success:** 60% - depends on security requirements

---

## Hardware-Aware Optimizations

### 25. GPU-Friendly Layer Fusion

**Concept:**
Design architecture so adjacent layers can be fused into single GPU kernel.

**Example:**
```
# Fusable:
Conv → ReLU → Conv → ReLU
[Can fuse into single kernel: ConvReLUConvReLU]

# Not fusable:
Conv → Pool → Conv → Pool
[Pool breaks fusion]
```

**Rationale:**
- Fused kernels reduce memory transfers
- GPU bandwidth = bottleneck
- ~2-3× speedup from fusion

**ZK implications:**
- Doesn't change constraint count
- But: faster proving on GPU (2026+)
- Architecture choice affects GPU efficiency

**Design principles:**
- Consecutive conv+ReLU blocks (good)
- Avoid pooling between convs (bad for fusion)
- Use stride in conv instead of separate pool

**Experiments needed:**
- Profile GPU kernel execution
- Measure fusion effectiveness
- Compare fused vs unfused architectures

**Likelihood of success:** 90% (in 2026) - hardware optimization, proven effective

---

### 26. Memory-Bandwidth Optimized Layouts

**Concept:**
Minimize memory transfers by reducing intermediate feature map sizes.

**Architecture principle:**
```
# Bad: Large intermediate activations
Conv(3→64) → 64×32×32 = 65K elements in memory
Conv(64→128) → 128×16×16 = 32K elements in memory

# Good: Aggressive early reduction
Conv(3→32, s=4) → 32×8×8 = 2K elements in memory
Conv(32→64) → 64×8×8 = 4K elements in memory
```

**Rationale:**
- Memory bandwidth bottleneck on GPU
- Smaller intermediate = fewer transfers
- Faster proving

**Measurements needed:**
- Profile memory bandwidth utilization
- Measure if constraint count correlates with memory

**Likelihood of success:** 80% - hardware optimization standard

---

### 27. Mersenne-31 Field-Optimized Arithmetic

**Concept:**
Design architecture aware of Mersenne-31 field properties (p = 2^31 - 1).

**Optimizations:**
- Keep intermediate values < 2^31 (no modular reduction)
- Use power-of-2 scales (align with field size)
- Minimize divisions (inverse expensive even in Mersenne)

**Design principles:**
```
# Good: Values stay small
Clipped ReLU(max=4.0) with scale=1024
→ Max value: 4×1024 = 4096 < 2^31

# Bad: Values can overflow
Unbounded ReLU with scale=2^20
→ Max value: could exceed 2^31
```

**Rationale:**
- Field-specific optimizations matter
- Mersenne-31: **10× speedup potential** (zkPyTorch roadmap)
- Architecture should exploit field properties

**Experiments needed:**
- Wait for EZKL Mersenne-31 support
- Test field-aware quantization
- Measure speedup vs Goldilocks field

**Likelihood of success:** 85% (in 2026) - field arithmetic fundamental

---

## Evaluation and Priority Ranking

### High Priority (Should Implement Soon)

**Tier S - Very High Impact, Low Risk:**
1. ✅ **Piecewise Linear Approximation to Tanh** (#6)
   - Easy to implement, clear benefit
   - Action: Replace Tanh with clipped linear

2. ✅ **Clipped ReLU with Known Bounds** (#17)
   - ReLU6 proven, zero risk
   - Action: Test ReLU6 vs unbounded

3. ✅ **1×1 Bottleneck Convolutions** (#11)
   - MobileNetV2 proven, 16× MAC reduction
   - Action: Add bottleneck variant

4. ✅ **Grouped Convolutions** (#10)
   - Low risk, proven technique
   - Action: Test groups=[1,4,8] variant

**Tier A - High Impact, Medium Risk:**
5. ⚠️ **Multi-Scale Parallel Discriminator** (#4)
   - PatchGAN proven, well-motivated
   - Action: Implement 3-path variant

6. ⚠️ **Pyramid Discriminator** (#1)
   - Aggressive but theoretically sound
   - Action: Test s=4 first layer

7. ⚠️ **Dilated Convolutions** (#2)
   - Same cost, more receptive field
   - Action: Try dilation=2 in layer 2

8. ⚠️ **Feature Extractor + SVM** (#19)
   - Hybrid approach, proven separately
   - Action: Train CNN features + linear SVM

---

### Medium Priority (Worth Exploring)

**Tier B - Medium Impact, Low Risk:**
9. 🔬 **Bottleneck Discriminator** (#5)
   - Interesting structure, needs validation
   - Action: Test 8-channel bottleneck

10. 🔬 **Skip Connection to Final** (#13)
    - Low cost, might help
    - Action: Add skip from input to final layer

11. 🔬 **Circular Padding** (#12)
    - Zero cost, might improve symmetry
    - Action: One-line change, easy test

12. 🔬 **Power-of-2 Channels** (#16)
    - Already doing this, formalize
    - Action: Strictly enforce powers of 2

**Tier C - Medium Impact, Medium Risk:**
13. 🧪 **Octave Convolution** (#9)
    - High potential, implementation risk
    - Action: Check ONNX export support first

14. 🧪 **Attention Pooling** (#14)
    - Proven in attention, adds cost
    - Action: Test with PWL sigmoid

15. 🧪 **Dense Connections** (#15)
    - DenseNet proven, may not scale down
    - Action: Test on 2-layer discriminator

---

### Low Priority (Research Questions)

**Tier D - Speculative, High Risk:**
16. 💭 **Single-Layer Perceptual Hash** (#3)
    - Radical, likely too weak
    - Action: Quick test as lower bound

17. 💭 **Activation-Free Discriminator** (#8)
    - Interesting theory, probably fails
    - Action: Test if generator can train

18. 💭 **Learned PWL Activations** (#7)
    - Adds complexity, unclear benefit
    - Action: Defer until basic PWL tested

19. 💭 **Perceptual Loss Network** (#20)
    - Different paradigm, not adversarial
    - Action: Separate experiment track

20. 💭 **Ensemble of Weak Discriminators** (#21)
    - Boosting may not apply to GANs
    - Action: Theoretical question for paper

---

### Future Tech (Wait for Framework Support)

**Tier F - Requires 2026+ Technology:**
21. 🚀 **Layer-wise Proof Aggregation** (#22)
    - Requires recursive SNARKs
    - Action: Wait for EZKL support

22. 🚀 **GPU-Friendly Layer Fusion** (#25)
    - Requires GPU optimization
    - Action: Wait for EZKL GPU release

23. 🚀 **Mersenne-31 Optimizations** (#27)
    - Requires field migration
    - Action: Wait for zkPyTorch/EZKL Mersenne support

24. 🚀 **Checkpoint-Based Proving** (#23)
    - Framework feature needed
    - Action: Track EZKL roadmap

25. 🚀 **Probabilistic Verification** (#24)
    - Research question, security trade-off
    - Action: Academic exploration

---

## Implementation Roadmap

### Phase 1 (Immediate - This Week)
**Goal: Low-hanging fruit with proven techniques**

1. Implement **Clipped ReLU (ReLU6)** (#17)
   - Replace unbounded ReLU with ReLU6
   - Test on hybrid/nano/tiny variants
   - Expected: 2-4× lookup table reduction

2. Implement **Piecewise Linear Tanh** (#6)
   - Replace generator Tanh with PWL approximation
   - Test quality vs constraint count
   - Expected: 5-10× activation cost reduction

3. Add **Grouped Conv variant** (#10)
   - Create `GroupedDiscriminator(groups=[1,4,8])`
   - Profile MACs
   - Expected: 20% MAC reduction vs nano

---

### Phase 2 (Next 2 Weeks)
**Goal: Novel architectures with high potential**

4. Implement **1×1 Bottleneck** (#11)
   - Create `BottleneckDiscriminator` with MobileNetV2 pattern
   - Expected: 50% MAC reduction vs nano

5. Implement **Multi-Scale Parallel** (#4)
   - Create `MultiScaleDiscriminator` with 3 paths
   - Expected: Better quality at same MAC budget

6. Implement **Pyramid Discriminator** (#1)
   - Create `PyramidDiscriminator` with s=4 first layer
   - Expected: 30-40% MAC reduction vs nano

7. Test **Dilated Convolutions** (#2)
   - Add dilation=2 to layer 2 in nano
   - Expected: Better receptive field, same cost

---

### Phase 3 (Next Month)
**Goal: Hybrid and advanced techniques**

8. Implement **Feature Extractor + SVM** (#19)
   - Train CNN features → linear SVM
   - Expected: 50% cost of micro discriminator

9. Implement **Bottleneck Discriminator** (#5)
   - Compression → bottleneck → expansion
   - Expected: Unique architecture, worth testing

10. Test **Skip Connections** (#13)
    - Add input→final skip to best variant
    - Expected: 5% overhead, potential quality gain

---

### Phase 4 (Longer Term)
**Goal: Experimental and speculative**

11. Implement **Octave Convolution** (#9)
    - If ONNX export works
    - Expected: 30-40% savings

12. Test **Attention Pooling** (#14)
    - With PWL sigmoid
    - Expected: 10% overhead, potential gain

13. Research track: **Ensemble**, **Perceptual**, **Probabilistic**
    - Separate experiments
    - Academic interest

---

## Success Metrics

**For each new architecture, measure:**

1. **MACs** (via profiling): Target < 1M
2. **Params**: Track but secondary to MACs
3. **Training stability**: D(real), D(fake) curves
4. **Sample quality**: Visual inspection at epoch 50, 100
5. **Mode coverage**: Count distinct object types
6. **EZKL constraint count**: Actual measurements (Phase 2+)
7. **Proving time**: Real benchmarks (Phase 3+)

**Success criteria:**
- ✅ Trains successfully (no collapse, no divergence)
- ✅ Visual quality ≥ nano by epoch 100
- ✅ MACs < 1M (ideally < 500K)
- ✅ EZKL constraint count < 4M (proof_chain baseline)
- ✅ Proving time < 45 seconds (proof_chain baseline)

---

## Conclusion

This document explores **27 architectural optimization ideas** ranging from proven techniques to speculative research questions.

**Key themes:**
1. **Structural efficiency**: Reduce layers, narrow channels, aggressive early compression
2. **Activation optimization**: Piecewise linear, clipped bounds, field-aware
3. **Convolutional patterns**: Bottlenecks, grouping, dilation, multi-scale
4. **Information flow**: Skip connections, attention, dense connections
5. **Hybrid approaches**: Classical ML, perceptual loss, ensembles
6. **Proof strategies**: Recursive composition, checkpoints, probabilistic
7. **Hardware awareness**: GPU fusion, memory bandwidth, field arithmetic

**Immediate actions (Tier S):**
- Implement ReLU6, PWL Tanh, 1×1 bottlenecks, grouped convolutions
- Expected: 20-50% MAC reduction with proven techniques

**High-potential explorations (Tier A):**
- Multi-scale parallel, pyramid with s=4, dilated conv, feature+SVM
- Expected: Novel architectures competitive with nano/hybrid

**Future opportunities (2026+):**
- Recursive SNARKs, GPU optimization, Mersenne-31 fields
- Expected: 10-100× additional improvements

The path from 9.8M MACs (minimal) → 1.0M (hybrid) → 500K (targets here) → 100K (future) is achievable through principled architecture design informed by ZK constraint realities.

---

**Status:** Living document
**Next update:** After Phase 1 implementations complete
**Date:** 2026-02-10
