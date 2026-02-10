"""
ZK-friendly GAN architectures for CIFAR-10.

Based on the SNGAN architecture (Miyato et al. 2018) which achieves
FID ~14-18 on CIFAR-10 — significantly better than DCGAN (~42 FID).

Key ZK-friendly properties:
  - Spectral normalization instead of BatchNorm (zero cost at inference)
  - Nearest-neighbor upsample + Conv instead of ConvTranspose2d
  - ReLU activations (cheap lookup tables in ZK circuits)
  - No batch-dependent statistics at inference time

Architecture follows SNGAN paper Table 1 (Appendix B.4) for CIFAR-10:
  Generator: ResBlock up × 3, then final conv
  Discriminator: ResBlock down × 3, then global sum pool → linear

This is unconditional for now. Conditional (cGAN) can be added later
via projection discriminator (Miyato & Koyama 2018).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm


# ─── Generator Residual Block ───────────────────────────────────────────────

class GenBlock(nn.Module):
    """Generator residual block with upsample.
    Upsample(2×) → Conv 3×3 → BN → ReLU → Conv 3×3 → BN
    + skip: Upsample(2×) → Conv 1×1

    Note: Generator uses BatchNorm (standard in SNGAN).
    BN in the generator is fine for ZK because at inference we use
    running statistics (fixed constants), not batch statistics.
    """

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.skip_conv = nn.Conv2d(in_ch, out_ch, 1, bias=False)

    def forward(self, x):
        h = x
        h = self.bn1(h)
        h = F.relu(h)
        h = F.interpolate(h, scale_factor=2, mode='nearest')
        h = self.conv1(h)
        h = self.bn2(h)
        h = F.relu(h)
        h = self.conv2(h)

        # Skip connection
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        x = self.skip_conv(x)
        return h + x


# ─── Discriminator Residual Block ────────────────────────────────────────────

class DiscBlock(nn.Module):
    """Discriminator residual block with downsample.
    ReLU → SN-Conv 3×3 → ReLU → SN-Conv 3×3 → AvgPool(2×)
    + skip: SN-Conv 1×1 → AvgPool(2×)
    """

    def __init__(self, in_ch, out_ch, downsample=True):
        super().__init__()
        self.downsample = downsample
        self.conv1 = spectral_norm(nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False))
        self.conv2 = spectral_norm(nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False))
        self.skip_conv = spectral_norm(nn.Conv2d(in_ch, out_ch, 1, bias=False))

    def forward(self, x):
        h = x
        h = F.relu(h)
        h = self.conv1(h)
        h = F.relu(h)
        h = self.conv2(h)
        if self.downsample:
            h = F.avg_pool2d(h, 2)

        # Skip connection
        x = self.skip_conv(x)
        if self.downsample:
            x = F.avg_pool2d(x, 2)
        return h + x


class DiscFirstBlock(nn.Module):
    """First discriminator block (no activation before first conv).
    SN-Conv 3×3 → ReLU → SN-Conv 3×3 → AvgPool(2×)
    + skip: AvgPool(2×) → SN-Conv 1×1
    """

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = spectral_norm(nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False))
        self.conv2 = spectral_norm(nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False))
        self.skip_conv = spectral_norm(nn.Conv2d(in_ch, out_ch, 1, bias=False))

    def forward(self, x):
        h = self.conv1(x)
        h = F.relu(h)
        h = self.conv2(h)
        h = F.avg_pool2d(h, 2)

        # Skip: pool first, then 1×1
        x = F.avg_pool2d(x, 2)
        x = self.skip_conv(x)
        return h + x


# ─── Generator ───────────────────────────────────────────────────────────────

class ZKGenerator(nn.Module):
    """SNGAN generator for 32×32 CIFAR-10 (unconditional).

    Architecture (SNGAN paper Table 1):
      z (nz) → Linear → 4×4×256
      → GenBlock(256, 256)  : 4→8
      → GenBlock(256, 256)  : 8→16
      → GenBlock(256, 256)  : 16→32
      → BN → ReLU → Conv 3×3 → Tanh

    ~4.4M params at ch=256. Can reduce ch for smaller ZK circuits.
    """

    def __init__(self, latent_dim: int = 128, ch: int = 256,
                 img_channels: int = 3):
        super().__init__()
        self.latent_dim = latent_dim
        self.ch = ch

        self.linear = nn.Linear(latent_dim, ch * 4 * 4)

        self.block1 = GenBlock(ch, ch)      # 4→8
        self.block2 = GenBlock(ch, ch)      # 8→16
        self.block3 = GenBlock(ch, ch)      # 16→32

        self.bn = nn.BatchNorm2d(ch)
        self.conv_out = nn.Conv2d(ch, img_channels, 3, padding=1, bias=False)

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, z):
        h = self.linear(z)
        h = h.view(-1, self.ch, 4, 4)
        h = self.block1(h)
        h = self.block2(h)
        h = self.block3(h)
        h = self.bn(h)
        h = F.relu(h)
        h = self.conv_out(h)
        return torch.tanh(h)


# ─── Discriminator ───────────────────────────────────────────────────────────

class ZKDiscriminator(nn.Module):
    """SNGAN discriminator for 32×32 CIFAR-10 (unconditional).

    Architecture (SNGAN paper Table 1):
      img (3, 32, 32)
      → DiscFirstBlock(3, 128)    : 32→16
      → DiscBlock(128, 128)       : 16→8
      → DiscBlock(128, 128)       : no downsample (stays 8)
      → ReLU → GlobalSumPool → SN-Linear → scalar

    All conv layers use spectral normalization.
    No BatchNorm anywhere in discriminator.
    """

    def __init__(self, img_channels: int = 3, ch: int = 128):
        super().__init__()

        self.block1 = DiscFirstBlock(img_channels, ch)   # 32→16
        self.block2 = DiscBlock(ch, ch)                   # 16→8
        self.block3 = DiscBlock(ch, ch, downsample=False)  # 8→8

        self.linear = spectral_norm(nn.Linear(ch, 1))

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, img):
        h = self.block1(img)
        h = self.block2(h)
        h = self.block3(h)
        h = F.relu(h)
        # Global sum pooling
        h = h.sum(dim=[2, 3])  # (B, ch)
        return self.linear(h)


# ─── Minimal Viable Discriminator ────────────────────────────────────────────

class MinimalDiscriminator(nn.Module):
    """Minimal discriminator designed for provable ZK circuits.

    Target: < 5M constraints, logrows ≤ 17, proving time ~30-45s.
    Grounded in proof_chain results: the ZK classifier that actually
    deployed on-chain used a similar sequential Conv→ReLU→Pool pattern
    with 33 einsum ops and proved in 45 seconds.

    Architecture:
        img (3, 32, 32)
        → SN-Conv2d(3, 64, 3, stride=2, pad=1)   → 64×16×16   ~28K MACs
        → ReLU
        → SN-Conv2d(64, 128, 3, stride=2, pad=1)  → 128×8×8    ~1.2M MACs
        → ReLU
        → SN-Conv2d(128, 256, 3, stride=2, pad=1) → 256×4×4    ~4.7M MACs
        → ReLU
        → GlobalAvgPool                            → 256
        → SN-Linear(256, 1)                        → 1

    Key properties:
        - Spectral norm on all layers (zero inference cost)
        - NO BatchNorm anywhere
        - NO skip connections / ResBlocks
        - Stride-2 conv replaces pooling (avoids MaxPool comparisons)
        - ReLU only (cheap 2-constraint lookups)
        - Raw logit output (hinge loss, no sigmoid in circuit)
        - GlobalAvgPool eliminates FC layer explosion

    Estimated constraints: ~6M MACs + ~18K activation lookups ≈ 6M total
    Estimated: logrows 17-18, proving time 30-90 seconds on CPU.
    """

    def __init__(self, img_channels: int = 3, ch: int = 64):
        super().__init__()
        self.ch = ch

        self.conv1 = spectral_norm(nn.Conv2d(img_channels, ch, 3, stride=2, padding=1, bias=False))
        self.conv2 = spectral_norm(nn.Conv2d(ch, ch * 2, 3, stride=2, padding=1, bias=False))
        self.conv3 = spectral_norm(nn.Conv2d(ch * 2, ch * 4, 3, stride=2, padding=1, bias=False))
        self.linear = spectral_norm(nn.Linear(ch * 4, 1))

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, img):
        h = F.relu(self.conv1(img))     # 64×16×16
        h = F.relu(self.conv2(h))       # 128×8×8
        h = F.relu(self.conv3(h))       # 256×4×4
        h = h.mean(dim=[2, 3])          # GlobalAvgPool → 256
        return self.linear(h)


# ─── Variant A: Depthwise Separable Discriminator ────────────────────────

class DepthwiseSeparableConv(nn.Module):
    """Depthwise separable convolution: depthwise 3×3 + pointwise 1×1.
    MobileNet-style. For a Conv(C_in, C_out, 3):
      Standard:  C_in × C_out × 9 MACs per position
      Separable: C_in × 9 + C_in × C_out MACs per position
      Ratio: ~8-9× fewer MACs when C is large.

    With spectral norm on both components.
    """
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.depthwise = spectral_norm(
            nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1,
                      groups=in_ch, bias=False)
        )
        self.pointwise = spectral_norm(
            nn.Conv2d(in_ch, out_ch, 1, bias=False)
        )

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class DepthwiseSepDiscriminator(nn.Module):
    """Discriminator using depthwise separable convolutions.

    Same topology as MinimalDiscriminator but with ~8× fewer MACs
    per conv layer. Trades per-layer expressiveness for efficiency.
    Spectral norm on both depthwise and pointwise components.

    The question: does SN compensate for the reduced per-layer capacity?
    MobileNet works for classification, but discriminators need to learn
    more subtle features. This is genuinely unknown for GAN discriminators.

    Architecture:
        img (3, 32, 32)
        → SN-Conv2d(3, 64, 3, stride=2)            → 64×16×16  (standard first layer)
        → ReLU
        → SN-DWSep(64, 128, stride=2)               → 128×8×8
        → ReLU
        → SN-DWSep(128, 256, stride=2)              → 256×4×4
        → ReLU
        → GlobalAvgPool → SN-Linear(256, 1)

    First layer stays standard conv (only 3 input channels, separable
    has no benefit at low channel counts and hurts feature extraction).

    Estimated MACs: ~1.5M (vs ~6M for MinimalDiscriminator)
    """
    def __init__(self, img_channels: int = 3, ch: int = 64):
        super().__init__()
        # First layer: standard conv (3 input channels, separable not worth it)
        self.conv1 = spectral_norm(
            nn.Conv2d(img_channels, ch, 3, stride=2, padding=1, bias=False)
        )
        # Subsequent layers: depthwise separable
        self.conv2 = DepthwiseSeparableConv(ch, ch * 2, stride=2)
        self.conv3 = DepthwiseSeparableConv(ch * 2, ch * 4, stride=2)
        self.linear = spectral_norm(nn.Linear(ch * 4, 1))
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, img):
        h = F.relu(self.conv1(img))
        h = F.relu(self.conv2(h))
        h = F.relu(self.conv3(h))
        h = h.mean(dim=[2, 3])
        return self.linear(h)


# ─── Variant B: Deeper-Narrower Discriminator ────────────────────────────

class DeeperNarrowDiscriminator(nn.Module):
    """4-layer discriminator with narrower channels.

    Hypothesis: more layers with fewer channels per layer can capture
    hierarchical features better than fewer wide layers, at similar
    total MAC cost. The extra depth gives more nonlinear decision
    boundaries (more ReLU layers) without blowing up constraint count.

    Architecture:
        img (3, 32, 32)
        → SN-Conv2d(3, 32, 3, stride=2)    → 32×16×16    ~14K MACs
        → ReLU
        → SN-Conv2d(32, 64, 3, stride=2)   → 64×8×8     ~295K MACs
        → ReLU
        → SN-Conv2d(64, 128, 3, stride=2)  → 128×4×4    ~1.2M MACs
        → ReLU
        → SN-Conv2d(128, 256, 3, stride=1, pad=1) → 256×4×4  ~4.7M MACs
        → ReLU
        → GlobalAvgPool → SN-Linear(256, 1)

    Compared to MinimalDiscriminator:
      Same final feature dim (256), similar total MACs (~6.2M)
      But 4 ReLU layers instead of 3 — more nonlinear capacity.
      First two layers are cheaper (ch=32, 64 on larger spatial dims).
    """
    def __init__(self, img_channels: int = 3, ch: int = 32):
        super().__init__()
        self.conv1 = spectral_norm(nn.Conv2d(img_channels, ch, 3, stride=2, padding=1, bias=False))
        self.conv2 = spectral_norm(nn.Conv2d(ch, ch * 2, 3, stride=2, padding=1, bias=False))
        self.conv3 = spectral_norm(nn.Conv2d(ch * 2, ch * 4, 3, stride=2, padding=1, bias=False))
        self.conv4 = spectral_norm(nn.Conv2d(ch * 4, ch * 8, 3, stride=1, padding=1, bias=False))
        self.linear = spectral_norm(nn.Linear(ch * 8, 1))
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, img):
        h = F.relu(self.conv1(img))     # 32×16×16
        h = F.relu(self.conv2(h))       # 64×8×8
        h = F.relu(self.conv3(h))       # 128×4×4
        h = F.relu(self.conv4(h))       # 256×4×4
        h = h.mean(dim=[2, 3])
        return self.linear(h)


# ─── Variant C: PatchGAN-style Discriminator ────────────────────────────

class PatchDiscriminator(nn.Module):
    """PatchGAN discriminator (Isola et al. 2017, pix2pix).

    Instead of one scalar for the whole image, outputs a grid of
    real/fake predictions. Each "patch" in the output corresponds to
    a receptive field in the input. Final loss averages over all patches.

    Why this might work for ZK:
      - NO global average pool or flatten — no FC layer at all
      - Output is a small feature map (e.g. 4×4), averaged by the loss
      - The 1×1 final conv replaces the linear layer (much cheaper)
      - Same sequential Conv→ReLU structure, just no pooling to scalar

    Proven effective in pix2pix, CycleGAN. The patch-level discrimination
    can capture texture quality better than a single global score,
    which is arguably more relevant for art provenance (local artifacts
    matter more than global composition for detecting fakes).

    Architecture:
        img (3, 32, 32)
        → SN-Conv2d(3, 64, 4, stride=2, pad=1)     → 64×16×16
        → ReLU
        → SN-Conv2d(64, 128, 4, stride=2, pad=1)    → 128×8×8
        → ReLU
        → SN-Conv2d(128, 256, 4, stride=2, pad=1)   → 256×4×4
        → ReLU
        → SN-Conv2d(256, 1, 1)                       → 1×4×4
        (output averaged in loss, not in architecture)

    Uses 4×4 kernels (PatchGAN standard) for larger receptive field.
    Estimated MACs: ~6.5M (similar to MinimalDiscriminator)
    """
    def __init__(self, img_channels: int = 3, ch: int = 64):
        super().__init__()
        self.conv1 = spectral_norm(nn.Conv2d(img_channels, ch, 4, stride=2, padding=1, bias=False))
        self.conv2 = spectral_norm(nn.Conv2d(ch, ch * 2, 4, stride=2, padding=1, bias=False))
        self.conv3 = spectral_norm(nn.Conv2d(ch * 2, ch * 4, 4, stride=2, padding=1, bias=False))
        self.conv_out = spectral_norm(nn.Conv2d(ch * 4, 1, 1, bias=False))
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)

    def forward(self, img):
        h = F.relu(self.conv1(img))     # 64×16×16
        h = F.relu(self.conv2(h))       # 128×8×8
        h = F.relu(self.conv3(h))       # 256×4×4
        return self.conv_out(h)         # 1×4×4 (patch scores)


# ─── Ultra-Minimal Variants (ZK-First Design) ────────────────────────────────

class TinyDiscriminator(nn.Module):
    """Tiny 2-layer discriminator for extreme ZK efficiency.

    Knowledge from previous runs:
      - MinimalDiscriminator (3 layers, ch=64): 9.8M MACs — borderline
      - DepthwiseSepDiscriminator (3 layers dwsep): 1.5M MACs — promising

    Hypothesis: Can we get away with just 2 conv layers?
    Removing the deepest layer (most expensive at 4×4×256) should cut
    ~40% of MACs while still providing enough hierarchy for GAN training.

    Architecture:
        img (3, 32, 32)
        → SN-Conv2d(3, 64, 3, stride=2, pad=1)   → 64×16×16   ~28K MACs
        → ReLU
        → SN-Conv2d(64, 128, 3, stride=2, pad=1) → 128×8×8    ~1.2M MACs
        → ReLU
        → GlobalAvgPool → SN-Linear(128, 1)

    Target: ~1.2M MACs, ~50K params
    Estimated: logrows 15-16, proving time ~15-20 seconds
    """
    def __init__(self, img_channels: int = 3, ch: int = 64):
        super().__init__()
        self.conv1 = spectral_norm(nn.Conv2d(img_channels, ch, 3, stride=2, padding=1, bias=False))
        self.conv2 = spectral_norm(nn.Conv2d(ch, ch * 2, 3, stride=2, padding=1, bias=False))
        self.linear = spectral_norm(nn.Linear(ch * 2, 1))
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, img):
        h = F.relu(self.conv1(img))  # 64×16×16
        h = F.relu(self.conv2(h))    # 128×8×8
        h = h.mean(dim=[2, 3])       # GlobalAvgPool → 128
        return self.linear(h)


class NanoDiscriminator(nn.Module):
    """Nano 2-layer discriminator with ultra-narrow channels.

    Pushing the limits: what if we go even narrower?
    Channel width has quadratic impact on MACs (C_in × C_out).
    At ch=32→64, we get 16× fewer MACs than ch=64→128.

    Architecture:
        img (3, 32, 32)
        → SN-Conv2d(3, 32, 3, stride=2, pad=1)  → 32×16×16   ~14K MACs
        → ReLU
        → SN-Conv2d(32, 64, 3, stride=2, pad=1) → 64×8×8     ~295K MACs
        → ReLU
        → GlobalAvgPool → SN-Linear(64, 1)

    Target: ~310K MACs, ~20K params
    Risk: May be too weak — discriminator could collapse
    Estimated: logrows 14-15, proving time ~10 seconds
    """
    def __init__(self, img_channels: int = 3, ch: int = 32):
        super().__init__()
        self.conv1 = spectral_norm(nn.Conv2d(img_channels, ch, 3, stride=2, padding=1, bias=False))
        self.conv2 = spectral_norm(nn.Conv2d(ch, ch * 2, 3, stride=2, padding=1, bias=False))
        self.linear = spectral_norm(nn.Linear(ch * 2, 1))
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, img):
        h = F.relu(self.conv1(img))  # 32×16×16
        h = F.relu(self.conv2(h))    # 64×8×8
        h = h.mean(dim=[2, 3])       # GlobalAvgPool → 64
        return self.linear(h)


class MicroDiscriminator(nn.Module):
    """Micro 2-layer discriminator at extreme compression.

    Absolute minimum: ch=16→32. This is likely too weak for training
    but establishes the lower bound for ZK constraint floor.

    Architecture:
        img (3, 32, 32)
        → SN-Conv2d(3, 16, 3, stride=2, pad=1)  → 16×16×16   ~7K MACs
        → ReLU
        → SN-Conv2d(16, 32, 3, stride=2, pad=1) → 32×8×8     ~74K MACs
        → ReLU
        → GlobalAvgPool → SN-Linear(32, 1)

    Target: ~81K MACs, ~5K params
    Expected: training failure (D too weak), but proves ZK floor
    Estimated: logrows 13-14, proving time ~5 seconds
    """
    def __init__(self, img_channels: int = 3, ch: int = 16):
        super().__init__()
        self.conv1 = spectral_norm(nn.Conv2d(img_channels, ch, 3, stride=2, padding=1, bias=False))
        self.conv2 = spectral_norm(nn.Conv2d(ch, ch * 2, 3, stride=2, padding=1, bias=False))
        self.linear = spectral_norm(nn.Linear(ch * 2, 1))
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, img):
        h = F.relu(self.conv1(img))  # 16×16×16
        h = F.relu(self.conv2(h))    # 32×8×8
        h = h.mean(dim=[2, 3])       # GlobalAvgPool → 32
        return self.linear(h)


class HybridTinyDiscriminator(nn.Module):
    """Hybrid approach: standard first conv + depthwise-separable second layer.

    Combines insights from TinyDiscriminator and DepthwiseSepDiscriminator:
      - 2 layers only (like Tiny)
      - Depthwise-separable on the expensive layer (like DWSep)

    The first layer at 32×32 → 16×16 is cheap anyway (~28K MACs).
    The second layer at 16×16 → 8×8 is where MACs explode.
    Using depthwise-separable there should give ~8× reduction.

    Architecture:
        img (3, 32, 32)
        → SN-Conv2d(3, 64, 3, stride=2, pad=1)   → 64×16×16   ~28K MACs
        → ReLU
        → SN-DWSep(64, 128, stride=2)             → 128×8×8    ~150K MACs
        → ReLU
        → GlobalAvgPool → SN-Linear(128, 1)

    Target: ~180K MACs, ~20K params
    Best of both worlds: tiny layer count + efficient convolutions
    Estimated: logrows 14-15, proving time ~12 seconds
    """
    def __init__(self, img_channels: int = 3, ch: int = 64):
        super().__init__()
        self.conv1 = spectral_norm(nn.Conv2d(img_channels, ch, 3, stride=2, padding=1, bias=False))
        self.conv2 = DepthwiseSeparableConv(ch, ch * 2, stride=2)
        self.linear = spectral_norm(nn.Linear(ch * 2, 1))
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, img):
        h = F.relu(self.conv1(img))  # 64×16×16
        h = F.relu(self.conv2(h))    # 128×8×8
        h = h.mean(dim=[2, 3])       # GlobalAvgPool → 128
        return self.linear(h)


# ─── Convenience ─────────────────────────────────────────────────────────────

def get_zk_models(latent_dim: int = 128, g_ch: int = 256, d_ch: int = 128):
    """Return ZK-optimized GAN models as a dict."""
    return {
        "generator": ZKGenerator(latent_dim=latent_dim, ch=g_ch),
        "discriminator": ZKDiscriminator(ch=d_ch),
    }


def get_minimal_models(latent_dim: int = 128, g_ch: int = 256, d_ch: int = 64):
    """Return GAN models with minimal provable discriminator.
    Generator stays full-size (SNGAN) for quality.
    Discriminator is minimal for ZK tractability."""
    return {
        "generator": ZKGenerator(latent_dim=latent_dim, ch=g_ch),
        "discriminator": MinimalDiscriminator(ch=d_ch),
    }
