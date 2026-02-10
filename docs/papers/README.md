# Papers

LaTeX sources for formalized writeups related to this project.

## Contents

### `zkml-architectures.tex`
**ZK-Friendly Neural Network Architectures for Verifiable Generative and Discriminative Models**

11-page whitepaper covering:
- Plonkish arithmetization cost model (Halo2/EZKL)
- Operation tier ranking (free → extremely expensive in ZK circuits)
- Concrete ZK-optimized architectures with pseudocode (classifier, generator, discriminator)
- Parameter count tables across resolutions 16×16 → 256×256
- Non-linear constraint analysis with benchmark data
- Proving time estimates (CPU, GPU-accelerated, next-gen 2026)
- Application to verifiable generative art provenance
- Frontier comparison: ZK-optimized pushes max provable resolution up one step at every time budget

**Building:**
```bash
# Requires a LaTeX distribution (texlive, mactex, etc.)
cd papers/
pdflatex zkml-architectures.tex
pdflatex zkml-architectures.tex  # run twice for TOC
```

The compiled PDF was previously generated and is also available at `../outputs/` if present.

## Adding New Papers

This directory is for any formalized LaTeX documents produced during this research. Future candidates:
- Phase 2 empirical results (actual constraint counts, proving benchmarks)
- Proof composition protocol specification (GAN→Classifier KZG linking)
- Quantization-aware training results and accuracy/constraint trade-off curves
