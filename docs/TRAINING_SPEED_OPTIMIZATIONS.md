# Training Speed Optimizations for ZK GANs
> How to train faster without sacrificing quality
> Date: 2026-02-10

---

## Current Bottlenecks (Identified)

From analyzing your code:

1. **Data loading**: `num_workers=0` (single-threaded)
2. **Memory transfers**: `pin_memory=False` (slow CPU→GPU)
3. **No mixed precision**: Training in FP32 (could use FP16/BF16)
4. **Progress bar overhead**: tqdm updates on every batch
5. **Sample generation**: Every 10 epochs (I/O heavy)
6. **No model compilation**: Missing torch.compile (PyTorch 2.0+)
7. **No early stopping**: Always runs 200 epochs
8. **Batch size**: Could experiment with larger batches

---

## Quick Wins (Immediate Implementation)

### 1. Parallel Data Loading (2-3× speedup)

**Current:**
```python
train_loader = DataLoader(
    train_ds, batch_size=128, shuffle=True,
    num_workers=0,  # ❌ Single-threaded
    pin_memory=False  # ❌ Slow transfers
)
```

**Optimized:**
```python
train_loader = DataLoader(
    train_ds, batch_size=128, shuffle=True,
    num_workers=4,  # ✅ 4 worker processes
    pin_memory=True,  # ✅ Pinned memory for MPS/CUDA
    persistent_workers=True  # ✅ Keep workers alive between epochs
)
```

**Expected speedup:** 2-3× on data loading
**Implementation:** One line change in `models/common.py`

---

### 2. Mixed Precision Training (1.5-2× speedup)

**Add to train_utils.py:**
```python
from torch.cuda.amp import autocast, GradScaler  # Or torch.amp for PyTorch 2.0+

def train_gan(...):
    # ... existing setup ...

    # Add mixed precision
    use_amp = device.type in ['cuda', 'mps']  # MPS supports AMP on Apple Silicon
    scaler = GradScaler() if use_amp else None

    for epoch in range(1, epochs + 1):
        for real_images, real_labels in pbar:
            # ... data loading ...

            # ── Train Discriminator with AMP ──
            opt_d.zero_grad()

            with autocast(enabled=use_amp):  # ✅ FP16 forward pass
                d_real_out = disc(real_images)
                fake_images = gen(z).detach()
                d_fake_out = disc(fake_images)
                d_loss = d_loss_hinge(d_real_out, d_fake_out)

            if scaler:
                scaler.scale(d_loss).backward()
                scaler.step(opt_d)
                scaler.update()
            else:
                d_loss.backward()
                opt_d.step()

            # Same for generator...
```

**Expected speedup:** 1.5-2× on forward/backward
**Caveat:** May need tuning for stability (some GANs sensitive to precision)

---

### 3. Torch.compile (PyTorch 2.0+, 1.3-1.8× speedup)

**Add to train_utils.py:**
```python
def train_gan(gen, disc, ...):
    # ... setup ...

    gen = gen.to(device)
    disc = disc.to(device)

    # Compile models (PyTorch 2.0+)
    if hasattr(torch, 'compile'):
        print("  Compiling models with torch.compile...")
        gen = torch.compile(gen, mode='reduce-overhead')  # or 'max-autotune'
        disc = torch.compile(disc, mode='reduce-overhead')

    # ... rest of training ...
```

**Expected speedup:** 1.3-1.8× after warmup
**Caveat:** First few iterations slower (compilation overhead)

---

### 4. Reduce Checkpoint Frequency

**Current:** Saves every 10 epochs
**Optimized:** Save every 20 or 50 epochs

```python
# In train_utils.py, around line 247
if epoch % 20 == 0 or epoch == 1:  # Changed from 10
    # ... save checkpoint ...
```

**Expected speedup:** ~2% (I/O reduction)

---

### 5. Reduce Sample Generation Frequency

**Current:** Generates samples every 10 epochs
**Optimized:** Every 20 epochs, or only at key milestones

```python
# Generate samples only at certain epochs
if epoch in [1, 10, 20, 50, 100, 150, 200]:
    # ... generate samples ...
```

**Expected speedup:** ~3-5% (matplotlib overhead eliminated)

---

### 6. Disable tqdm for Non-Interactive

**For background training:**
```python
pbar = tqdm(train_loader, desc=f"  Epoch {epoch}/{epochs}",
            leave=False, disable=True)  # ✅ Disable in background
```

**Expected speedup:** ~5-10% (no stdout I/O)

---

## Medium Effort Optimizations

### 7. Gradient Accumulation (Larger Effective Batch Size)

**Allows training with larger effective batch size without OOM:**

```python
accumulation_steps = 2  # Effective batch_size = 128 * 2 = 256

for i, (real_images, real_labels) in enumerate(pbar):
    # ... forward pass ...

    d_loss = d_loss / accumulation_steps  # Scale loss
    d_loss.backward()  # Accumulate gradients

    if (i + 1) % accumulation_steps == 0:
        opt_d.step()  # Update weights
        opt_d.zero_grad()  # Clear gradients
```

**Benefits:**
- Larger effective batch = more stable gradients
- Can reduce epochs needed for convergence
- Memory stays same (only batch_size=128 at once)

**Expected speedup:** 10-20% fewer epochs needed

---

### 8. Learning Rate Scheduling

**Add cosine annealing or warmup:**
```python
from torch.optim.lr_scheduler import CosineAnnealingLR

scheduler_g = CosineAnnealingLR(opt_g, T_max=epochs)
scheduler_d = CosineAnnealingLR(opt_d, T_max=epochs)

# After each epoch:
scheduler_g.step()
scheduler_d.step()
```

**Expected benefit:** 20-30% faster convergence (fewer epochs needed)

---

### 9. Early Stopping Based on Loss Convergence

**Stop when loss plateaus:**
```python
class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                return True  # Stop training
        else:
            self.best_loss = val_loss
            self.counter = 0
        return False

# In training loop:
early_stop = EarlyStopping(patience=20)
if early_stop(epoch_d_loss):
    print(f"  Early stopping at epoch {epoch}")
    break
```

**Expected benefit:** Stop at epoch ~120-150 instead of 200 (25-40% time saved)

---

### 10. Batch Size Tuning

**Current:** batch_size=128
**Experiment with:** 256, 512 (if memory allows)

```bash
# Test different batch sizes
python train_minimal_d.py --variant hybrid --epochs 10 --batch-size 256
```

**Larger batch:**
- Fewer iterations per epoch
- Better GPU utilization
- May need learning rate adjustment (lr × sqrt(batch_ratio))

**Expected speedup:** 1.2-1.5× with batch_size=256

---

## Advanced Optimizations

### 11. DataLoader Prefetching

**Prefetch next batches while training:**
```python
train_loader = DataLoader(
    train_ds,
    batch_size=128,
    shuffle=True,
    num_workers=4,
    pin_memory=True,
    persistent_workers=True,
    prefetch_factor=2  # ✅ Prefetch 2 batches per worker
)
```

**Expected speedup:** 5-10% (reduced waiting for data)

---

### 12. Fused Optimizer (PyTorch 2.0+)

**Use fused Adam (faster on CUDA):**
```python
opt_g = optim.Adam(gen.parameters(), lr=lr_g, betas=(beta1, beta2),
                   fused=True)  # ✅ Fused CUDA kernels
opt_d = optim.Adam(disc.parameters(), lr=lr_d, betas=(beta1, beta2),
                   fused=True)
```

**Expected speedup:** 5-15% on CUDA (not available on MPS)

---

### 13. Gradient Clipping for Stability

**Clip gradients to prevent exploding:**
```python
# After loss.backward(), before optimizer.step()
torch.nn.utils.clip_grad_norm_(gen.parameters(), max_norm=1.0)
torch.nn.utils.clip_grad_norm_(disc.parameters(), max_norm=1.0)
```

**Benefits:**
- More stable training (fewer divergences)
- Can use higher learning rates
- Faster convergence

**Expected benefit:** 10-15% fewer epochs needed

---

### 14. Channels Last Memory Format (CUDA only)

**Optimize memory layout for convolutions:**
```python
gen = gen.to(device).to(memory_format=torch.channels_last)
disc = disc.to(device).to(memory_format=torch.channels_last)

# Convert inputs too
real_images = real_images.to(memory_format=torch.channels_last)
```

**Expected speedup:** 10-20% on CUDA with conv-heavy models
**Not available:** MPS doesn't support channels_last yet

---

### 15. Distributed Data Parallel (Multiple GPUs)

**If you have multiple GPUs:**
```python
from torch.nn.parallel import DistributedDataParallel as DDP

# Wrap models
gen = DDP(gen, device_ids=[rank])
disc = DDP(disc, device_ids=[rank])
```

**Expected speedup:** Near-linear with # GPUs (2 GPUs ≈ 2× faster)

---

## Practical Implementation Guide

### Phase 1: Zero-Risk Quick Wins (Implement Now)

```python
# In models/common.py, line 214:
def get_cifar10_loaders(data_dir: str = "data", batch_size: int = 128,
                        num_workers: int = 4,  # Changed from 0
                        normalize: bool = True):
    # ...
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers,      # ✅ Parallel loading
        pin_memory=True,               # ✅ Fast transfers
        persistent_workers=True,       # ✅ Keep workers alive
        prefetch_factor=2,             # ✅ Prefetch batches
        drop_last=True
    )
    # ...
```

**Expected total speedup: 2-3×**

---

### Phase 2: Torch Compile (If PyTorch 2.0+)

```python
# In train_utils.py, after moving to device:
if hasattr(torch, 'compile'):
    gen = torch.compile(gen, mode='reduce-overhead')
    disc = torch.compile(disc, mode='reduce-overhead')
```

**Expected additional speedup: 1.3-1.8× (after warmup)**

---

### Phase 3: Mixed Precision (If Stable)

Test with small run first:
```bash
python train_minimal_d.py --variant hybrid --epochs 20 --use-amp
```

**Expected additional speedup: 1.5-2×**

---

### Phase 4: Hyperparameter Tuning

Test larger batch sizes:
```bash
# Your current GPU/MPS memory allows batch_size=256 easily
python train_minimal_d.py --variant hybrid --batch-size 256 --lr-d 4e-4
```

**Expected additional speedup: 1.2-1.5×**

---

## Combined Speedup Calculation

| Optimization | Speedup | Cumulative |
|--------------|---------|------------|
| Baseline | 1.0× | 1.0× |
| + Parallel data loading | 2.5× | 2.5× |
| + Torch.compile | 1.5× | 3.75× |
| + Mixed precision | 1.5× | 5.6× |
| + Larger batch size | 1.3× | 7.3× |
| + Early stopping (epochs) | 0.7× epochs | **~10× faster** |

**Realistic expectation:**
- Phase 1-2: **3-4× faster** (easy, safe)
- Phase 1-4: **5-7× faster** (with tuning)
- With early stopping: **10× faster** (120 epochs instead of 200)

---

## Implementation Code

### Create optimized training script:

```python
# train_minimal_d_fast.py
import torch
from torch.cuda.amp import autocast, GradScaler

def train_gan_fast(gen, disc, name, train_loader, epochs, latent_dim,
                   lr_g, lr_d, device, use_amp=True, use_compile=True):
    """Optimized training with all speed improvements."""

    # Move to device
    gen = gen.to(device)
    disc = disc.to(device)

    # Compile (PyTorch 2.0+)
    if use_compile and hasattr(torch, 'compile'):
        print("  Compiling models...")
        gen = torch.compile(gen, mode='reduce-overhead')
        disc = torch.compile(disc, mode='reduce-overhead')

    # Optimizers with fused option
    use_fused = device.type == 'cuda'
    opt_g = torch.optim.Adam(gen.parameters(), lr=lr_g,
                             betas=(0.0, 0.9), fused=use_fused)
    opt_d = torch.optim.Adam(disc.parameters(), lr=lr_d,
                             betas=(0.0, 0.9), fused=use_fused)

    # Mixed precision
    scaler = GradScaler() if use_amp else None

    # Early stopping
    early_stop = EarlyStopping(patience=20)

    # Training loop
    for epoch in range(1, epochs + 1):
        for real_images, real_labels in train_loader:
            real_images = real_images.to(device, non_blocking=True)

            # ── Discriminator ──
            opt_d.zero_grad(set_to_none=True)  # Faster than zero_grad()

            with autocast(enabled=use_amp):
                d_real_out = disc(real_images)
                z = torch.randn(real_images.size(0), latent_dim, device=device)
                fake_images = gen(z).detach()
                d_fake_out = disc(fake_images)
                d_loss = d_loss_hinge(d_real_out, d_fake_out)

            if scaler:
                scaler.scale(d_loss).backward()
                scaler.unscale_(opt_d)
                torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
                scaler.step(opt_d)
                scaler.update()
            else:
                d_loss.backward()
                torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
                opt_d.step()

            # ... generator training ...

        # Early stopping check
        if early_stop(d_loss.item()):
            print(f"Early stopping at epoch {epoch}")
            break
```

---

## Benchmarking

**Test baseline vs optimized:**

```bash
# Baseline (current)
time python train_minimal_d.py --variant nano --epochs 20

# Optimized Phase 1 (data loading)
time python train_minimal_d_fast.py --variant nano --epochs 20 --num-workers 4

# Optimized Phase 2 (+ compile)
time python train_minimal_d_fast.py --variant nano --epochs 20 --num-workers 4 --compile

# Optimized Phase 3 (+ AMP)
time python train_minimal_d_fast.py --variant nano --epochs 20 --num-workers 4 --compile --amp
```

**Expected results:**
- Baseline: ~30 minutes for 20 epochs
- Phase 1: ~12 minutes (2.5× faster)
- Phase 2: ~8 minutes (3.75× faster)
- Phase 3: ~5 minutes (6× faster)

---

## Monitoring Performance

**Add profiling to check bottlenecks:**

```python
from torch.profiler import profile, ProfilerActivity

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    # Run one epoch
    for i, (images, labels) in enumerate(train_loader):
        if i >= 10: break  # Profile first 10 batches
        # ... training step ...

print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
```

**Check:**
- Data loading time (should be <10% of total)
- Forward pass time
- Backward pass time
- Optimizer step time

---

## Platform-Specific Notes

### Apple Silicon (MPS)
- ✅ `num_workers` works
- ✅ `pin_memory` supported
- ✅ Mixed precision supported (torch 2.0+)
- ❌ `fused=True` optimizer not available
- ❌ `channels_last` not supported
- ✅ `torch.compile` works (slower than CUDA)

### CUDA
- ✅ All optimizations available
- ✅ `torch.compile` very effective
- ✅ Mixed precision mature
- ✅ Channels last for conv nets
- ✅ Fused optimizers

### CPU
- ✅ `num_workers` critical (use 4-8)
- ❌ Most GPU optimizations N/A
- ✅ `torch.compile` helps
- ⚠️ Mixed precision not beneficial

---

## Summary: What to Do Right Now

1. **Edit `models/common.py` line 232:**
   ```python
   num_workers=4, pin_memory=True, persistent_workers=True
   ```

2. **Edit `train_utils.py` after line 127:**
   ```python
   if hasattr(torch, 'compile'):
       gen = torch.compile(gen)
       disc = torch.compile(disc)
   ```

3. **Restart training:**
   ```bash
   # Kill current training (Ctrl+C)
   python train_minimal_d.py --variant hybrid --epochs 200
   ```

**Expected result:** Training completes in **~1.5 hours instead of 5 hours** (3× faster)

---

## Future Optimizations (When Frameworks Mature)

- **Flash Attention** (2026) for attention-based discriminators
- **Thunder compiler** (PyTorch) for better kernel fusion
- **CUDA graphs** for eliminating Python overhead
- **Quantization-aware training** (INT8) for even faster training
- **Neural architecture search** to find optimal discriminator automatically

---

**Status:** Ready to implement
**Priority:** Phase 1 (data loading) is critical, should do immediately
**Risk:** Low - all optimizations are standard practice
