"""
Shared utilities for model analysis and data loading.
"""
import torch
import torch.nn as nn
import os
import tarfile
import pickle
import warnings
import numpy as np


def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_parameters_by_layer(model: nn.Module) -> dict:
    """Count parameters per named layer."""
    layer_params = {}
    for name, param in model.named_parameters():
        if param.requires_grad:
            layer_params[name] = param.numel()
    return layer_params


def model_summary(model: nn.Module, input_shape: tuple = None) -> str:
    """Print model summary with parameter counts."""
    lines = []
    total = 0
    lines.append(f"{'Layer':<40} {'Params':>10}")
    lines.append("-" * 52)
    for name, param in model.named_parameters():
        if param.requires_grad:
            n = param.numel()
            total += n
            lines.append(f"{name:<40} {n:>10,}")
    lines.append("-" * 52)
    lines.append(f"{'TOTAL':<40} {total:>10,}")

    if input_shape is not None:
        try:
            from torch.utils.flop_counter import FlopCounterMode
            x = torch.randn(1, *input_shape)
            with FlopCounterMode(model, display=False) as fcm:
                model(x)
            total_flops = fcm.get_total_flops()
            lines.append(f"{'FLOPs':<40} {total_flops:>10,}")
        except Exception:
            pass

    return "\n".join(lines)


def estimate_mac_count(model: nn.Module, input_shape: tuple) -> int:
    """Estimate multiply-accumulate operations for a forward pass.
    This is a rough proxy for ZK constraint count for linear operations."""
    macs = 0
    hooks = []

    def hook_fn(module, inp, out):
        nonlocal macs
        if isinstance(module, nn.Conv2d):
            # MACs = out_h * out_w * out_c * (k_h * k_w * in_c)
            batch, out_c, out_h, out_w = out.shape
            k_h, k_w = module.kernel_size
            in_c = module.in_channels // module.groups
            macs += out_h * out_w * out_c * k_h * k_w * in_c
        elif isinstance(module, nn.Linear):
            macs += module.in_features * module.out_features

    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            hooks.append(m.register_forward_hook(hook_fn))

    x = torch.randn(1, *input_shape)
    with torch.no_grad():
        model(x)

    for h in hooks:
        h.remove()

    return macs


def count_nonlinear_activations(model: nn.Module, input_shape: tuple) -> int:
    """Count total activation elements passing through nonlinear layers.
    This is the dominant factor for lookup table cost in Plonkish circuits."""
    activation_count = 0
    hooks = []

    def hook_fn(module, inp, out):
        nonlocal activation_count
        activation_count += out.numel()

    for m in model.modules():
        if isinstance(m, (nn.ReLU, nn.LeakyReLU, nn.Sigmoid, nn.Tanh,
                          nn.GELU, nn.ReLU6)):
            hooks.append(m.register_forward_hook(hook_fn))

    x = torch.randn(1, *input_shape)
    with torch.no_grad():
        model(x)

    for h in hooks:
        h.remove()

    return activation_count


def count_normalization_ops(model: nn.Module) -> dict:
    """Count normalization layers by type — these are the ZK-hostile ops."""
    norm_counts = {
        "BatchNorm": 0,
        "LayerNorm": 0,
        "InstanceNorm": 0,
        "GroupNorm": 0,
        "SpectralNorm": 0,  # Free at inference — train-time only
    }
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            norm_counts["BatchNorm"] += 1
        elif isinstance(m, nn.LayerNorm):
            norm_counts["LayerNorm"] += 1
        elif isinstance(m, (nn.InstanceNorm1d, nn.InstanceNorm2d)):
            norm_counts["InstanceNorm"] += 1
        elif isinstance(m, nn.GroupNorm):
            norm_counts["GroupNorm"] += 1
    # SpectralNorm is a parametrization, check weight parametrizations
    for m in model.modules():
        if hasattr(m, "parametrizations"):
            for key in m.parametrizations:
                for p in m.parametrizations[key]:
                    if "SpectralNorm" in type(p).__name__:
                        norm_counts["SpectralNorm"] += 1
    return norm_counts


# ─── CIFAR-10 Data Loading ───────────────────────────────────────────────────

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


def load_cifar10_raw(data_dir: str = "data"):
    """Load CIFAR-10 from the Python pickle format.
    Expects data_dir to contain cifar-10-batches-py/ (extracted tarball).
    Returns (train_images, train_labels, test_images, test_labels)
    where images are float32 [N, 3, 32, 32] in [0, 1] and labels are int64 [N].
    """
    batch_dir = os.path.join(data_dir, "cifar-10-batches-py")

    if not os.path.exists(batch_dir):
        tar_path = os.path.join(data_dir, "cifar-10-python.tar.gz")
        if os.path.exists(tar_path):
            print(f"Extracting {tar_path}...")
            with tarfile.open(tar_path, "r:gz") as tar:
                tar.extractall(path=data_dir)
        else:
            raise FileNotFoundError(
                f"CIFAR-10 not found. Download to {tar_path} from:\n"
                f"  https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
            )

    # Load training batches
    train_images = []
    train_labels = []
    # suppress NumPy 2.4 VisibleDeprecationWarning from legacy CIFAR-10 pickles
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)

        for i in range(1, 6):
            path = os.path.join(batch_dir, f"data_batch_{i}")
            with open(path, "rb") as f:
                batch = pickle.load(f, encoding="bytes")
            train_images.append(batch[b"data"])
            train_labels.extend(batch[b"labels"])

        # Load test batch
        path = os.path.join(batch_dir, "test_batch")
        with open(path, "rb") as f:
            batch = pickle.load(f, encoding="bytes")

    train_images = np.concatenate(train_images, axis=0)
    train_images = train_images.reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
    train_labels = np.array(train_labels, dtype=np.int64)
    test_images = batch[b"data"].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
    test_labels = np.array(batch[b"labels"], dtype=np.int64)

    return train_images, train_labels, test_images, test_labels


class CIFAR10Dataset(torch.utils.data.Dataset):
    """Simple CIFAR-10 dataset from raw numpy arrays."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, transform=None):
        self.images = torch.from_numpy(images)  # [N, 3, 32, 32] float32
        self.labels = torch.from_numpy(labels)   # [N] int64
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = self.images[idx]
        label = self.labels[idx]
        if self.transform:
            img = self.transform(img)
        return img, label


def get_cifar10_loaders(data_dir: str = "data", batch_size: int = 128,
                        num_workers: int = 4, normalize: bool = True):
    """Get train/test DataLoaders for CIFAR-10.
    If normalize=True, images are shifted to [-1, 1] (standard for GANs).
    Otherwise [0, 1].

    Default num_workers=4 for parallel data loading (2-3× speedup).
    """
    train_images, train_labels, test_images, test_labels = load_cifar10_raw(data_dir)

    if normalize:
        # Shift to [-1, 1]
        train_images = train_images * 2.0 - 1.0
        test_images = test_images * 2.0 - 1.0

    train_ds = CIFAR10Dataset(train_images, train_labels)
    test_ds = CIFAR10Dataset(test_images, test_labels)

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers,
        pin_memory=True,              # Fast CPU→GPU transfer
        persistent_workers=True if num_workers > 0 else False,  # Keep workers alive
        prefetch_factor=2 if num_workers > 0 else None,  # Prefetch batches
        drop_last=True
    )
    test_loader = torch.utils.data.DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False
    )
    return train_loader, test_loader
