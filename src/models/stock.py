"""
Stock (baseline) neural network architectures for CIFAR-10.

GAN architectures follow the DCGAN paper (Radford et al. 2016) closely:
  - All-convolutional (no FC hidden layers)
  - ConvTranspose2d for generator upsampling
  - Strided Conv2d for discriminator downsampling
  - BatchNorm in both G and D (except first D layer, last G layer)
  - ReLU in G, LeakyReLU(0.2) in D
  - bias=False on all conv layers (BN handles shift)
  - Weight init: Normal(0, 0.02) for conv, Normal(1.0, 0.02) for BN

Unconditional — no class labels. Expected FID ~42 on CIFAR-10.
These use ZK-hostile operations to establish a quality baseline.
"""
import torch
import torch.nn as nn


# ─── Weight Initialization ──────────────────────────────────────────────────

def weights_init_dcgan(m):
    """DCGAN weight initialization: Normal(0, 0.02) for conv, Normal(1, 0.02) for BN."""
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find("BatchNorm") != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


# ─── Classifier ──────────────────────────────────────────────────────────────

class StockClassifier(nn.Module):
    """Standard CIFAR-10 classifier with BatchNorm and MaxPool.
    Conv→BN→ReLU→MaxPool blocks, flatten→dense head.
    ~180K params at channels [32, 64, 128, 256].
    """

    def __init__(self, num_classes: int = 10, in_channels: int = 3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 2 * 2, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.head(x)
        return x


# ─── GAN Generator ──────────────────────────────────────────────────────────

class StockGenerator(nn.Module):
    """Unconditional DCGAN generator for 32×32 CIFAR-10.

    z (nz,1,1) → ConvTranspose blocks → (3,32,32)
    Channel progression: ngf*4 → ngf*2 → ngf → 3
    At ngf=64: 256 → 128 → 64 → 3
    """

    def __init__(self, latent_dim: int = 100, img_channels: int = 3, ngf: int = 64):
        super().__init__()
        self.latent_dim = latent_dim

        self.main = nn.Sequential(
            # (nz, 1, 1) → (ngf*4, 4, 4)
            nn.ConvTranspose2d(latent_dim, ngf * 4, 4, 1, 0, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),

            # (ngf*4, 4, 4) → (ngf*2, 8, 8)
            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),

            # (ngf*2, 8, 8) → (ngf, 16, 16)
            nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),

            # (ngf, 16, 16) → (3, 32, 32)
            nn.ConvTranspose2d(ngf, img_channels, 4, 2, 1, bias=False),
            nn.Tanh(),
        )

        self.apply(weights_init_dcgan)

    def forward(self, z):
        x = z.unsqueeze(-1).unsqueeze(-1)  # (B, nz) → (B, nz, 1, 1)
        return self.main(x)


# ─── GAN Discriminator ──────────────────────────────────────────────────────

class StockDiscriminator(nn.Module):
    """Unconditional DCGAN discriminator for 32×32 CIFAR-10.

    (3, 32, 32) → Conv blocks → (1, 1, 1) → scalar
    Channel progression: ndf → ndf*2 → ndf*4 → 1
    At ndf=64: 64 → 128 → 256 → 1
    """

    def __init__(self, img_channels: int = 3, ndf: int = 64):
        super().__init__()

        self.main = nn.Sequential(
            # (3, 32, 32) → (ndf, 16, 16)
            nn.Conv2d(img_channels, ndf, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),

            # (ndf, 16, 16) → (ndf*2, 8, 8)
            nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),

            # (ndf*2, 8, 8) → (ndf*4, 4, 4)
            nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),

            # (ndf*4, 4, 4) → (1, 1, 1)
            nn.Conv2d(ndf * 4, 1, 4, 1, 0, bias=False),
        )

        self.apply(weights_init_dcgan)

    def forward(self, img):
        return self.main(img).view(-1, 1)


# ─── Convenience ─────────────────────────────────────────────────────────────

def get_stock_models(num_classes: int = 10, latent_dim: int = 100):
    """Return all stock models as a dict."""
    return {
        "classifier": StockClassifier(num_classes=num_classes),
        "generator": StockGenerator(latent_dim=latent_dim),
        "discriminator": StockDiscriminator(),
    }
