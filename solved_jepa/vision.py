"""Core visual encoder primitives for solved-jepa-robotics.

Provides a lightweight 4-layer GroupNorm CNN with SpatialSoftmax keypoint pooling,
DrQ-style random shift augmentation, and a standalone single-task VisionPolicy baseline.
Pure PyTorch with zero external simulator dependencies.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialSoftmax(nn.Module):
    """Expected 2D image coordinates of `num_kp` learned spatial attention maps."""

    def __init__(self, channels: int, h: int, w: int, num_kp: int):
        super().__init__()
        self.kp = nn.Conv2d(channels, num_kp, 1)
        ys, xs = torch.meshgrid(
            torch.linspace(-1.0, 1.0, h),
            torch.linspace(-1.0, 1.0, w),
            indexing="ij",
        )
        self.register_buffer("pos", torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=0))

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        attn = F.softmax(self.kp(f).flatten(2), dim=-1)  # [B, K, H*W]
        return torch.einsum("bkn,cn->bkc", attn, self.pos).flatten(1)  # [B, 2K]


class ConvEncoder(nn.Module):
    """4-layer Conv + GroupNorm + ReLU encoder with SpatialSoftmax keypoints and global pooling."""

    def __init__(self, img: int = 128, num_kp: int = 32, pooled: int = 64):
        super().__init__()

        def block(cin: int, cout: int, stride: int):
            return [
                nn.Conv2d(cin, cout, 3, stride, 1),
                nn.GroupNorm(8, cout),
                nn.ReLU(inplace=True),
            ]

        self.net = nn.Sequential(
            *block(3, 32, 2),
            *block(32, 64, 2),
            *block(64, 128, 2),
            *block(128, 128, 1),
        )
        s = img // 8
        self.ss = SpatialSoftmax(128, s, s, num_kp)
        self.pool = nn.Linear(128, pooled)
        self.out_dim = 2 * num_kp + pooled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.net(x)
        return torch.cat([self.ss(f), self.pool(f.mean((2, 3)))], dim=-1)


def random_shift(x: torch.Tensor, pad: int = 4) -> torch.Tensor:
    """DrQ-style shift augmentation translating each image by up to +/-`pad` pixels."""
    n, _, h, w = x.shape
    x = F.pad(x, (pad,) * 4, mode="replicate")
    eps = 1.0 / (h + 2 * pad)
    ar = torch.linspace(-1.0 + eps, 1.0 - eps, h + 2 * pad, device=x.device)[:h]
    ys, xs = torch.meshgrid(ar, ar, indexing="ij")
    base = torch.stack([xs, ys], dim=-1)[None].expand(n, h, w, 2)
    shift = (
        torch.randint(0, 2 * pad + 1, (n, 1, 1, 2), device=x.device).float()
        * (2.0 / (h + 2 * pad))
    )
    return F.grid_sample(x, base + shift, padding_mode="zeros", align_corners=False)


class VisionPolicy(nn.Module):
    """Single-task multi-camera CNN + proprioception policy baseline."""

    def __init__(
        self,
        n_cams: int,
        prop_dim: int = 18,
        act_dim: int = 7,
        img: int = 128,
        num_kp: int = 32,
        hidden: int = 512,
    ):
        super().__init__()
        self.enc = nn.ModuleList([ConvEncoder(img, num_kp) for _ in range(n_cams)])
        feat = sum(e.out_dim for e in self.enc) + prop_dim
        self.head = nn.Sequential(
            nn.Linear(feat, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, act_dim),
        )
        self.register_buffer("prop_mean", torch.zeros(prop_dim))
        self.register_buffer("prop_std", torch.ones(prop_dim))

    def forward(
        self,
        imgs: torch.Tensor,
        prop: torch.Tensor,
        augment: bool = False,
    ) -> torch.Tensor:
        """imgs: [B, n_cams, H, W, 3] uint8; prop: [B, prop_dim] float32."""
        x = imgs.permute(0, 1, 4, 2, 3).float().div_(255.0).sub_(0.5).div_(0.25)
        feats = []
        for i, enc in enumerate(self.enc):
            xi = x[:, i]
            feats.append(enc(random_shift(xi) if augment else xi))
        feats.append((prop - self.prop_mean) / self.prop_std)
        return self.head(torch.cat(feats, dim=-1))
