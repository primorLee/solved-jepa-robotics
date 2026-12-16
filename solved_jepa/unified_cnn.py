"""Unified No-DINO Visual Expert Policy (~4.6M total params across all 177 tasks):
  - Shared 3-slot lightweight CNN encoder (4-layer Conv + GroupNorm + SpatialSoftmax keypoints + pooled feat)
  - Shared 3-layer 512-wide MLP base + shared low-rank down-projections B
  - Per-task low-rank delta (A_l, b_l): ~18K params/task (same writable format as kmn/lowrank.py)

Also provides fast contiguous JPEG-95 buffer packing/unpacking for storing 128x128 RGB frames compactly.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.io as tvio

from solved_jepa.lowrank import LowRankMLP, _prefix
from solved_jepa.vision import ConvEncoder, random_shift
from solved_jepa.writer import DeltaLayout, forward_with_delta


def pack_jpeg_frames(imgs_n_c_h_w_3, quality=95):
    """Compress uint8 tensor [N, C, H, W, 3] into a single contiguous uint8 buffer + int64 offsets [N, C, 2]."""
    imgs_cpu = imgs_n_c_h_w_3.detach().cpu().contiguous()
    N, C = imgs_cpu.shape[:2]
    # CHW per image for torchvision.io.encode_jpeg
    chw = imgs_cpu.permute(0, 1, 4, 2, 3).contiguous()
    chunks = []
    offs = torch.empty((N, C, 2), dtype=torch.int64)
    cursor = 0
    for n in range(N):
        for c in range(C):
            buf = tvio.encode_jpeg(chw[n, c], quality=quality)
            ln = buf.numel()
            offs[n, c, 0] = cursor
            offs[n, c, 1] = ln
            chunks.append(buf)
            cursor += ln
    return torch.cat(chunks) if chunks else torch.empty(0, dtype=torch.uint8), offs


def decode_jpeg_frame(jpg_buf, offs_c_2, max_cams=3, img=128):
    """Decode one frame (C <= max_cams cameras) into uint8 [max_cams, 3, H, W] and float32 cam_mask [max_cams]."""
    C = offs_c_2.shape[0]
    out = torch.zeros((max_cams, 3, img, img), dtype=torch.uint8)
    mask = torch.zeros((max_cams,), dtype=torch.float32)
    for c in range(min(C, max_cams)):
        start = int(offs_c_2[c, 0])
        ln = int(offs_c_2[c, 1])
        if ln > 0:
            im = tvio.decode_jpeg(jpg_buf[start:start + ln])
            if im.shape[1] != img or im.shape[2] != img:
                im = F.interpolate(im[None].float(), size=(img, img), mode="bilinear", align_corners=False)[0].round().clamp(0, 255).to(torch.uint8)
            out[c] = im
            mask[c] = 1.0
    return out, mask


class UnifiedCNNPolicy(nn.Module):
    """Shared 3-camera lightweight ConvEncoder+SpatialSoftmax + shared LowRankMLP base + per-task low-rank deltas."""

    def __init__(self, d_out, p_max, max_cams=3, img=128, num_kp=48, pooled=96,
                 hidden=512, rank=16, bias_delta=True, share_b=True):
        super().__init__()
        self.max_cams = max_cams
        self.img = img
        self.num_kp = num_kp
        self.pooled = pooled
        self.p_max = p_max
        self.d_out = d_out
        self.hidden = hidden
        self.rank = rank
        self.bias_delta = bias_delta
        self.share_b = share_b

        self.encs = nn.ModuleList([ConvEncoder(img=img, num_kp=num_kp, pooled=pooled) for _ in range(max_cams)])
        self.cam_dim = self.encs[0].out_dim
        self.vis_dim = max_cams * self.cam_dim
        self.mlp = LowRankMLP(self.vis_dim + p_max, d_out, hidden=hidden, rank=rank,
                              bias_delta=bias_delta, share_b=share_b)
        self.lay = DeltaLayout(self.mlp.dims, rank, bias_delta)
        self.register_buffer("p_mean", torch.zeros(p_max))
        self.register_buffer("p_std", torch.ones(p_max))

    def add_task(self, task, device=None):
        self.mlp.add_task(task, device=device)

    def encode_chw(self, imgs_chw, cam_mask, augment=False):
        """imgs_chw: [B, max_cams, 3, H, W] uint8; cam_mask: [B, max_cams] float32 -> [B, vis_dim] float32."""
        B = imgs_chw.shape[0]
        feats = []
        use_bf16 = imgs_chw.device.type == "cuda"
        for c in range(self.max_cams):
            x = imgs_chw[:, c].float().div_(255.0).sub_(0.5).div_(0.25)
            if augment:
                x = random_shift(x, pad=4)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                fc = self.encs[c](x)
            fc = fc.float() * cam_mask[:, c:c + 1]
            feats.append(fc)
        return torch.cat(feats, dim=-1)

    def forward_batch_tasks(self, group, imgs_chw, cam_mask, prop, task_delta_refs=None, augment=False, base_only=False):
        """Vectorized multi-task forward:
        imgs_chw: [G, K, max_cams, 3, H, W] uint8
        cam_mask: [G, K, max_cams] float32
        prop:     [G, K, p_max] float32 (already zero-padded to p_max)
        Returns:  [G, K, d_out] float32
        """
        G, K = imgs_chw.shape[:2]
        vis = self.encode_chw(imgs_chw.reshape(G * K, self.max_cams, 3, self.img, self.img),
                              cam_mask.reshape(G * K, self.max_cams), augment=augment).reshape(G, K, self.vis_dim)
        pn = (prop - self.p_mean) / self.p_std
        xs = torch.cat([vis, pn], dim=-1)
        if base_only:
            return self.mlp(xs)
        if task_delta_refs is not None:
            delta = {
                (kind, l): torch.stack([task_delta_refs[n][(kind, l)] for n in group])
                for kind, l, _ in self.lay.items
            }
        else:
            delta = {
                (kind, l): torch.stack([self.mlp.delta[_prefix(n) + f"{kind}{l}"] for n in group])
                for kind, l, _ in self.lay.items
            }
        return forward_with_delta(self.mlp, xs, delta)

    @torch.no_grad()
    def act(self, imgs_hwc, prop, task=None, act_dim=None):
        """Closed-loop inference for one task.
        imgs_hwc: [N, C, H, W, 3] uint8 (C <= max_cams)
        prop:     [N, P] float32 (P <= p_max)
        """
        N, C, H, W, _ = imgs_hwc.shape
        dev = imgs_hwc.device
        imgs_chw = torch.zeros((N, self.max_cams, 3, self.img, self.img), dtype=torch.uint8, device=dev)
        cam_mask = torch.zeros((N, self.max_cams), dtype=torch.float32, device=dev)
        c_use = min(C, self.max_cams)
        raw = imgs_hwc[:, :c_use].permute(0, 1, 4, 2, 3)
        if H != self.img or W != self.img:
            raw = F.interpolate(raw.reshape(N * c_use, 3, H, W).float(), size=(self.img, self.img),
                                mode="bilinear", align_corners=False).round().clamp(0, 255).to(torch.uint8)
            raw = raw.reshape(N, c_use, 3, self.img, self.img)
        imgs_chw[:, :c_use] = raw
        cam_mask[:, :c_use] = 1.0
        vis = self.encode_chw(imgs_chw, cam_mask, augment=False)
        if prop.shape[1] < self.p_max:
            prop = F.pad(prop, (0, self.p_max - prop.shape[1]))
        elif prop.shape[1] > self.p_max:
            prop = prop[:, :self.p_max]
        pn = (prop - self.p_mean) / self.p_std
        x = torch.cat([vis, pn], dim=-1)
        out = self.mlp(x, task)
        if act_dim is not None:
            out = out[:, :act_dim]
        return out.clamp(-1.0, 1.0)


def load_unified_cnn(path, dev):
    ck = torch.load(path, map_location=dev, weights_only=False)
    c = ck["config"]
    model = UnifiedCNNPolicy(
        d_out=c["d_out"], p_max=c["p_max"], max_cams=c.get("max_cams", 3),
        img=c.get("img", 128), num_kp=c.get("num_kp", 48), pooled=c.get("pooled", 96),
        hidden=c["hidden"], rank=c["rank"], bias_delta=c.get("bias_delta", True),
        share_b=c.get("share_b", True),
    ).to(dev)
    for n in ck["tasks"]:
        model.add_task(n, dev)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck["tasks"], c
