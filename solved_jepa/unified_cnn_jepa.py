"""Upgraded 2-Frame + Action-Conditioned JEPA (Static & Tangent-Bundle Delta-z) + SIGReg + SADL
Unified No-DINO Visual Expert Policy:
  - Shared 3-slot ConvEncoderMultiFrame (4-layer Conv + GroupNorm + ReLU + SpatialSoftmax + pooled head),
    accepting in_ch = 3 (history=1) or in_ch = 6 (history=2: stacked [prev_rgb, curr_rgb], +2,592 params total)
  - Shared 3-layer 512-wide LowRankMLP base + shared down-projections B + per-task low-rank deltas (~18K/task)
  - Training-only ACJepaAux module (strictly EXCLUDED from deployment weights -> 0 extra inference params):
      * jepa_mode="delta" (Tangent-Bundle Delta-z AC-JEPA, open_solved_jepa):
          - Online projector Z_t = proj(H_t) (576 -> 256) + EMA target_encs & target_proj
          - Target delta dz_target = sg(Z_{t+k}^{ema} - Z_t^{ema}) (cancels static simulator backgrounds!)
          - Predictor g_phi(Z_t, p_t, a_t) -> dz_pred minimizing Smooth-L1/MSE + cosine alignment (masked by fut_valid)
      * jepa_mode="static" (vanilla AC-JEPA):
          - EMA target_encs with per-camera LayerNorm + predictor g_phi(H_t, p_t, a_t) -> z_hat_{t+k}
      * Demand Regularizer (SIGReg / Isotropic Variance + Covariance + 1D Gaussian QQ) on projected Z_t
      * SADL (Supply And Demand Loss, zju3dv/SADL) one-sided log-deficit supply penalty directly on CNN encoder H_t
        vs detached projector demand Z_t: L_sadl = relu(log(q.detach() + eps) - log(k + eps))^2, k = min(k_exc, k_tr)
  - Consistent DrQ random_shift across stacked frames (and across t and t+k so relative motion is exact)
  - FrameHistoryBuffer for closed-loop evaluation matching training's per-task prev_stride exactly
"""

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from solved_jepa.lowrank import LowRankMLP, _prefix
from solved_jepa.unified_cnn import decode_jpeg_frame, pack_jpeg_frames  # re-exported for convenience
from solved_jepa.vision import SpatialSoftmax
from solved_jepa.writer import DeltaLayout, forward_with_delta


def sample_drq_shift(batch_size, img_size, pad=4, device=None):
    """Sample integer DrQ pixel shift grid offset [B, 1, 1, 2] in normalized grid_sample coordinates."""
    return (
        torch.randint(0, 2 * pad + 1, (batch_size, 1, 1, 2), device=device).float()
        * (2.0 / (img_size + 2 * pad))
    )


_SHIFT_BASE_CACHE = {}


def random_shift_consistent(x, pad=4, shift=None, return_shift=False):
    """DrQ-style shift augmentation that translates ALL channels of x [N, C, H, W] by the EXACT same (dx, dy).
    When x stacks [prev_rgb, curr_rgb] (C=6), relative motion between prev and curr is strictly preserved.
    If `shift` is provided (from a prior call), applies the exact same spatial shift (e.g., to future frame t+k).
    """
    n, c, h, w = x.shape
    if pad <= 0:
        if return_shift:
            return x, torch.zeros((n, 1, 1, 2), device=x.device, dtype=x.dtype)
        return x
    x_pad = F.pad(x, (pad,) * 4, mode="replicate")
    key = (h, w, pad, x.device, x.dtype)
    base_1 = _SHIFT_BASE_CACHE.get(key)
    if base_1 is None:
        eps_h = 1.0 / (h + 2 * pad)
        eps_w = 1.0 / (w + 2 * pad)
        ar_y = torch.linspace(-1.0 + eps_h, 1.0 - eps_h, h + 2 * pad, device=x.device, dtype=x.dtype)[:h]
        ar_x = torch.linspace(-1.0 + eps_w, 1.0 - eps_w, w + 2 * pad, device=x.device, dtype=x.dtype)[:w]
        ys, xs = torch.meshgrid(ar_y, ar_x, indexing="ij")
        base_1 = torch.stack([xs, ys], dim=-1).unsqueeze(0).contiguous()
        _SHIFT_BASE_CACHE[key] = base_1
    base = base_1.expand(n, h, w, 2)
    if shift is None:
        shift_x = torch.randint(0, 2 * pad + 1, (n, 1, 1, 1), device=x.device, dtype=x.dtype) * (2.0 / (w + 2 * pad))
        shift_y = torch.randint(0, 2 * pad + 1, (n, 1, 1, 1), device=x.device, dtype=x.dtype) * (2.0 / (h + 2 * pad))
        shift = torch.cat([shift_x, shift_y], dim=-1)
    out = F.grid_sample(x_pad, base + shift.to(device=x.device, dtype=x.dtype),
                        padding_mode="zeros", align_corners=False)
    if return_shift:
        return out, shift
    return out


def ema_momentum_schedule(step, total_steps, ema_start=0.996, ema_end=0.9995):
    """Cosine EMA momentum schedule from ema_start (step=0) to ema_end (step=total_steps)."""
    frac = min(max(float(step), 0.0), float(max(1, total_steps))) / float(max(1, total_steps))
    return ema_end - (ema_end - ema_start) * 0.5 * (1.0 + math.cos(math.pi * frac))


@torch.no_grad()
def compute_effective_rank(feats, eps=1e-12):
    """Roy & Vetterli (2007) effective rank exp(H(p)) of centered batch features [N, D].
    Uses Gram/covariance min(N, D) trick so it is fast even when D > N.
    """
    x = feats.detach().float()
    if x.ndim > 2:
        x = x.reshape(-1, x.shape[-1])
    N, D = x.shape
    if N < 2 or D < 1:
        return 1.0
    xc = x - x.mean(dim=0, keepdim=True)
    if N <= D:
        gram = (xc @ xc.T) / float(N)
    else:
        gram = (xc.T @ xc) / float(N)
    eig = torch.linalg.eigvalsh(gram).clamp_min(0.0)
    tot = eig.sum()
    if float(tot) <= eps:
        return 1.0
    p = eig / tot
    ent = -(p * torch.log(p.clamp_min(eps))).sum()
    return float(torch.exp(ent).item())


def _active_encoder_features(h_flat, cam_mask_flat, max_cams, cam_dim, cam_counts=None):
    """Select active camera feature columns across the batch so unused camera slots don't distort CCA."""
    if cam_counts is not None:
        active_list = [c > 0 for c in cam_counts]
        if all(active_list) or not any(active_list):
            return h_flat
        active_cams = torch.tensor(active_list, device=h_flat.device, dtype=torch.bool)
        col_mask = active_cams.unsqueeze(-1).expand(max_cams, cam_dim).reshape(-1)
        return h_flat[:, col_mask]
    active_cams = cam_mask_flat.sum(dim=0) > 0
    if active_cams.all() or not active_cams.any():
        return h_flat
    col_mask = active_cams.unsqueeze(-1).expand(max_cams, cam_dim).reshape(-1)
    return h_flat[:, col_mask]


@torch.no_grad()
def compute_per_camera_erank(h_flat, cam_mask_flat, max_cams, cam_dim, eps=1e-12):
    """Sample-weighted mean effective rank erank(H_c) across active cameras c (range [1, cam_dim]).
    Evaluating each camera encoder strictly on samples with cam_mask[:, c] > 0 eliminates artificial
    rank-1 variance spikes from mixed 1/2/3-camera batches.
    """
    B = h_flat.shape[0]
    h_cams = h_flat.reshape(B, max_cams, cam_dim)
    tot_w, tot_er = 0.0, 0.0
    for c in range(max_cams):
        idx = cam_mask_flat[:, c] > 0.5
        n_c = int(idx.sum().item())
        if n_c >= 2:
            er_c = compute_effective_rank(h_cams[idx, c], eps=eps)
            tot_er += er_c * n_c
            tot_w += n_c
    return tot_er / tot_w if tot_w > 0 else 1.0


def per_camera_excitation_capacity(h_flat, cam_mask_flat, max_cams, cam_dim, snr=9.0, eps=1e-6,
                                   cam_counts=None, cam_active_indices=None):
    """Sample-weighted SADL relative-excitation capacity k_exc(H) computed per active camera c.
    Guarantees every camera encoder is evaluated ONLY on frames where that camera is active,
    preventing binary cam_mask toggling from faking encoder excitation in mixed 1/2/3-camera batches.
    Optional `cam_counts` and `cam_active_indices` (precomputed on CPU) avoid per-step CUDA-CPU syncs!
    """
    B = h_flat.shape[0]
    h_cams = h_flat.reshape(B, max_cams, cam_dim)
    caps, cefs, weights = [], [], []
    for c in range(max_cams):
        if cam_counts is not None:
            n_c = int(cam_counts[c])
            if n_c < 2:
                continue
            if n_c == B:
                hc_sel = h_cams[:, c]
            elif cam_active_indices is not None and cam_active_indices[c] is not None:
                hc_sel = h_cams[cam_active_indices[c], c]
            else:
                hc_sel = h_cams[cam_mask_flat[:, c] > 0.5, c]
        else:
            idx = cam_mask_flat[:, c] > 0.5
            n_c = int(idx.sum().item())
            if n_c < 2:
                continue
            hc_sel = h_cams[idx, c]
        cap_c, cef_c = relative_excitation_capacity(hc_sel, snr=snr, eps=eps)
        caps.append(cap_c * float(n_c))
        cefs.append(cef_c * float(n_c))
        weights.append(float(n_c))
    if not weights:
        z = h_flat.new_zeros(())
        return z, z
    denom = sum(weights)
    return torch.stack(caps).sum() / denom, torch.stack(cefs).sum() / denom


def relative_excitation_capacity(x_flat, snr=9.0, eps=1e-6):
    """SADL relative-excitation supply/demand capacity k_exc in [0, 1] (zju3dv/SADL).

    Measures finite-SNR log-det capacity of centered covariance relative to total uncentered energy E[X^2],
    so BOTH shared-mean dominance AND dimensional rank collapse lower the capacity.
    Uses Sylvester's determinant identity (min(N, D) matrix) and active-rank normalization r = min(N - 1, D)
    so capacities remain directly comparable when D_h != D_z or N < D (and exact-match SADL when N - 1 >= D).
    """
    N, D = x_flat.shape
    if N < 2 or D < 1:
        z = x_flat.new_zeros(())
        return z, z
    with torch.autocast(device_type=x_flat.device.type, enabled=False):
        x = x_flat.float()
        xc = x - x.mean(dim=0, keepdim=True)
        total_energy = x.square().mean().clamp_min(eps)
        r_max = min(N - 1, D)
        # Scale factor r_max / D keeps mean non-zero eigenvalue <= 1 (concavity bound = 1 iff isotropic & zero-mean)
        coeff = (float(r_max) / float(D)) * (float(snr) / (float(N) * total_energy))
        if N <= D:
            # Sylvester identity: det(I_D + c X^T X) == det(I_N + c X X^T)
            mat = torch.eye(N, device=x.device, dtype=torch.float32) + coeff * (xc @ xc.T)
        else:
            mat = torch.eye(D, device=x.device, dtype=torch.float32) + coeff * (xc.T @ xc)
        _, logdet = torch.linalg.slogdet(mat)
        maximum = float(r_max) * math.log1p(float(snr))
        cap = (logdet / maximum).clamp(0.0, 1.0)
        centered_energy_frac = (xc.square().mean() / total_energy).clamp(0.0, 1.0)
    return cap, centered_energy_frac


def canonical_transmission_capacity(h_flat, z_flat_det, ridge=1e-3, snr=9.0, eps=1e-6):
    """SADL regularized CCA channel transmission capacity k_tr in [0, 1] from H -> detached Z (zju3dv/SADL).

    Scale of ridge on H stays attached to autograd (per SADL) so there is zero false radial inflation gradient on H.
    Normalized by achievable rank r_tr = min(N - 1, D_h, D_z) * log(1 + snr).
    """
    N, Dh = h_flat.shape
    Dz = z_flat_det.shape[1]
    if N < 2 or Dh < 1 or Dz < 1:
        return h_flat.new_zeros(())
    with torch.autocast(device_type=h_flat.device.type, enabled=False):
        h = h_flat.float()
        z = z_flat_det.detach().float()
        hc = h - h.mean(dim=0, keepdim=True)
        zc = z - z.mean(dim=0, keepdim=True)
        denom = float(N)
        cov_h = (hc.T @ hc) / denom
        cov_z = (zc.T @ zc) / denom
        cov_hz = (hc.T @ zc) / denom

        # Keep scale_h in autograd (per zju3dv/SADL) to prevent radial H-norm inflation
        scale_h = cov_h.diagonal().mean().clamp_min(eps)
        scale_z = cov_z.diagonal().mean().clamp_min(eps)
        eye_h = torch.eye(Dh, device=h.device, dtype=torch.float32)
        eye_z = torch.eye(Dz, device=z.device, dtype=torch.float32)

        mat_h = cov_h + (ridge * scale_h + eps) * eye_h
        mat_z = cov_z + (ridge * scale_z + eps) * eye_z
        chol_h = torch.linalg.cholesky(mat_h)
        chol_z = torch.linalg.cholesky(mat_z)

        left = torch.linalg.solve_triangular(chol_h, cov_hz, upper=False)
        canonical = torch.linalg.solve_triangular(chol_z, left.T, upper=False).T
        if canonical.size(0) <= canonical.size(1):
            gram = canonical @ canonical.T
        else:
            gram = canonical.T @ canonical

        eye_g = torch.eye(gram.size(0), device=gram.device, dtype=torch.float32)
        _, logdet = torch.linalg.slogdet(eye_g + float(snr) * gram)
        r_tr = min(N - 1, Dh, Dz)
        maximum = float(r_tr) * math.log1p(float(snr))
        return (logdet / maximum).clamp(0.0, 1.0)


class IsotropicDemandRegularizer(nn.Module):
    """Lightweight SIGReg + VICReg-style isotropic demand regularizer L_demand(Z) on projected latents Z [B, D_z]:
      - Variance term: mean((1 - std_j)^2)  (prevents both collapse and explosion; equals 1.0 at Z=0)
      - Mean centering term: center_weight * mean(mean_j^2)
      - Off-diagonal covariance decorrelation term: cov_weight * (1/D) * sum_{j!=k} Cov_jk^2
      - Optional 1D random-projection Gaussian quantile matching (SIGReg QQ): qq_weight * E[(sort(Z u) - Phi^-1)^2]
    Has exact closed-form complete-collapse reference D_0 = D(Z=0) = 1.0 + qq_weight * mean(q_gauss^2)
    so demand satisfaction q_reg = clamp(1 - L_demand / D_0, 0, 1) is 0 at complete collapse and ~1 at N(0, I).
    """

    def __init__(self, center_weight=0.1, cov_weight=0.04, qq_weight=0.1, num_proj=128, eps=1e-6):
        super().__init__()
        self.center_weight = float(center_weight)
        self.cov_weight = float(cov_weight)
        self.qq_weight = float(qq_weight)
        self.num_proj = int(num_proj)
        self.eps = float(eps)
        self._qq_cache = {}

    def forward(self, z_flat):
        """Returns (loss, d0_reference) where both are scalar float32 tensors."""
        N, D = z_flat.shape
        if N < 2 or D < 1:
            zero = z_flat.new_zeros(())
            return zero, z_flat.new_ones(())
        with torch.autocast(device_type=z_flat.device.type, enabled=False):
            z = z_flat.float()
            mean = z.mean(dim=0)
            zc = z - mean
            cov = (zc.T @ zc) / float(N)
            var = cov.diagonal().clamp_min(0.0)
            std = (var + self.eps).sqrt()

            # Variance toward unit std (equals (1 - sqrt(eps))^2 ~ 1.0 at Z=0)
            l_var = (1.0 - std).square().mean()
            l_center = mean.square().mean()
            # Off-diagonal covariance squared normalized by D (VICReg scale)
            off_diag_sq = cov.square().sum() - cov.diagonal().square().sum()
            l_cov = off_diag_sq / float(max(1, D))

            loss = l_var + self.center_weight * l_center + self.cov_weight * l_cov
            d0 = (1.0 - math.sqrt(self.eps)) ** 2

            if self.qq_weight > 0.0 and self.num_proj > 0:
                ckey = (N, z.device)
                cached = self._qq_cache.get(ckey)
                if cached is None:
                    probs = (torch.arange(N, device=z.device, dtype=torch.float32) + 0.5) / float(N)
                    gauss = (torch.erfinv(2.0 * probs - 1.0) * math.sqrt(2.0)).unsqueeze(1)  # [N, 1]
                    d0_t = loss.new_tensor(d0 + self.qq_weight * float(gauss.square().mean().item()))
                    self._qq_cache[ckey] = (gauss, d0_t)
                else:
                    gauss, d0_t = cached
                dirs = F.normalize(
                    torch.randn(D, self.num_proj, device=z.device, dtype=torch.float32),
                    dim=0, eps=1e-8,
                )
                ordered = (z @ dirs).sort(dim=0).values  # [N, K]
                l_qq = (ordered - gauss).square().mean()
                loss = loss + self.qq_weight * l_qq
                return loss, d0_t

        return loss, loss.new_tensor(d0)


class ConvEncoderMultiFrame(nn.Module):
    """4-layer Conv + GroupNorm + ReLU + SpatialSoftmax + pooled head matching solved_jepa.vision.ConvEncoder,
    generalized to in_ch = 3 * history (3 for 1-frame, 6 for 2-frame stacked [prev_rgb, curr_rgb]).
    Attribute names (net, ss, pool) match ConvEncoder for 100% history=1 state_dict compatibility.
    """

    def __init__(self, img=128, in_ch=6, num_kp=48, pooled=96):
        super().__init__()
        self.img = img
        self.in_ch = in_ch
        self.num_kp = num_kp
        self.pooled = pooled

        def block(cin, cout, stride):
            return [nn.Conv2d(cin, cout, 3, stride, 1), nn.GroupNorm(8, cout), nn.ReLU(inplace=True)]

        self.net = nn.Sequential(
            *block(in_ch, 32, 2),
            *block(32, 64, 2),
            *block(64, 128, 2),
            *block(128, 128, 1),
        )
        s = img // 8
        self.ss = SpatialSoftmax(128, s, s, num_kp)
        self.pool = nn.Linear(128, pooled)
        self.out_dim = 2 * num_kp + pooled

    def forward(self, x, film_gamma=None, film_beta=None):
        f = self.net(x)
        if film_gamma is not None and film_beta is not None:
            f = f * (1.0 + film_gamma[:, :, None, None]) + film_beta[:, :, None, None]
        return torch.cat([self.ss(f), self.pool(f.mean((2, 3)))], dim=-1)


class UnifiedCNNJepaPolicy(nn.Module):
    """Shared 3-camera multi-frame ConvEncoder + SpatialSoftmax + optional per-task visual FiLM
    + shared LowRankMLP base + per-task low-rank deltas.

    v2 upgrades (100% backward-compatible with v1 checkpoints):
      - Optional per-task visual FiLM (gamma, beta over 128 conv channels per cam = 768 floats/task)
      - Per-task proprio standardization (p_mean, p_std, p_valid) with [-10, 10] clamping
      - Per-task per-dim action normalization (a_mean, a_std, a_lo, a_hi) so micro-action tasks
        (e.g. cartpole) and unscaled Isaac Lab rsl_rl_mlp actions train cleanly at unit variance.

    Deployment-only weights strictly exclude AC-JEPA projector, predictor, EMA encoders, SIGReg,
    and SADL -> ZERO extra deployment parameters!
    """

    def __init__(self, d_out, p_max, max_cams=3, img=128, history=2, num_kp=48, pooled=96,
                 hidden=512, rank=16, bias_delta=True, share_b=True,
                 num_tasks=0, use_film=False, per_task_norm=False):
        super().__init__()
        assert history in (1, 2), f"Supported history values are 1 or 2, got {history}"
        self.max_cams = max_cams
        self.img = img
        self.history = history
        self.in_ch = 3 * history
        self.num_kp = num_kp
        self.pooled = pooled
        self.p_max = p_max
        self.d_out = d_out
        self.hidden = hidden
        self.rank = rank
        self.bias_delta = bias_delta
        self.share_b = share_b
        self.use_film = bool(use_film)
        self.per_task_norm = bool(per_task_norm)
        self.num_tasks = int(num_tasks)
        self.film_ch = 128

        self.encs = nn.ModuleList([
            ConvEncoderMultiFrame(img=img, in_ch=self.in_ch, num_kp=num_kp, pooled=pooled)
            for _ in range(max_cams)
        ])
        self.cam_dim = self.encs[0].out_dim
        self.vis_dim = max_cams * self.cam_dim
        self.mlp = LowRankMLP(self.vis_dim + p_max, d_out, hidden=hidden, rank=rank,
                              bias_delta=bias_delta, share_b=share_b)
        self.lay = DeltaLayout(self.mlp.dims, rank, bias_delta)
        self.film = nn.ParameterDict() if self.use_film else None
        self.task_to_idx = {}

        if self.per_task_norm and self.num_tasks > 0:
            nt = self.num_tasks
            self.register_buffer("p_mean", torch.zeros(nt, p_max))
            self.register_buffer("p_std", torch.ones(nt, p_max))
            self.register_buffer("p_valid", torch.ones(nt, p_max))
            self.register_buffer("a_mean", torch.zeros(nt, d_out))
            self.register_buffer("a_std", torch.ones(nt, d_out))
            self.register_buffer("a_lo", torch.full((nt, d_out), -1.0))
            self.register_buffer("a_hi", torch.full((nt, d_out), 1.0))
        else:
            self.register_buffer("p_mean", torch.zeros(p_max))
            self.register_buffer("p_std", torch.ones(p_max))

    def add_task(self, task, device=None):
        if task not in self.task_to_idx:
            self.task_to_idx[task] = len(self.task_to_idx)
        self.mlp.add_task(task, device=device)
        if self.use_film and self.film is not None:
            pref = _prefix(task)
            if (pref + "fg") not in self.film:
                self.film[pref + "fg"] = nn.Parameter(torch.zeros(self.max_cams, self.film_ch, device=device))
                self.film[pref + "fb"] = nn.Parameter(torch.zeros(self.max_cams, self.film_ch, device=device))

    def normalize_prop(self, prop, tids=None):
        """Standardize proprio [..., p_max] using per-task or global stats, with [-10, 10] clamp."""
        if self.per_task_norm and self.p_mean.dim() == 2:
            if tids is None:
                return prop.clamp(-10.0, 10.0)
            if isinstance(tids, int):
                pm = self.p_mean[tids]
                ps = self.p_std[tids]
                pv = self.p_valid[tids]
            else:
                pm = self.p_mean.index_select(0, tids)
                ps = self.p_std.index_select(0, tids)
                pv = self.p_valid.index_select(0, tids)
                while pm.dim() < prop.dim():
                    pm = pm.unsqueeze(1)
                    ps = ps.unsqueeze(1)
                    pv = pv.unsqueeze(1)
            return ((prop - pm) / ps).clamp(-10.0, 10.0) * pv
        return (prop - self.p_mean) / self.p_std

    def normalize_act(self, act, tids):
        """Normalize raw actions [G, K, d_out] to unit variance when per_task_norm is enabled."""
        if self.per_task_norm and hasattr(self, "a_mean"):
            am = self.a_mean.index_select(0, tids)
            ast = self.a_std.index_select(0, tids)
            while am.dim() < act.dim():
                am = am.unsqueeze(1)
                ast = ast.unsqueeze(1)
            return (act - am) / ast
        return act

    def denormalize_act(self, pred_norm, tid, act_dim=None):
        """Convert normalized action predictions [N, d_out] back to native environment action range."""
        if self.per_task_norm and hasattr(self, "a_mean") and tid is not None:
            out = pred_norm * self.a_std[tid] + self.a_mean[tid]
            lo = self.a_lo[tid]
            hi = self.a_hi[tid]
            if act_dim is not None:
                out = out[:, :act_dim]
                lo = lo[:act_dim]
                hi = hi[:act_dim]
            return torch.clamp(out, min=lo, max=hi)
        if act_dim is not None:
            pred_norm = pred_norm[:, :act_dim]
        return pred_norm.clamp(-1.0, 1.0)

    def encode_chw(self, imgs_chw, cam_mask, augment=False, pad=4, shifts=None, return_shifts=False,
                   film_gamma=None, film_beta=None):
        """Encode uint8 images [B, max_cams, 3*history, H, W] with cam_mask [B, max_cams] -> [B, vis_dim] float32.
        Optional film_gamma / film_beta: [B, max_cams, 128] float32 per-task visual FiLM parameters.
        """
        feats = []
        used_shifts = []
        use_bf16 = imgs_chw.device.type == "cuda"
        for c in range(self.max_cams):
            x = imgs_chw[:, c].float().div_(255.0).sub_(0.5).div_(0.25)
            if augment and pad > 0:
                sc = shifts[c] if shifts is not None else None
                x, sc_used = random_shift_consistent(x, pad=pad, shift=sc, return_shift=True)
                used_shifts.append(sc_used)
            elif return_shifts:
                used_shifts.append(None)
            fg_c = film_gamma[:, c] if film_gamma is not None else None
            fb_c = film_beta[:, c] if film_beta is not None else None
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                fc = self.encs[c](x, film_gamma=fg_c, film_beta=fb_c)
            fc = fc.float() * cam_mask[:, c:c + 1]
            feats.append(fc)
        vis = torch.cat(feats, dim=-1)
        if return_shifts:
            return vis, used_shifts
        return vis

    def forward_batch_tasks(self, group, imgs_chw, cam_mask, prop, task_delta_refs=None,
                            packed_deltas=None, tids=None, film_gamma=None, film_beta=None,
                            augment=False, pad=4, base_only=False, return_vis=False, return_shifts=False):
        """Vectorized multi-task forward:
        imgs_chw: [G, K, max_cams, 3*history, H, W] uint8
        cam_mask: [G, K, max_cams] float32
        prop:     [G, K, p_max] float32 (zero-padded to p_max)
        Returns:  pred [G, K, d_out] float32 (and optionally vis [G, K, vis_dim], shifts list)
        """
        G, K = imgs_chw.shape[:2]
        flat_imgs = imgs_chw.reshape(G * K, self.max_cams, self.in_ch, self.img, self.img)
        flat_mask = cam_mask.reshape(G * K, self.max_cams)

        fg_flat, fb_flat = None, None
        if self.use_film and not base_only:
            if film_gamma is not None and film_beta is not None:
                fg_flat = film_gamma[:, None].expand(G, K, self.max_cams, self.film_ch).reshape(G * K, self.max_cams, self.film_ch)
                fb_flat = film_beta[:, None].expand(G, K, self.max_cams, self.film_ch).reshape(G * K, self.max_cams, self.film_ch)
            elif group is not None and self.film is not None:
                fg = torch.stack([self.film[_prefix(n) + "fg"] for n in group], dim=0)
                fb = torch.stack([self.film[_prefix(n) + "fb"] for n in group], dim=0)
                fg_flat = fg[:, None].expand(G, K, self.max_cams, self.film_ch).reshape(G * K, self.max_cams, self.film_ch)
                fb_flat = fb[:, None].expand(G, K, self.max_cams, self.film_ch).reshape(G * K, self.max_cams, self.film_ch)

        if return_shifts:
            vis_flat, shifts = self.encode_chw(
                flat_imgs, flat_mask, augment=augment, pad=pad, return_shifts=True,
                film_gamma=fg_flat, film_beta=fb_flat,
            )
        else:
            vis_flat = self.encode_chw(
                flat_imgs, flat_mask, augment=augment, pad=pad, return_shifts=False,
                film_gamma=fg_flat, film_beta=fb_flat,
            )
            shifts = None
        vis = vis_flat.reshape(G, K, self.vis_dim)

        if tids is None and self.per_task_norm and group is not None:
            tids = torch.tensor([self.task_to_idx[n] for n in group], dtype=torch.int64, device=prop.device)
        pn = self.normalize_prop(prop, tids=tids)
        xs = torch.cat([vis, pn], dim=-1)
        use_bf16 = xs.device.type == "cuda"
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            if base_only:
                pred = self.mlp(xs)
            elif packed_deltas is not None:
                pred = forward_with_delta(self.mlp, xs, packed_deltas)
            else:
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
                pred = forward_with_delta(self.mlp, xs, delta)
        pred = pred.float()

        if return_vis and return_shifts:
            return pred, vis, shifts
        if return_vis:
            return pred, vis
        if return_shifts:
            return pred, shifts
        return pred

    def _hwc_to_chw_resized(self, imgs_hwc, c_use):
        N, _, H, W, _ = imgs_hwc.shape
        raw = imgs_hwc[:, :c_use].permute(0, 1, 4, 2, 3)
        if H != self.img or W != self.img:
            raw = (
                F.interpolate(raw.reshape(N * c_use, 3, H, W).float(), size=(self.img, self.img),
                              mode="bilinear", align_corners=False)
                .round().clamp(0, 255).to(torch.uint8)
                .reshape(N, c_use, 3, self.img, self.img)
            )
        return raw

    @torch.no_grad()
    def act(self, imgs_hwc, prop, task=None, act_dim=None, prev_imgs_hwc=None):
        """Closed-loop inference for one task.
        imgs_hwc:      [N, C, H, W, 3] uint8 (C <= max_cams)
        prop:          [N, P] float32 (P <= p_max)
        prev_imgs_hwc: optional [N, C, H, W, 3] uint8 for history=2; if None, duplicates imgs_hwc.
        """
        N, C = imgs_hwc.shape[:2]
        dev = imgs_hwc.device
        c_use = min(C, self.max_cams)
        imgs_chw = torch.zeros((N, self.max_cams, self.in_ch, self.img, self.img), dtype=torch.uint8, device=dev)
        cam_mask = torch.zeros((N, self.max_cams), dtype=torch.float32, device=dev)

        curr_chw = self._hwc_to_chw_resized(imgs_hwc, c_use)
        if self.history == 1:
            imgs_chw[:, :c_use] = curr_chw
        else:
            prev_src = imgs_hwc if prev_imgs_hwc is None else prev_imgs_hwc
            prev_chw = self._hwc_to_chw_resized(prev_src, c_use)
            imgs_chw[:, :c_use, :3] = prev_chw
            imgs_chw[:, :c_use, 3:6] = curr_chw
        cam_mask[:, :c_use] = 1.0

        fg, fb = None, None
        if self.use_film and task is not None and self.film is not None:
            pref = _prefix(task)
            if (pref + "fg") in self.film:
                fg = self.film[pref + "fg"][None].expand(N, self.max_cams, self.film_ch)
                fb = self.film[pref + "fb"][None].expand(N, self.max_cams, self.film_ch)

        vis = self.encode_chw(imgs_chw, cam_mask, augment=False, film_gamma=fg, film_beta=fb)
        if prop.shape[1] < self.p_max:
            prop = F.pad(prop, (0, self.p_max - prop.shape[1]))
        elif prop.shape[1] > self.p_max:
            prop = prop[:, :self.p_max]
        tid = self.task_to_idx.get(task) if task is not None else None
        pn = self.normalize_prop(prop, tids=tid)
        x = torch.cat([vis, pn], dim=-1)
        out = self.mlp(x, task)
        return self.denormalize_act(out, tid, act_dim=act_dim)


class ACJepaAux(nn.Module):
    """Training-only AC-JEPA + SIGReg + SADL auxiliary module (strictly discarded at deployment -> 0 inference params).

    Supports two JEPA modes:
      - jepa_mode="delta" (Tangent-Bundle Delta-z AC-JEPA, default):
          * Online projector Z_t = proj(H_t) (576 -> proj_dim=256)
          * EMA target_encs + target_proj (requires_grad=False)
          * Target delta dz_target = sg(Z_{t+k}^{ema} - Z_t^{ema}) (cancels static simulator background!)
          * Predictor g_phi(Z_t, p_t, a_t) -> dz_pred minimizing Smooth-L1/MSE + cos_weight*(1 - cos)
      - jepa_mode="static" (vanilla AC-JEPA):
          * EMA target_encs (requires_grad=False) with per-camera LayerNorm
          * Predictor g_phi(H_t, p_t, a_t) -> z_hat_{t+k} minimizing masked Smooth-L1/MSE

    Also supports Demand Regularizer (SIGReg / Isotropic Cov on Z_t) and SADL one-sided Supply Regularizer
    directly on CNN encoder features H_t vs detached projector demand Z_t!
    """

    def __init__(self, vis_dim=576, p_max=64, y_max=38, pred_hidden=512,
                 online_encs=None, max_cams=3, img=128, history=2, num_kp=48, pooled=96,
                 jepa_mode="delta", proj_dim=256, loss_type="smooth_l1", smooth_l1_beta=1.0,
                 cos_weight=0.5, sadl_snr=9.0, sadl_ridge=1e-3, sadl_eps=1e-6,
                 sigreg_num_proj=128, num_tasks=0, task_emb_dim=32):
        super().__init__()
        assert jepa_mode in ("delta", "static"), f"Unsupported jepa_mode={jepa_mode}"
        self.vis_dim = vis_dim
        self.p_max = p_max
        self.y_max = y_max
        self.pred_hidden = pred_hidden
        self.jepa_mode = jepa_mode
        self.proj_dim = proj_dim
        self.loss_type = loss_type
        self.smooth_l1_beta = smooth_l1_beta
        self.cos_weight = float(cos_weight)
        self.sadl_snr = float(sadl_snr)
        self.sadl_ridge = float(sadl_ridge)
        self.sadl_eps = float(sadl_eps)
        self.num_tasks = int(num_tasks)
        self.task_emb_dim = int(task_emb_dim) if self.num_tasks > 0 else 0

        if online_encs is not None:
            self.target_encs = copy.deepcopy(online_encs)
            self.max_cams = len(self.target_encs)
            self.cam_dim = self.target_encs[0].out_dim
        else:
            self.max_cams = max_cams
            self.target_encs = nn.ModuleList([
                ConvEncoderMultiFrame(img=img, in_ch=3 * history, num_kp=num_kp, pooled=pooled)
                for _ in range(max_cams)
            ])
            self.cam_dim = self.target_encs[0].out_dim
        assert self.max_cams * self.cam_dim == self.vis_dim, (
            f"vis_dim mismatch: {self.max_cams}*{self.cam_dim} != {self.vis_dim}"
        )
        for p in self.target_encs.parameters():
            p.requires_grad_(False)
        self.target_encs.eval()

        # Projector H (vis_dim=576) -> Z (proj_dim=256) used by Delta-z JEPA, SIGReg, and SADL
        self.proj = nn.Sequential(
            nn.Linear(vis_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, proj_dim),
        )
        self.target_proj = copy.deepcopy(self.proj)
        for p in self.target_proj.parameters():
            p.requires_grad_(False)
        self.target_proj.eval()

        self.task_emb = nn.Embedding(self.num_tasks, self.task_emb_dim) if self.task_emb_dim > 0 else None
        latent_dim = proj_dim if jepa_mode == "delta" else vis_dim
        pred_in = latent_dim + p_max + y_max + self.task_emb_dim
        self.predictor = nn.Sequential(
            nn.Linear(pred_in, pred_hidden),
            nn.LayerNorm(pred_hidden),
            nn.GELU(),
            nn.Linear(pred_hidden, latent_dim),
        )

        self.demand_reg = IsotropicDemandRegularizer(num_proj=sigreg_num_proj)

    def trainable_parameters(self, include_jepa=True, include_proj=True):
        """Return strictly trainable auxiliary parameters (NEVER includes frozen EMA target_encs/target_proj)."""
        params = []
        if include_proj:
            params += [p for p in self.proj.parameters() if p.requires_grad]
        if include_jepa:
            params += [p for p in self.predictor.parameters() if p.requires_grad]
            if self.task_emb is not None:
                params += [p for p in self.task_emb.parameters() if p.requires_grad]
        return params

    @torch.no_grad()
    def sync_from(self, online_encs):
        """Hard copy online_encs -> target_encs and proj -> target_proj (used after warm-start)."""
        for p_t, p_o in zip(self.target_encs.parameters(), online_encs.parameters()):
            p_t.data.copy_(p_o.data)
        for b_t, b_o in zip(self.target_encs.buffers(), online_encs.buffers()):
            b_t.data.copy_(b_o.data)
        for p_t, p_o in zip(self.target_proj.parameters(), self.proj.parameters()):
            p_t.data.copy_(p_o.data)
        for b_t, b_o in zip(self.target_proj.buffers(), self.proj.buffers()):
            b_t.data.copy_(b_o.data)

    @torch.no_grad()
    def ema_update(self, online_encs, momentum):
        """Fused foreach EMA update for BOTH target_encs and target_proj: target <- m * target + (1 - m) * online."""
        m = float(momentum)
        tgt_p = list(self.target_encs.parameters()) + list(self.target_proj.parameters())
        src_p = list(online_encs.parameters()) + list(self.proj.parameters())
        if tgt_p:
            torch._foreach_mul_(tgt_p, m)
            torch._foreach_add_(tgt_p, src_p, alpha=1.0 - m)
        for b_t, b_o in zip(self.target_encs.buffers(), online_encs.buffers()):
            b_t.data.copy_(b_o.data)
        for b_t, b_o in zip(self.target_proj.buffers(), self.proj.buffers()):
            b_t.data.copy_(b_o.data)

    @torch.no_grad()
    def target_encode(self, imgs_chw, cam_mask, augment=False, pad=4, shifts=None, per_cam_ln=True,
                      film_gamma=None, film_beta=None):
        """Encode frames with frozen EMA target_encs.
        per_cam_ln=True (static mode): applies per-camera F.layer_norm before cam_mask.
        per_cam_ln=False (delta mode): raw masked encoder features matching online_encs -> fed into target_proj.
        """
        feats = []
        use_bf16 = imgs_chw.device.type == "cuda"
        for c in range(self.max_cams):
            x = imgs_chw[:, c].float().div_(255.0).sub_(0.5).div_(0.25)
            if augment and pad > 0:
                sc = shifts[c] if shifts is not None else None
                x = random_shift_consistent(x, pad=pad, shift=sc, return_shift=False)
            fg_c = film_gamma[:, c] if film_gamma is not None else None
            fb_c = film_beta[:, c] if film_beta is not None else None
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                fc = self.target_encs[c](x, film_gamma=fg_c, film_beta=fb_c)
            fc = fc.float()
            if per_cam_ln:
                fc = F.layer_norm(fc, (self.cam_dim,))
            fc = fc * cam_mask[:, c:c + 1]
            feats.append(fc)
        return torch.cat(feats, dim=-1)

    def sadl_and_demand_loss(self, h_flat, z_flat, cam_mask_flat, compute_sadl=True,
                             compute_diag=True, cam_counts=None, cam_active_indices=None):
        """Compute SIGReg/Isotropic demand loss L_demand(Z) and SADL one-sided supply loss L_sadl(H, sg(Z)).

        When compute_diag=False, skips eigvalsh erank diagnostics and all .item() CUDA-CPU sync barriers
        while keeping sigreg_loss and sadl_loss 100% bit-for-bit identical!
        """
        sigreg_loss, d0 = self.demand_reg(z_flat)
        q_reg = (1.0 - sigreg_loss.detach() / d0.clamp_min(self.sadl_eps)).clamp(0.0, 1.0)
        with torch.no_grad():
            q_exc, _ = relative_excitation_capacity(z_flat.detach(), snr=self.sadl_snr, eps=self.sadl_eps)
            q = (q_exc * q_reg).detach()

        h_act = _active_encoder_features(h_flat, cam_mask_flat, self.max_cams, self.cam_dim, cam_counts=cam_counts)
        if compute_sadl:
            k_exc, h_cef = per_camera_excitation_capacity(
                h_flat, cam_mask_flat, self.max_cams, self.cam_dim,
                snr=self.sadl_snr, eps=self.sadl_eps,
                cam_counts=cam_counts, cam_active_indices=cam_active_indices,
            )
            k_tr = canonical_transmission_capacity(
                h_act, z_flat.detach(), ridge=self.sadl_ridge, snr=self.sadl_snr, eps=self.sadl_eps
            )
            k = torch.minimum(k_exc, k_tr)
            gap = F.relu(torch.log(q + self.sadl_eps) - torch.log(k + self.sadl_eps))
            sadl_loss = gap.square()
        else:
            with torch.no_grad():
                k_exc, h_cef = per_camera_excitation_capacity(
                    h_flat.detach(), cam_mask_flat, self.max_cams, self.cam_dim,
                    snr=self.sadl_snr, eps=self.sadl_eps,
                    cam_counts=cam_counts, cam_active_indices=cam_active_indices,
                )
                k_tr = canonical_transmission_capacity(
                    h_act.detach(), z_flat.detach(), ridge=self.sadl_ridge, snr=self.sadl_snr, eps=self.sadl_eps
                )
                k = torch.minimum(k_exc, k_tr)
                gap = F.relu(torch.log(q + self.sadl_eps) - torch.log(k + self.sadl_eps))
            sadl_loss = h_flat.new_zeros(())

        k_over_q_t = (k.detach() / (q.detach() + 1e-6))
        if not compute_diag:
            return dict(
                sigreg_loss=sigreg_loss,
                sadl_loss=sadl_loss,
                k_over_q_t=k_over_q_t,
            )

        erank_h = compute_per_camera_erank(h_flat, cam_mask_flat, self.max_cams, self.cam_dim)
        erank_z = compute_effective_rank(z_flat)
        return dict(
            sigreg_loss=sigreg_loss,
            sadl_loss=sadl_loss,
            k_over_q_t=k_over_q_t,
            erank_h=erank_h,
            erank_z=erank_z,
            k_exc=float(k_exc.detach().item()),
            k_tr=float(k_tr.detach().item()),
            k=float(k.detach().item()),
            q_exc=float(q_exc.detach().item()),
            q_reg=float(q_reg.detach().item()),
            q=float(q.detach().item()),
            k_over_q=float(k_over_q_t.item()),
            h_centered_energy=float(h_cef.detach().item()),
            sadl_active=float((gap.detach() > 0).float().item()),
        )

    def jepa_loss(self, h_t, prop_t, act_t, fut_imgs_chw, cam_mask, fut_valid,
                  curr_imgs_chw=None, augment=False, pad=4, shifts=None,
                  curr_shifts=None, task_ids_flat=None, film_gamma_flat=None, film_beta_flat=None,
                  return_details=False, compute_diag=True):
        """Compute AC-JEPA loss in either `delta` (Tangent-Bundle Delta-z) or `static` mode."""
        B = h_t.reshape(-1, self.vis_dim).shape[0]
        h_flat = h_t.reshape(B, self.vis_dim)
        p_flat = prop_t.reshape(B, self.p_max)
        a_flat = act_t.reshape(B, self.y_max)
        cm_flat = cam_mask.reshape(B, self.max_cams)
        fv_flat = fut_valid.reshape(B).float()
        fut_flat = fut_imgs_chw.reshape(B, self.max_cams, *fut_imgs_chw.shape[-3:])
        use_bf16 = h_flat.device.type == "cuda"
        te_flat = self.task_emb(task_ids_flat) if (self.task_emb is not None and task_ids_flat is not None) else None

        fg_det = film_gamma_flat.detach() if film_gamma_flat is not None else None
        fb_det = film_beta_flat.detach() if film_beta_flat is not None else None

        if self.jepa_mode == "static":
            with torch.no_grad():
                z_target = self.target_encode(fut_flat, cm_flat, augment=augment, pad=pad,
                                              shifts=shifts, per_cam_ln=True,
                                              film_gamma=fg_det, film_beta=fb_det)
            pred_in = torch.cat([h_flat, p_flat, a_flat] + ([te_flat] if te_flat is not None else []), dim=-1)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                z_pred = self.predictor(pred_in).float()
            if self.loss_type == "mse":
                per_elem = (z_pred - z_target) ** 2
            else:
                per_elem = F.smooth_l1_loss(z_pred, z_target, reduction="none", beta=self.smooth_l1_beta)
            cam_feat_mask = cm_flat.unsqueeze(-1).expand(B, self.max_cams, self.cam_dim).reshape(B, self.vis_dim)
            weight = cam_feat_mask * fv_flat.unsqueeze(-1)
            loss = (per_elem * weight).sum() / weight.sum().clamp_min(1.0)
            if return_details:
                d = dict(jepa_loss=loss, jepa_cos_t=loss.new_zeros(()), z_t=None)
                if compute_diag:
                    d["jepa_mag"] = float(loss.detach().item())
                    d["jepa_cos"] = 0.0
                return d
            return loss

        # Tangent-Bundle Delta-z AC-JEPA (jepa_mode == "delta")
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            z_t = self.proj(h_flat).float()  # [B, proj_dim]; gradients flow into proj AND online_encs!
        with torch.no_grad():
            if curr_imgs_chw is not None:
                # Batch fut + curr into ONE 2*B target_encode + target_proj call (~2x faster on 4090!)
                curr_flat = curr_imgs_chw.reshape(B, self.max_cams, *curr_imgs_chw.shape[-3:])
                both_imgs = torch.cat([fut_flat, curr_flat], dim=0)
                both_cm = torch.cat([cm_flat, cm_flat], dim=0)
                both_fg = torch.cat([fg_det, fg_det], dim=0) if fg_det is not None else None
                both_fb = torch.cat([fb_det, fb_det], dim=0) if fb_det is not None else None
                c_shifts = curr_shifts if curr_shifts is not None else shifts
                if augment and pad > 0 and shifts is not None and c_shifts is not None:
                    both_shifts = [
                        torch.cat([s, cs], dim=0) if (s is not None and cs is not None) else None
                        for s, cs in zip(shifts, c_shifts)
                    ]
                elif augment and pad > 0 and (shifts is not None or c_shifts is not None):
                    h_fut_ema = self.target_encode(fut_flat, cm_flat, augment=augment, pad=pad,
                                                   shifts=shifts, per_cam_ln=False,
                                                   film_gamma=fg_det, film_beta=fb_det)
                    h_curr_ema = self.target_encode(curr_flat, cm_flat, augment=augment, pad=pad,
                                                    shifts=c_shifts, per_cam_ln=False,
                                                    film_gamma=fg_det, film_beta=fb_det)
                    h_both_ema = torch.cat([h_fut_ema, h_curr_ema], dim=0)
                    both_shifts = "DONE"
                else:
                    both_shifts = None
                if both_shifts != "DONE":
                    h_both_ema = self.target_encode(both_imgs, both_cm, augment=augment, pad=pad,
                                                    shifts=both_shifts, per_cam_ln=False,
                                                    film_gamma=both_fg, film_beta=both_fb)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    z_both_ema = self.target_proj(h_both_ema).float()
                z_fut_ema, z_curr_ema = z_both_ema.chunk(2, dim=0)
            else:
                h_fut_ema = self.target_encode(fut_flat, cm_flat, augment=augment, pad=pad,
                                               shifts=shifts, per_cam_ln=False,
                                               film_gamma=fg_det, film_beta=fb_det)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    z_fut_ema = self.target_proj(h_fut_ema).float()
                z_curr_ema = z_t.detach()
            dz_target = (z_fut_ema - z_curr_ema).detach()

        pred_in = torch.cat([z_t, p_flat, a_flat] + ([te_flat] if te_flat is not None else []), dim=-1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            dz_pred = self.predictor(pred_in).float()
        if self.loss_type == "mse":
            mag_per_sample = ((dz_pred - dz_target) ** 2).mean(dim=-1)
        else:
            mag_per_sample = F.smooth_l1_loss(
                dz_pred, dz_target, reduction="none", beta=self.smooth_l1_beta
            ).mean(dim=-1)

        denom = fv_flat.sum().clamp_min(1.0)
        mag_loss = (mag_per_sample * fv_flat).sum() / denom

        # Cosine direction alignment masked to moving pairs (||dz_target|| > 1e-4) AND fut_valid > 0
        nz_mask = (dz_target.norm(dim=-1) > 1e-4).float() * fv_flat
        cos_sim = F.cosine_similarity(dz_pred, dz_target, dim=-1, eps=1e-6)
        cos_loss = ((1.0 - cos_sim) * nz_mask).sum() / nz_mask.sum().clamp_min(1.0)

        loss = mag_loss + self.cos_weight * cos_loss
        if return_details:
            d = dict(jepa_loss=loss, jepa_cos_t=cos_loss.detach(), z_t=z_t)
            if compute_diag:
                d["jepa_mag"] = float(mag_loss.detach().item())
                d["jepa_cos"] = float(cos_loss.detach().item())
            return d
        return loss

    def compute_all_losses(self, h_t, prop_t, act_t, curr_imgs_chw, fut_imgs_chw, cam_mask, fut_valid,
                           use_jepa=True, use_sigreg=False, use_sadl=False,
                           augment=False, pad=4, shifts=None, curr_shifts=None,
                           task_ids_flat=None, film_gamma_flat=None, film_beta_flat=None,
                           compute_diag=True, cam_counts=None, cam_active_indices=None):
        """Unified forward computing AC-JEPA + SIGReg/Isotropic demand + SADL supply losses + optional diagnostics."""
        B = h_t.reshape(-1, self.vis_dim).shape[0]
        h_flat = h_t.reshape(B, self.vis_dim)
        cm_flat = cam_mask.reshape(B, self.max_cams)
        zero = h_flat.new_zeros(())

        out = dict(
            jepa_loss=zero,
            jepa_cos_t=zero,
            sigreg_loss=zero,
            sadl_loss=zero,
            k_over_q_t=zero,
        )
        if compute_diag:
            out.update(
                jepa_mag=0.0, jepa_cos=0.0, erank_h=0.0, erank_z=0.0,
                k_exc=0.0, k_tr=0.0, k=0.0, q_exc=0.0, q_reg=0.0, q=0.0,
                k_over_q=0.0, sadl_active=0.0,
            )

        z_t = None
        if use_jepa:
            jd = self.jepa_loss(
                h_t, prop_t, act_t, fut_imgs_chw, cam_mask, fut_valid,
                curr_imgs_chw=curr_imgs_chw, augment=augment, pad=pad,
                shifts=shifts, curr_shifts=curr_shifts,
                task_ids_flat=task_ids_flat,
                film_gamma_flat=film_gamma_flat, film_beta_flat=film_beta_flat,
                return_details=True, compute_diag=compute_diag,
            )
            out["jepa_loss"] = jd["jepa_loss"]
            out["jepa_cos_t"] = jd["jepa_cos_t"]
            if compute_diag:
                out["jepa_mag"] = jd["jepa_mag"]
                out["jepa_cos"] = jd["jepa_cos"]
            z_t = jd["z_t"]

        if use_sigreg or use_sadl:
            if z_t is None:
                use_bf16 = h_flat.device.type == "cuda"
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    z_t = self.proj(h_flat).float()
            sd = self.sadl_and_demand_loss(
                h_flat, z_t, cm_flat, compute_sadl=use_sadl,
                compute_diag=compute_diag, cam_counts=cam_counts,
                cam_active_indices=cam_active_indices,
            )
            out.update(sd)
        elif compute_diag:
            out["erank_h"] = compute_per_camera_erank(h_flat, cm_flat, self.max_cams, self.cam_dim)
            if z_t is not None:
                out["erank_z"] = compute_effective_rank(z_t)

        return out


class FrameHistoryBuffer:
    """Episode-scoped ring buffer for closed-loop 2-frame inference matching training's prev_stride exactly.
    Supports BOTH full-batch reset() and per-env mid-rollout reset_envs(dones_mask) for auto-resetting envs!
    At step t >= 0 since an env's last reset:
      - t == 0: prev_im = curr_im (clamped to episode start)
      - 0 < t < prev_stride: prev_im = im_0 (clamped to episode start)
      - t >= prev_stride: prev_im = im_{t - prev_stride}
    """

    def __init__(self, prev_stride=2):
        self.prev_stride = max(1, int(prev_stride))
        self._buf = []
        self._age = None

    def reset(self):
        self._buf.clear()
        self._age = None

    def reset_envs(self, dones):
        """Reset history age to 0 for envs where `dones` is True (bool tensor or array [N])."""
        if self._age is None:
            return
        mask = torch.as_tensor(dones, dtype=torch.bool, device=self._age.device)
        if mask.any():
            self._age[mask] = 0

    def step_and_get_prev(self, curr_im):
        """Given current frame tensor [N, C, H, W, 3], returns prev_im and advances buffer."""
        N = curr_im.shape[0]
        if self._age is None or self._age.shape[0] != N:
            self._age = torch.zeros(N, dtype=torch.int64, device=curr_im.device)
            self._buf.clear()

        L = len(self._buf)
        if L == 0:
            prev_im = curr_im
        elif bool((self._age >= L).all().item()):
            prev_im = self._buf[0]
        else:
            prev_im = self._buf[0].clone()
            for idx in range(N):
                age_i = int(self._age[idx].item())
                if age_i == 0:
                    prev_im[idx] = curr_im[idx]
                elif age_i < L:
                    prev_im[idx] = self._buf[L - age_i][idx]

        self._buf.append(curr_im.clone())
        if len(self._buf) > self.prev_stride:
            self._buf.pop(0)
        self._age = (self._age + 1).clamp(max=self.prev_stride)
        return prev_im


def infer_keep_every(ep, episode_len=0):
    """Infer keep_every stride from contiguous episode frame counts and episode_len."""
    if len(ep) == 0 or not episode_len:
        return 1
    _, counts = torch.unique_consecutive(ep, return_counts=True)
    steps_per_ep = float(counts.float().median().item())
    if steps_per_ep <= 0:
        return 1
    return max(1, int(round(float(episode_len) / steps_per_ep)))


def build_episode_index(ep, keep_every=1, jepa_horizon=2):
    """Precompute episode-safe previous and future frame indices for episode-major contiguous frames.

    Returns (prev_idx, fut_idx, fut_valid, fut_prev_idx, prev_step):
      - prev_step: 2 if keep_every == 1 else 1
      - prev_idx[i]: max(ep_start[i], i - prev_step) — NEVER crosses episode boundary
      - fut_idx[i]: i + jepa_horizon if within same episode, else i (with fut_valid[i] = 0.0)
      - fut_valid[i]: 1.0 if i + jepa_horizon is in the same contiguous episode, else 0.0
      - fut_prev_idx[i]: max(ep_start[i], fut_idx[i] - prev_step) — history frame for target at fut_idx[i]
    """
    N = len(ep)
    prev_step = 2 if int(keep_every) == 1 else 1
    if N == 0:
        z = torch.empty(0, dtype=torch.int64)
        return z, z, torch.empty(0, dtype=torch.float32), z, prev_step

    is_new = torch.ones(N, dtype=torch.bool)
    if N > 1:
        is_new[1:] = ep[1:] != ep[:-1]
    seg_starts = is_new.nonzero(as_tuple=False).squeeze(1)
    seg_ends = torch.cat([seg_starts[1:] - 1, torch.tensor([N - 1], dtype=torch.int64)])
    seg_id = torch.cumsum(is_new.long(), dim=0) - 1
    ep_start = seg_starts[seg_id]
    ep_end = seg_ends[seg_id]

    ar = torch.arange(N, dtype=torch.int64)
    prev_idx = torch.maximum(ep_start, ar - prev_step)

    h = max(1, int(jepa_horizon))
    raw_fut = ar + h
    valid_mask = raw_fut <= ep_end
    fut_idx = torch.where(valid_mask, raw_fut, ar)
    fut_valid = valid_mask.float()
    fut_prev_idx = torch.maximum(ep_start, fut_idx - prev_step)
    return prev_idx, fut_idx, fut_valid, fut_prev_idx, prev_step


def load_unified_cnn_jepa(path, dev):
    """Load any UnifiedCNNJepaPolicy (v1 or v2, history=1 or 2) OR baseline UnifiedCNNPolicy checkpoint.
    Strictly ignores any optional training-only `jepa_aux` entries so deployment stays compact.
    """
    ck = torch.load(path, map_location=dev, weights_only=False)
    c = ck["config"]
    tasks = list(ck["tasks"])
    sd = {k: v for k, v in ck["model"].items() if not k.startswith("jepa_aux.")}
    per_task_norm = bool(c.get("per_task_norm", sd["p_mean"].dim() == 2 if "p_mean" in sd else False))
    use_film = bool(c.get("use_film", any(k.startswith("film.") for k in sd)))
    model = UnifiedCNNJepaPolicy(
        d_out=c["d_out"],
        p_max=c["p_max"],
        max_cams=c.get("max_cams", 3),
        img=c.get("img", 128),
        history=c.get("history", 1),
        num_kp=c.get("num_kp", 48),
        pooled=c.get("pooled", 96),
        hidden=c["hidden"],
        rank=c["rank"],
        bias_delta=c.get("bias_delta", True),
        share_b=c.get("share_b", True),
        num_tasks=len(tasks),
        use_film=use_film,
        per_task_norm=per_task_norm,
    ).to(dev)
    for n in tasks:
        model.add_task(n, dev)
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model, tasks, c


__all__ = [
    "ACJepaAux",
    "ConvEncoderMultiFrame",
    "FrameHistoryBuffer",
    "IsotropicDemandRegularizer",
    "UnifiedCNNJepaPolicy",
    "build_episode_index",
    "canonical_transmission_capacity",
    "compute_effective_rank",
    "compute_per_camera_erank",
    "decode_jpeg_frame",
    "ema_momentum_schedule",
    "infer_keep_every",
    "load_unified_cnn_jepa",
    "pack_jpeg_frames",
    "per_camera_excitation_capacity",
    "random_shift_consistent",
    "relative_excitation_capacity",
    "sample_drq_shift",
]
