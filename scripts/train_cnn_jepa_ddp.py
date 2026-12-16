"""End-to-end 1-GPU / 4-GPU DDP trainer for UnifiedCNNJepaPolicy (High-Throughput Edition):
  - 1-frame or 2-frame stacked [prev_rgb, curr_rgb] ConvEncoderMultiFrame (~0.78M params; +2.6K for history=2)
  - Shared 3-layer 512-wide LowRankMLP base + shared down-projections B + per-task low-rank deltas (~18K/task)
  - Training-time PackedTaskDeltas (6 contiguous tensors -> ~50 DDP tensors total, find_unused_parameters=False,
    100% identical saved UnifiedCNNJepaPolicy checkpoint format!)
  - Stratified all-task DDP partitioning when world * tasks_per_gpu >= n_tasks (100% of tasks updated every step!)
  - Optional shared /dev/shm read-only mmap raw uint8 RGB cache (--raw-cache-gb, zero duplication across DDP ranks!)
  - Zero-sync training loop (diagnostics/erank gated to periodic rank-0 steps; batched 2B EMA target_encode;
    foreach EMA update; bf16 Tensor Core autocast for CNN + MLP + proj + predictor; fp32 for SADL/SIGReg/loss)
  - Optional Action-Conditioned JEPA (--jepa-weight > 0), SIGReg (--sigreg-weight > 0), SADL (--sadl-weight > 0)
  - ALL auxiliary modules strictly EXCLUDED from the saved deployment checkpoint (0 extra inference params!).
"""

import argparse
import atexit
from collections import Counter
import datetime
import glob
import json
import math
import mmap
import multiprocessing as mp
import os
import random
import sys
import time
import warnings

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, IterableDataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from solved_jepa.lowrank import _prefix  # noqa: E402
from solved_jepa.unified_cnn_jepa import (  # noqa: E402
    ACJepaAux,
    UnifiedCNNJepaPolicy,
    build_episode_index,
    compute_per_camera_erank,
    decode_jpeg_frame,
    ema_momentum_schedule,
    infer_keep_every,
)


def _parse_tag_list(items):
    if not items:
        return []
    out = []
    seen = set()
    for item in items:
        for tok in item.split(","):
            tok = tok.strip()
            if tok and tok not in seen:
                seen.add(tok)
                out.append(tok)
    return out


def _cleanup_stale_shm():
    """Remove any leftover /dev/shm/sjepa_raw_<pid>.bin files belonging to dead PIDs."""
    for path in glob.glob("/dev/shm/sjepa_raw_*.bin"):
        try:
            base = os.path.basename(path)
            pid_str = base.replace("sjepa_raw_", "").replace(".bin", "")
            pid = int(pid_str)
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                os.unlink(path)
            except PermissionError:
                pass
        except Exception:
            pass


def _decode_task_to_shm(args):
    """Standalone spawn-safe worker: decodes one task's JPEGs straight into its disjoint /dev/shm mmap slice."""
    shm_path, pt_path, byte_off, n_f, c_use, img = args
    import mmap as _mmap
    import os as _os
    import numpy as _np
    import torch as _torch
    import torch.nn.functional as _F
    import torchvision.io as _tvio

    _torch.set_num_threads(1)
    d = _torch.load(pt_path, map_location="cpu", weights_only=False)
    jbuf = d["jpg_buf"]
    joff = d["jpg_off"]
    fd = _os.open(shm_path, _os.O_RDWR)
    mm = _mmap.mmap(fd, 0, access=_mmap.ACCESS_WRITE)
    _os.close(fd)
    arr = None
    try:
        arr = _np.frombuffer(
            mm, dtype=_np.uint8, count=n_f * c_use * 3 * img * img, offset=byte_off
        ).reshape(n_f, c_use, 3, img, img)
        for idx in range(n_f):
            for c in range(c_use):
                s = int(joff[idx, c, 0])
                ln = int(joff[idx, c, 1])
                if ln > 0:
                    im = _tvio.decode_jpeg(jbuf[s:s + ln])
                    if im.shape[1] != img or im.shape[2] != img:
                        im = (
                            _F.interpolate(im[None].float(), size=(img, img), mode="bilinear", align_corners=False)[0]
                            .round().clamp(0, 255).to(_torch.uint8)
                        )
                    arr[idx, c] = im.numpy()
    finally:
        del arr
        mm.close()
    return n_f


def build_shared_raw_cache(tasks_list, max_cams, img, max_gb, rank, is_ddp):
    """Rank 0 decodes as many tasks as fit in `max_gb` GiB into one /dev/shm mmap file shared read-only by all ranks.
    Uses a GIL-free multiprocessing(spawn) pool (~36 workers -> ~30s for 150 GiB!).
    Returns (shm_path_or_None, meta_by_tid_dict) where meta_by_tid[tid] = (byte_offset, n_frames, c_use, img).
    """
    if max_gb <= 0.0 or not os.path.isdir("/dev/shm"):
        return None, {}

    shm_path = None
    meta = {}

    if rank == 0:
        _cleanup_stale_shm()
        st = os.statvfs("/dev/shm")
        avail_bytes = st.f_bavail * st.f_frsize
        # Keep at least 24 GiB headroom in /dev/shm for PyTorch IPC / DataLoader
        budget_bytes = int(min(max_gb * (1024 ** 3), max(0, avail_bytes - 24 * (1024 ** 3))))

        # Sort tasks by raw byte size ascending so we pack maximum number of tasks into budget
        order = []
        for tid, td in enumerate(tasks_list):
            n_f = len(td["p"])
            c_use = min(max_cams, int(td["jpg_off"].shape[1]))
            nbytes = n_f * c_use * 3 * img * img
            order.append((nbytes, tid, n_f, c_use))
        order.sort(key=lambda x: x[0])

        cursor = 0
        work = []
        for nbytes, tid, n_f, c_use in order:
            if cursor + nbytes <= budget_bytes:
                meta[tid] = (cursor, n_f, c_use, img)
                work.append((tid, cursor, n_f, c_use))
                cursor += nbytes

        if work:
            t0 = time.time()
            shm_path = f"/dev/shm/sjepa_raw_{os.getpid()}.bin"
            fd = os.open(shm_path, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
            try:
                os.ftruncate(fd, cursor)
            finally:
                os.close(fd)

            # Dispatch largest tasks first for optimal load balancing across workers
            work_args = [
                (shm_path, tasks_list[tid]["pt_path"], byte_off, n_f, c_use, img)
                for tid, byte_off, n_f, c_use in reversed(work)
            ]
            n_procs = min(36, len(work_args), max(4, (os.cpu_count() or 8) - 4))
            ctx = mp.get_context("spawn")
            with ctx.Pool(processes=n_procs) as pool:
                for _ in pool.imap_unordered(_decode_task_to_shm, work_args, chunksize=1):
                    pass
            gb = cursor / (1024 ** 3)
            print(
                f"[RawCache] Pre-decoded {len(work)}/{len(tasks_list)} tasks ({gb:.2f} GiB) "
                f"into shared {shm_path} in {time.time() - t0:.1f}s ({n_procs} spawn procs)",
                flush=True,
            )

    if is_ddp:
        obj = [shm_path, meta]
        dist.broadcast_object_list(obj, src=0)
        shm_path, meta = obj[0], obj[1]

    # Free per-rank JPEG buffers for all tasks that are now in shared raw cache!
    if shm_path and meta:
        for tid in meta:
            tasks_list[tid]["jpg_buf"] = None

    return shm_path, meta


def _open_shm_views(shm_path, meta):
    """Open read-only mmap and return (mm, views_by_tid) where views_by_tid[tid] is torch.uint8 [N, c_use, 3, H, W]."""
    if not shm_path or not meta:
        return None, {}
    fd = os.open(shm_path, os.O_RDONLY)
    try:
        mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
    finally:
        os.close(fd)
    views = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for tid, (byte_off, n_f, c_use, img) in meta.items():
            v = np.frombuffer(mm, dtype=np.uint8, count=n_f * c_use * 3 * img * img, offset=byte_off)
            views[tid] = torch.from_numpy(v.reshape(n_f, c_use, 3, img, img))
    return mm, views


def _decode_stacked_frame(jbuf, joff, idx, prev_idx, history, max_cams, img):
    """Decode [max_cams, 3*history, img, img] uint8 frame + cam_mask [max_cams], reusing decode if prev_idx == idx."""
    im_c, mk_c = decode_jpeg_frame(jbuf, joff[idx], max_cams=max_cams, img=img)
    if history == 1:
        return im_c, mk_c, im_c, None
    if prev_idx == idx:
        im_p = im_c
    else:
        im_p, _ = decode_jpeg_frame(jbuf, joff[prev_idx], max_cams=max_cams, img=img)
    stacked = torch.cat([im_p, im_c], dim=1)  # [max_cams, 6, H, W]
    return stacked, mk_c, im_c, im_p


def _get_stacked_frame_any(td, raw_view, idx, prev_idx, history, max_cams, img):
    """Fetch [max_cams, 3*history, img, img] uint8 frame + cam_mask [max_cams] from either raw_view or JPEG."""
    if raw_view is not None:
        c_use = raw_view.shape[1]
        out = torch.zeros((max_cams, 3 * history, img, img), dtype=torch.uint8)
        if history == 1:
            out[:c_use] = raw_view[idx]
        else:
            out[:c_use, :3] = raw_view[prev_idx]
            out[:c_use, 3:6] = raw_view[idx]
        mk_c = td["cam_mask_f"][idx]
        return out, mk_c
    stacked, mk_c, _, _ = _decode_stacked_frame(
        td["jpg_buf"], td["jpg_off"], idx, prev_idx, history, max_cams, img
    )
    return stacked, mk_c


class PackedTaskDeltas(nn.Module):
    """Packs all N_tasks per-task low-rank deltas (and optional visual FiLM gamma/beta) into contiguous
    nn.Parameters ([N, *shape]). Eliminates 1,062+ tiny separate ParameterDict entries during DDP training
    -> enables DDP(find_unused_parameters=False) and 10x faster AdamW/clip_grad_norm!
    Syncs cleanly from/to UnifiedCNNJepaPolicy for 100% identical checkpoint format.
    """

    def __init__(self, policy, task_names):
        super().__init__()
        self.task_names = list(task_names)
        self.items = list(policy.lay.items)
        self.use_film = bool(getattr(policy, "use_film", False)) and (getattr(policy, "film", None) is not None)
        self.packed = nn.ParameterDict()
        for kind, l, _ in self.items:
            stacked = torch.stack([
                policy.mlp.delta[_prefix(n) + f"{kind}{l}"].detach().clone()
                for n in self.task_names
            ], dim=0)
            self.packed[f"{kind}{l}"] = nn.Parameter(stacked)
        if self.use_film:
            fg = torch.stack([policy.film[_prefix(n) + "fg"].detach().clone() for n in self.task_names], dim=0)
            fb = torch.stack([policy.film[_prefix(n) + "fb"].detach().clone() for n in self.task_names], dim=0)
            self.packed["film_fg"] = nn.Parameter(fg)
            self.packed["film_fb"] = nn.Parameter(fb)

    def gather(self, tids_tensor):
        """Gather [G, *shape] delta dict for task index tensor tids_tensor [G] on device."""
        return {
            (kind, l): self.packed[f"{kind}{l}"].index_select(0, tids_tensor)
            for kind, l, _ in self.items
        }

    def gather_film(self, tids_tensor):
        if not self.use_film:
            return None, None
        return (
            self.packed["film_fg"].index_select(0, tids_tensor),
            self.packed["film_fb"].index_select(0, tids_tensor),
        )

    @torch.no_grad()
    def sync_to_policy(self, policy):
        """Copy trained packed deltas & FiLM back into policy for validation / checkpoint saving."""
        for kind, l, _ in self.items:
            p_arr = self.packed[f"{kind}{l}"].data
            for i, n in enumerate(self.task_names):
                policy.mlp.delta[_prefix(n) + f"{kind}{l}"].data.copy_(p_arr[i])
        if self.use_film and getattr(policy, "film", None) is not None:
            fg_arr = self.packed["film_fg"].data
            fb_arr = self.packed["film_fb"].data
            for i, n in enumerate(self.task_names):
                policy.film[_prefix(n) + "fg"].data.copy_(fg_arr[i])
                policy.film[_prefix(n) + "fb"].data.copy_(fb_arr[i])


class MultiTaskJpegStream(IterableDataset):
    """Infinite stream of multi-task mini-batches supporting shared /dev/shm raw cache + JPEG fallback,
    history in {1, 2}, optional AC-JEPA future frames, and stratified all-task DDP partitioning!

    Yields:
      (tids_t, imgs, cmask, prop, act, amask, adim, fut_imgs, fut_valid)
    """

    def __init__(self, tasks_list, names, p_max, y_max, max_cams, img, history, use_jepa,
                 g_local, k_frames, seed, rank, world, shm_path=None, raw_meta=None,
                 expert_sample_ratio=0.5, sample_weights=None):
        super().__init__()
        self.tasks_list = tasks_list
        self.names = names
        self.p_max = p_max
        self.y_max = y_max
        self.max_cams = max_cams
        self.img = img
        self.history = history
        self.in_ch = 3 * history
        self.use_jepa = use_jepa
        self.g_local = min(g_local, len(names))
        self.k_frames = k_frames
        self.seed = seed
        self.rank = rank
        self.world = world
        self.shm_path = shm_path
        self.raw_meta = raw_meta or {}
        self.expert_sample_ratio = float(expert_sample_ratio)
        self.sample_weights = [float(w) for w in sample_weights] if sample_weights is not None else None

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi is not None else 0
        # Independent frame-sampling RNG per (rank, worker)
        rng = random.Random(self.seed * 10000 + self.rank * 100 + wid)
        # Synchronized permutation RNG across all ranks for the same worker id -> exact global task mix!
        perm_rng = random.Random(self.seed * 100000 + wid)
        mm, raw_views = _open_shm_views(self.shm_path, self.raw_meta)

        n_tasks = len(self.names)
        G = self.g_local
        K = self.k_frames
        C = self.max_cams
        H = self.img
        IC = self.in_ch
        need = self.world * G
        stratified = (need >= n_tasks)
        use_weighted_deck = (
            self.sample_weights is not None
            and len(self.sample_weights) == n_tasks
            and (max(self.sample_weights) - min(self.sample_weights)) > 1e-4
        )
        deck = None
        deck_pos = 0
        if use_weighted_deck:
            deck_len = max(need * 10, n_tasks * 10)
            w_sum = sum(self.sample_weights)
            deck = []
            for tid, w in enumerate(self.sample_weights):
                cnt = max(2, int(round(deck_len * (w / w_sum))))
                deck.extend([tid] * cnt)
            perm_rng.shuffle(deck)
            deck_pos = 0

        try:
            while True:
                if use_weighted_deck:
                    if deck_pos + need <= len(deck):
                        global_tids = deck[deck_pos:deck_pos + need]
                        deck_pos += need
                    else:
                        rem = deck[deck_pos:]
                        perm_rng.shuffle(deck)
                        take = need - len(rem)
                        global_tids = rem + deck[:take]
                        deck_pos = take
                    tids = global_tids[self.rank * G:(self.rank + 1) * G]
                elif stratified:
                    perm = list(range(n_tasks))
                    perm_rng.shuffle(perm)
                    while len(perm) < need:
                        perm = perm + perm[:need - len(perm)]
                    tids = perm[self.rank * G:(self.rank + 1) * G]
                else:
                    tids = rng.sample(range(n_tasks), G)

                tids_t = torch.tensor(tids, dtype=torch.int64)
                tweight = torch.tensor([self.tasks_list[tid]["loss_w"] for tid in tids], dtype=torch.float32)
                imgs = torch.zeros((G, K, C, IC, H, H), dtype=torch.uint8)
                cmask = torch.zeros((G, K, C), dtype=torch.float32)
                prop = torch.zeros((G, K, self.p_max), dtype=torch.float32)
                act = torch.zeros((G, K, self.y_max), dtype=torch.float32)
                amask = torch.zeros((G, K, self.y_max), dtype=torch.float32)
                adim = torch.zeros((G, K), dtype=torch.float32)
                if self.use_jepa:
                    fut_imgs = torch.zeros((G, K, C, IC, H, H), dtype=torch.uint8)
                    fut_valid = torch.zeros((G, K), dtype=torch.float32)
                else:
                    fut_imgs = torch.empty(0, dtype=torch.uint8)
                    fut_valid = torch.empty(0, dtype=torch.float32)

                for gi, tid in enumerate(tids):
                    td = self.tasks_list[tid]
                    tr = td["tr"]
                    tr_exp = td.get("tr_exp")
                    tr_dag = td.get("tr_dag")
                    ntr = len(tr)
                    ad = td["act_dim"]
                    pd = td["p"].shape[1]
                    prev_arr = td["prev_idx"]
                    fut_arr = td["fut_idx"]
                    fval_arr = td["fut_valid"]
                    fprev_arr = td["fut_prev_idx"]
                    amask[gi, :, :ad] = 1.0
                    adim[gi, :] = float(ad)

                    # Curated DAgger sampling: preserve clean drv==0 expert ratio so failed rounds never drown out expert data!
                    if (
                        self.expert_sample_ratio > 0.0
                        and tr_exp is not None and len(tr_exp) > 0
                        and tr_dag is not None and len(tr_dag) > 0
                    ):
                        k_exp = max(1, min(K - 1, int(round(K * self.expert_sample_ratio))))
                        k_dag = K - k_exp
                        n_exp, n_dag = len(tr_exp), len(tr_dag)
                        sel_list = (
                            [int(tr_exp[rng.randrange(n_exp)]) for _ in range(k_exp)]
                            + [int(tr_dag[rng.randrange(n_dag)]) for _ in range(k_dag)]
                        )
                        idxs = torch.tensor(sel_list, dtype=torch.int64)
                    else:
                        idxs = tr[torch.tensor([rng.randrange(ntr) for _ in range(K)], dtype=torch.int64)]

                    rv = raw_views.get(tid)
                    if rv is not None:
                        c_use = rv.shape[1]
                        pidxs = prev_arr[idxs]
                        if self.history == 1:
                            imgs[gi, :, :c_use] = rv[idxs]
                        else:
                            imgs[gi, :, :c_use, :3] = rv[pidxs]
                            imgs[gi, :, :c_use, 3:6] = rv[idxs]
                        cmask[gi] = td["cam_mask_f"][idxs]
                        prop[gi, :, :pd] = td["p"][idxs]
                        act[gi, :, :ad] = td["y"][idxs, :ad]
                        if self.use_jepa:
                            fvs = fval_arr[idxs]
                            fut_valid[gi] = fvs
                            fidxs = fut_arr[idxs]
                            if self.history == 1:
                                fut_imgs[gi, :, :c_use] = rv[fidxs]
                            else:
                                fpidxs = fprev_arr[idxs]
                                fut_imgs[gi, :, :c_use, :3] = rv[fpidxs]
                                fut_imgs[gi, :, :c_use, 3:6] = rv[fidxs]
                    else:
                        jbuf = td["jpg_buf"]
                        joff = td["jpg_off"]
                        for ki, idx in enumerate(idxs.tolist()):
                            pidx = int(prev_arr[idx])
                            stacked, mk_c, im_c, im_p = _decode_stacked_frame(
                                jbuf, joff, idx, pidx, self.history, C, H
                            )
                            imgs[gi, ki] = stacked
                            cmask[gi, ki] = mk_c
                            prop[gi, ki, :pd] = td["p"][idx]
                            act[gi, ki, :ad] = td["y"][idx, :ad]
                            if self.use_jepa:
                                fv = float(fval_arr[idx])
                                fut_valid[gi, ki] = fv
                                if fv > 0.0:
                                    fidx = int(fut_arr[idx])
                                    im_f, _ = decode_jpeg_frame(jbuf, joff[fidx], max_cams=C, img=H)
                                    if self.history == 1:
                                        fut_imgs[gi, ki] = im_f
                                    else:
                                        fpidx = int(fprev_arr[idx])
                                        if fpidx == idx:
                                            im_fp = im_c
                                        elif fpidx == pidx and im_p is not None:
                                            im_fp = im_p
                                        elif fpidx == fidx:
                                            im_fp = im_f
                                        else:
                                            im_fp, _ = decode_jpeg_frame(jbuf, joff[fpidx], max_cams=C, img=H)
                                        fut_imgs[gi, ki, :, :3] = im_fp
                                        fut_imgs[gi, ki, :, 3:6] = im_f

                yield (tids_t, tweight, imgs, cmask, prop, act, amask, adim, fut_imgs, fut_valid)
        finally:
            rv = None
            raw_views.clear()
            if mm is not None:
                try:
                    mm.close()
                except BufferError:
                    pass


class SingleTaskJpegStream(IterableDataset):
    """Infinite stream for frozen-base delta adaptation of a single held-out task."""

    def __init__(self, td, p_max, max_cams, img, history, batch_size, seed):
        super().__init__()
        self.td = td
        self.p_max = p_max
        self.max_cams = max_cams
        self.img = img
        self.history = history
        self.in_ch = 3 * history
        self.batch_size = batch_size
        self.seed = seed

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi is not None else 0
        rng = random.Random(self.seed * 10000 + wid)
        td = self.td
        tr = td["tr"]
        ntr = len(tr)
        ad = td["act_dim"]
        pd = td["p"].shape[1]
        jbuf = td["jpg_buf"]
        joff = td["jpg_off"]
        prev_arr = td["prev_idx"]
        B = self.batch_size
        C = self.max_cams
        H = self.img
        IC = self.in_ch

        while True:
            imgs = torch.zeros((B, C, IC, H, H), dtype=torch.uint8)
            cmask = torch.zeros((B, C), dtype=torch.float32)
            prop = torch.zeros((B, self.p_max), dtype=torch.float32)
            act = torch.zeros((B, ad), dtype=torch.float32)
            for bi in range(B):
                idx = int(tr[rng.randrange(ntr)])
                pidx = int(prev_arr[idx])
                stacked, mk_c, _, _ = _decode_stacked_frame(
                    jbuf, joff, idx, pidx, self.history, C, H
                )
                imgs[bi] = stacked
                cmask[bi] = mk_c
                prop[bi, :pd] = td["p"][idx]
                act[bi] = td["y"][idx, :ad]
            yield (imgs, cmask, prop, act)


def load_all_tasks(data_dirs, explicit_tasks=None, holdout_tasks=None, jepa_horizon=2):
    where = {}
    for d in data_dirs:
        for f in sorted(os.listdir(d)):
            if f.endswith(".pt"):
                where[f[:-3]] = os.path.join(d, f)

    holdout_list = _parse_tag_list(holdout_tasks)
    if explicit_tasks:
        names = _parse_tag_list(explicit_tasks)
        for h in holdout_list:
            if h not in names:
                names.append(h)
    else:
        names = sorted(where.keys())

    missing = [n for n in names if n not in where]
    if missing:
        raise FileNotFoundError(f"Missing .pt files in {data_dirs}: {missing}")

    tasks_list = []
    p_max, y_max, max_cams = 0, 0, 3
    img = 128
    total_frames = 0
    total_jpg_bytes = 0
    for n in names:
        d = torch.load(where[n], map_location="cpu", weights_only=False)
        ep = d["ep"].long()
        drv = d["drv"].long() if "drv" in d else torch.zeros_like(ep)
        val = (ep % 10 == 9)
        tr = (~val).nonzero(as_tuple=False).squeeze(1)
        va = val.nonzero(as_tuple=False).squeeze(1)
        if len(va) == 0:
            va = tr[:min(64, len(tr))]
        tr_exp = ((~val) & (drv == 0)).nonzero(as_tuple=False).squeeze(1)
        tr_dag = ((~val) & (drv > 0)).nonzero(as_tuple=False).squeeze(1)
        p = d["p"].float()
        y = d["y"].float()
        ad = int(d.get("act_dim", y.shape[1]))
        p_max = max(p_max, p.shape[1])
        y_max = max(y_max, ad)
        img = int(d.get("img", 128))
        episode_len = int(d.get("episode_len", 0))
        keep_every = int(d["keep_every"]) if "keep_every" in d and int(d["keep_every"]) > 0 else infer_keep_every(ep, episode_len)
        prev_idx, fut_idx, fut_valid, fut_prev_idx, prev_step = build_episode_index(
            ep, keep_every=keep_every, jepa_horizon=jepa_horizon
        )
        prev_stride = prev_step * keep_every
        joff = d["jpg_off"]
        c_use = min(max_cams, int(joff.shape[1]))
        cam_mask_f = torch.zeros((len(p), max_cams), dtype=torch.float32)
        cam_mask_f[:, :c_use] = (joff[:, :c_use, 1] > 0).float()

        total_frames += len(p)
        total_jpg_bytes += d["jpg_buf"].numel()
        stat_idx = tr_exp if len(tr_exp) > 1 else tr
        act_var = float(y[stat_idx, :ad].var().item()) if len(stat_idx) > 1 else 0.1
        tasks_list.append(dict(
            name=n,
            pt_path=where[n],
            jpg_buf=d["jpg_buf"],
            jpg_off=joff,
            cam_mask_f=cam_mask_f,
            p=p,
            y=y,
            ep=ep,
            drv=drv,
            tr=tr,
            tr_exp=tr_exp,
            tr_dag=tr_dag,
            va=va,
            act_dim=ad,
            act_var=act_var,
            loss_w=1.0,
            n_cams=int(d.get("n_cams", joff.shape[1])),
            simulator=d.get("simulator", "?"),
            episode_len=episode_len,
            keep_every=keep_every,
            prev_step=prev_step,
            prev_stride=prev_stride,
            prev_idx=prev_idx,
            fut_idx=fut_idx,
            fut_valid=fut_valid,
            fut_prev_idx=fut_prev_idx,
        ))
    return names, tasks_list, p_max, y_max, max_cams, img, total_frames, total_jpg_bytes


@torch.no_grad()
def evaluate_val(model, names, tasks_list, p_max, y_max, max_cams, img, history, dev,
                 max_per_task=128, raw_views=None):
    """Compute validation MSE (normalized unit-variance & raw native action space) AND encoder erank(H)."""
    was_training = model.training
    model.eval()
    tot_delta, tot_base, tot_raw = 0.0, 0.0, 0.0
    per_task = {}
    all_vis = []
    all_cm = []
    in_ch = 3 * history
    raw_views = raw_views or {}
    for tid, (n, td) in enumerate(zip(names, tasks_list)):
        va = td["va"]
        step = max(1, len(va) // max_per_task)
        sel = va[::step][:max_per_task]
        K = len(sel)
        imgs = torch.zeros((1, K, max_cams, in_ch, img, img), dtype=torch.uint8)
        cmask = torch.zeros((1, K, max_cams), dtype=torch.float32)
        prop = torch.zeros((1, K, p_max), dtype=torch.float32)
        act = torch.zeros((1, K, y_max), dtype=torch.float32)
        ad = td["act_dim"]
        pd = td["p"].shape[1]
        prev_arr = td["prev_idx"]
        rv = raw_views.get(tid)
        for ki, idx in enumerate(sel.tolist()):
            stacked, mk_c = _get_stacked_frame_any(td, rv, idx, int(prev_arr[idx]), history, max_cams, img)
            imgs[0, ki] = stacked
            cmask[0, ki] = mk_c
            prop[0, ki, :pd] = td["p"][idx]
            act[0, ki, :ad] = td["y"][idx, :ad]
        imgs_g = imgs.to(dev, non_blocking=True)
        cmask_g = cmask.to(dev, non_blocking=True)
        prop_g = prop.to(dev, non_blocking=True)
        act_g = act.to(dev, non_blocking=True)
        tidx = model.task_to_idx.get(n, tid)
        tid_g = torch.tensor([tidx], dtype=torch.int64, device=dev)
        pred, vis = model.forward_batch_tasks([n], imgs_g, cmask_g, prop_g, tids=tid_g, augment=False, return_vis=True)
        pred_b = model.forward_batch_tasks([n], imgs_g, cmask_g, prop_g, tids=tid_g, augment=False, base_only=True)
        act_norm = model.normalize_act(act_g, tid_g)
        m_d = F.mse_loss(pred[0, :, :ad], act_norm[0, :, :ad]).item()
        m_b = F.mse_loss(pred_b[0, :, :ad], act_norm[0, :, :ad]).item()
        pred_raw = model.denormalize_act(pred[0], tidx, act_dim=ad)
        m_raw = F.mse_loss(pred_raw, act_g[0, :, :ad]).item()
        per_task[n] = m_d
        tot_delta += m_d
        tot_base += m_b
        tot_raw += m_raw
        all_vis.append(vis[0].cpu())
        all_cm.append(cmask[0].cpu())
    if was_training:
        model.train()
    if all_vis:
        vis_cat = torch.cat(all_vis, dim=0)
        cm_cat = torch.cat(all_cm, dim=0)
        erank_h = compute_per_camera_erank(vis_cat, cm_cat, max_cams, model.cam_dim)
    else:
        erank_h = 0.0
    denom = max(1, len(names))
    return tot_delta / denom, tot_base / denom, per_task, erank_h, tot_raw / denom


def adapt_holdout_tasks(raw_model, holdout_names, holdout_tasks_list, p_max, y_max, max_cams, img,
                        history, adapt_steps, adapt_batch, adapt_lr, wd, num_workers, seed, dev):
    """Freeze encs + mlp.base + mlp.B + all seen deltas, and fit ONLY each held-out task's ~18K low-rank delta."""
    for q in raw_model.parameters():
        q.requires_grad_(False)
    raw_model.encs.eval()
    raw_model.mlp.train()

    holdout_val = {}
    holdout_base = {}
    pin = (dev.type == "cuda")
    adapt_workers = min(4, num_workers)

    for hi, (hn, htd) in enumerate(zip(holdout_names, holdout_tasks_list)):
        t_h = time.time()
        raw_model.add_task(hn, dev)
        task_params = raw_model.mlp.task_parameters(hn)
        assert all(q.requires_grad for q in task_params)
        delta_n = sum(q.numel() for q in task_params)

        try:
            opt = torch.optim.AdamW(task_params, lr=adapt_lr, weight_decay=wd, fused=(dev.type == "cuda"))
        except Exception:
            opt = torch.optim.AdamW(task_params, lr=adapt_lr, weight_decay=wd)
        warmup = min(100, max(10, adapt_steps // 20))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lambda s: min(1.0, (s + 1) / warmup) * (0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(s, adapt_steps) / max(1, adapt_steps)))),
        )

        ds = SingleTaskJpegStream(htd, p_max, max_cams, img, history, adapt_batch, seed + 100 + hi)
        loader = DataLoader(
            ds, batch_size=None, num_workers=adapt_workers,
            pin_memory=pin, prefetch_factor=4 if adapt_workers > 0 else None,
            persistent_workers=False,
        )
        it = iter(loader)
        ad = htd["act_dim"]
        run_l, n_l = 0.0, 0
        for step in range(1, adapt_steps + 1):
            imgs, cmask, prop, act = next(it)
            imgs_g = imgs.to(dev, non_blocking=True)
            cmask_g = cmask.to(dev, non_blocking=True)
            prop_g = prop.to(dev, non_blocking=True)
            act_g = act.to(dev, non_blocking=True)

            with torch.no_grad():
                vis = raw_model.encode_chw(imgs_g, cmask_g, augment=True)
            pn = (prop_g - raw_model.p_mean) / raw_model.p_std
            x = torch.cat([vis, pn], dim=-1)
            pred = raw_model.mlp(x, hn)[:, :ad]
            loss = F.mse_loss(pred, act_g)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(task_params, 5.0)
            opt.step()
            sched.step()
            run_l += loss.item()
            n_l += 1

        for q in task_params:
            q.requires_grad_(False)

        vd, vb, _, er_h, _ = evaluate_val(raw_model, [hn], [htd], p_max, y_max, max_cams, img, history, dev)
        holdout_val[hn] = vd
        holdout_base[hn] = vb
        print(
            f"  [Holdout adapt] {hn} ({delta_n} params, {adapt_steps} steps, {time.time() - t_h:.1f}s): "
            f"train_mse={run_l/max(1, n_l):.5f}, val_mse={vd:.5f} (base_only={vb:.5f}, erank={er_h:.1f})",
            flush=True,
        )

    _, _, _, holdout_erank, _ = evaluate_val(
        raw_model, holdout_names, holdout_tasks_list, p_max, y_max, max_cams, img, history, dev
    )
    mean_vd = sum(holdout_val.values()) / max(1, len(holdout_val))
    mean_vb = sum(holdout_base.values()) / max(1, len(holdout_base))
    return mean_vd, mean_vb, holdout_val, holdout_base, holdout_erank


def _parse_sim_overrides(spec):
    out = {}
    if not spec:
        return out
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok or ":" not in tok:
            continue
        k, v = tok.rsplit(":", 1)
        out[k.strip()] = float(v.strip())
    return out


def compute_task_sample_weights(
    seen_names,
    seen_tasks_list,
    sim_balance_alpha=0.0,
    eval_weights_jsonl="",
    mastered_weight=0.35,
    strong_weight=0.65,
    climb_weight=1.60,
    zero_weight=1.15,
    sim_diff_override="",
    min_w=0.25,
    max_w=3.50,
):
    """Compute per-task sampling weights (mean=1.0) combining simulator temperature balancing
    (N_sim^-alpha) and closed-loop mastery/difficulty reweighting (0 extra parameters)."""
    n = len(seen_names)
    if sim_balance_alpha <= 0.0 and not eval_weights_jsonl and not sim_diff_override:
        return [1.0] * n, {}

    sim_counts = Counter(td["simulator"] for td in seen_tasks_list)
    if sim_balance_alpha > 0.0:
        raw_sim = [float(sim_counts[td["simulator"]]) ** (-float(sim_balance_alpha)) for td in seen_tasks_list]
        med_sim = float(np.median(raw_sim)) if raw_sim else 1.0
        sim_ws = [min(3.0, max(0.5, w / max(med_sim, 1e-8))) for w in raw_sim]
    else:
        sim_ws = [1.0] * n

    eval_so = {}
    if eval_weights_jsonl and os.path.exists(eval_weights_jsonl):
        def _lbl_prio(lbl):
            if "r4" in lbl:
                return 4
            if "r3" in lbl:
                return 3
            if "r2" in lbl:
                return 2
            if "r1" in lbl:
                return 1
            if "final" in lbl:
                return 5
            return 0

        best = {}
        with open(eval_weights_jsonl, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                lbl = str(r.get("label", ""))
                if r.get("driver") == "expert" or lbl == "r0_expert":
                    continue
                tag = r.get("tag")
                if not tag or "success_once" not in r:
                    continue
                prio = _lbl_prio(lbl)
                prev = best.get(tag)
                if prev is None or prio >= prev[0]:
                    best[tag] = (prio, float(r["success_once"]))
        eval_so = {k: v[1] for k, v in best.items()}

    overrides = _parse_sim_overrides(sim_diff_override)
    diff_ws = []
    for name, td in zip(seen_names, seen_tasks_list):
        sim = td["simulator"]
        if sim in overrides:
            diff_ws.append(overrides[sim])
        elif name in eval_so:
            so = eval_so[name]
            if so >= 0.95:
                diff_ws.append(float(mastered_weight))
            elif so >= 0.80:
                diff_ws.append(float(strong_weight))
            elif so >= 0.15:
                diff_ws.append(float(climb_weight))
            else:
                diff_ws.append(float(zero_weight))
        else:
            diff_ws.append(1.0)

    comb = [min(float(max_w), max(float(min_w), sw * dw)) for sw, dw in zip(sim_ws, diff_ws)]
    mean_c = sum(comb) / max(1, len(comb))
    norm_w = [w / max(mean_c, 1e-8) for w in comb]
    return norm_w, eval_so


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", nargs="+", required=True)
    p.add_argument("--tasks", nargs="*", default=None)
    p.add_argument("--holdout", nargs="*", default=None, help="Held-out tasks excluded from joint training, adapted on frozen base")
    p.add_argument("--init-ckpt", default=None, help="Optional warm-start checkpoint from previous DAgger round")
    p.add_argument("--history", type=int, choices=[1, 2], default=2)
    p.add_argument("--jepa-mode", choices=["delta", "static"], default="delta",
                   help="delta = Tangent-Bundle Delta-z AC-JEPA (open_solved_jepa); static = vanilla static AC-JEPA")
    p.add_argument("--jepa-weight", type=float, default=0.0, help="0 = off, >0 = AC-JEPA auxiliary loss weight (e.g. 0.2)")
    p.add_argument("--jepa-horizon", type=int, default=2, help="Future offset in stored frames within same episode")
    p.add_argument("--jepa-proj-dim", type=int, default=256, help="Projected JEPA space dimension for delta mode / SIGReg / SADL")
    p.add_argument("--jepa-pred-hidden", type=int, default=512)
    p.add_argument("--jepa-loss", choices=["smooth_l1", "mse"], default="smooth_l1")
    p.add_argument("--jepa-cos-weight", type=float, default=0.5, help="Cosine alignment weight in delta mode")
    p.add_argument("--jepa-shift-mode", choices=["same", "indep", "none"], default="same",
                   help="DrQ shift applied to future frame: same as (prev,curr), independent, or none")
    p.add_argument("--sigreg-weight", type=float, default=0.0, help="Demand regularizer weight on projected Z (e.g. 0.05)")
    p.add_argument("--sadl-weight", type=float, default=0.0, help="SADL one-sided supply deficit weight on CNN encoder H (e.g. 0.5)")
    p.add_argument("--sadl-snr", type=float, default=9.0)
    p.add_argument("--sadl-ridge", type=float, default=1e-3)
    p.add_argument("--ema-start", type=float, default=0.996)
    p.add_argument("--ema-end", type=float, default=0.9995)
    p.add_argument("--adapt-steps", type=int, default=2000, help="Frozen-base delta fit steps per held-out task")
    p.add_argument("--adapt-batch", type=int, default=64)
    p.add_argument("--adapt-lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--num-kp", type=int, default=48)
    p.add_argument("--pooled", type=int, default=96)
    p.add_argument("--no-bias-delta", action="store_true")
    p.add_argument("--no-film", action="store_true", help="Disable per-task visual FiLM on conv encoder outputs")
    p.add_argument("--no-per-task-norm", action="store_true", help="Fallback to global proprio normalization and raw unnormalized actions")
    p.add_argument("--drq-pad", type=int, default=1, help="DrQ random_shift pad in pixels (0 disables; auto-disabled in cooldown)")
    p.add_argument("--expert-sample-ratio", type=float, default=0.5,
                   help="Fraction of each task's batch sampled from clean drv==0 expert frames during DAgger (0=uniform)")
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--tasks-per-gpu", type=int, default=45)
    p.add_argument("--frames-per-task", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--raw-cache-gb", type=float, default=150.0,
                   help="Max GiB of /dev/shm shared raw uint8 RGB cache (0 disables)")
    p.add_argument("--lr", type=float, default=4.5e-4)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--warmup-steps", type=int, default=0, help="0 = auto min(500, steps//20)")
    p.add_argument("--var-weight-cap", type=float, default=6.0,
                   help="Gentle inverse-variance task loss weight cap for micro-action tasks like cartpole (0 disables)")
    p.add_argument("--huber-beta", type=float, default=0.0,
                   help="Scaled SmoothL1/Huber beta in normalized action space (0=pure MSE; e.g. 1.0 keeps exact MSE near 0 and bounds outlier gradients)")
    p.add_argument("--task-loss-cap", type=float, default=0.0,
                   help="Per-task mean loss soft gradient cap in normalized space (0=off; e.g. 1.0 prevents 0%-tasks from hijacking shared CNN gradients)")
    p.add_argument("--sim-balance-alpha", type=float, default=0.0,
                   help="Simulator temperature balancing exponent N_sim^-alpha (0=uniform per task; 0.5=sqrt simulator balance)")
    p.add_argument("--eval-weights-jsonl", default="",
                   help="Optional eval.jsonl path for closed-loop mastery/difficulty reweighting")
    p.add_argument("--mastered-weight", type=float, default=0.35, help="Difficulty weight for tasks with success_once >= 95%")
    p.add_argument("--strong-weight", type=float, default=0.65, help="Difficulty weight for tasks with 80% <= success_once < 95%")
    p.add_argument("--climb-weight", type=float, default=1.60, help="Difficulty weight for tasks in 15%-80% climbing zone")
    p.add_argument("--zero-weight", type=float, default=1.15, help="Difficulty weight for tasks with success_once < 15%")
    p.add_argument("--sim-diff-override", default="",
                   help="Optional comma list of Simulator:weight overrides for difficulty factor (e.g. 'Isaac Lab:1.25')")
    p.add_argument("--sample-weight-min", type=float, default=0.25)
    p.add_argument("--sample-weight-max", type=float, default=3.50)
    p.add_argument("--reset-sims", default="",
                   help="Optional comma list of simulators whose per-task deltas/FiLM/norm buffers are reset on --init-ckpt warm-start")
    p.add_argument("--proprio-drop-sims", default="",
                   help="Optional comma list of simulators to apply anti-copycat proprio dropout/noise during training (e.g. 'ManiSkill3')")
    p.add_argument("--proprio-drop-prob", type=float, default=0.0,
                   help="Per-frame probability of zeroing normalized proprio for tasks in --proprio-drop-sims (e.g. 0.35)")
    p.add_argument("--proprio-noise", type=float, default=0.0,
                   help="Gaussian noise std in normalized proprio space for tasks in --proprio-drop-sims (e.g. 0.10)")
    p.add_argument("--val-every", type=int, default=2500)
    p.add_argument("--save-every", type=int, default=2500,
                   help="Save atomic mid-training resume checkpoint <out>.resume.pt every N steps (0 disables)")
    p.add_argument("--auto-stop-bc", action="store_true",
                   help="Automatically detect BC val_mse plateau after --min-steps and run cosine cooldown")
    p.add_argument("--min-steps", type=int, default=8000,
                   help="Minimum steps before --auto-stop-bc can trigger plateau cooldown")
    p.add_argument("--plateau-rel-tol", type=float, default=0.03,
                   help="Relative val_mse improvement threshold below which BC is considered saturated")
    p.add_argument("--cooldown-steps", type=int, default=1500,
                   help="Cosine-LR cooldown steps executed once --auto-stop-bc triggers")
    p.add_argument("--diag-every", type=int, default=50,
                   help="How often rank 0 computes eigvalsh erank diagnostics (zero effect on gradients)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None, help="Override device (e.g. cpu); default cuda if available")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world > 1
    if is_ddp:
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=60))
        dev = torch.device(f"cuda:{local_rank}")
    elif a.device:
        dev = torch.device(a.device)
    else:
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(a.seed + rank)
    random.seed(a.seed + rank)
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    t0 = time.time()
    all_names, all_tasks_list, p_max, y_max, max_cams, img, total_frames, total_jpg_bytes = load_all_tasks(
        a.data_dir, explicit_tasks=a.tasks, holdout_tasks=a.holdout, jepa_horizon=a.jepa_horizon
    )
    holdout_set = set(_parse_tag_list(a.holdout))
    seen_names = [n for n in all_names if n not in holdout_set]
    seen_tasks_list = [td for n, td in zip(all_names, all_tasks_list) if n not in holdout_set]
    holdout_names = [n for n in all_names if n in holdout_set]
    holdout_tasks_list = [td for n, td in zip(all_names, all_tasks_list) if n in holdout_set]
    assert seen_names, "No seen tasks left after applying --holdout!"

    use_film = not a.no_film
    per_task_norm = not a.no_per_task_norm

    # With per-task per-dim action normalization, every task & dim is already unit-variance (~1.0), so no scalar var-weight hack is needed!
    if (not per_task_norm) and a.var_weight_cap > 0.0:
        raw_ws = [min(a.var_weight_cap, max(0.5, 0.10 / max(td["act_var"], 1e-4))) for td in seen_tasks_list]
        mean_w = sum(raw_ws) / max(1, len(raw_ws))
        for td, rw in zip(seen_tasks_list, raw_ws):
            td["loss_w"] = rw / mean_w
    else:
        for td in seen_tasks_list:
            td["loss_w"] = 1.0

    sample_weights, eval_so_map = compute_task_sample_weights(
        seen_names,
        seen_tasks_list,
        sim_balance_alpha=a.sim_balance_alpha,
        eval_weights_jsonl=a.eval_weights_jsonl,
        mastered_weight=a.mastered_weight,
        strong_weight=a.strong_weight,
        climb_weight=a.climb_weight,
        zero_weight=a.zero_weight,
        sim_diff_override=a.sim_diff_override,
        min_w=a.sample_weight_min,
        max_w=a.sample_weight_max,
    )
    if rank == 0 and (a.sim_balance_alpha > 0.0 or a.eval_weights_jsonl or a.sim_diff_override or a.huber_beta > 0.0 or a.task_loss_cap > 0.0):
        sim_tot_old = Counter(td["simulator"] for td in seen_tasks_list)
        sim_tot_new = Counter()
        for td, w in zip(seen_tasks_list, sample_weights):
            sim_tot_new[td["simulator"]] += w
        w_sum = sum(sample_weights)
        print(
            f"[BalancedMix] huber_beta={a.huber_beta}, task_loss_cap={a.task_loss_cap}, "
            f"sim_alpha={a.sim_balance_alpha}, eval_loaded={len(eval_so_map)}, "
            f"w_range=[{min(sample_weights):.2f}, {max(sample_weights):.2f}]",
            flush=True,
        )
        for sim in sorted(sim_tot_old):
            p_old = 100.0 * sim_tot_old[sim] / len(seen_tasks_list)
            p_new = 100.0 * sim_tot_new[sim] / max(w_sum, 1e-8)
            print(f"  sim {sim:20s}: {sim_tot_old[sim]:2d} tasks | {p_old:5.1f}% -> {p_new:5.1f}%", flush=True)

    use_jepa = a.jepa_weight > 0.0
    use_sigreg = a.sigreg_weight > 0.0
    use_sadl = a.sadl_weight > 0.0
    use_aux = use_jepa or use_sigreg or use_sadl
    need_proj = (use_jepa and a.jepa_mode == "delta") or use_sigreg or use_sadl
    g_local = min(a.tasks_per_gpu, len(seen_names))
    stratified = (world * g_local >= len(seen_names))

    if rank == 0:
        ke_summary = {td["keep_every"] for td in all_tasks_list}
        print(
            f"[DDP world={world}, dev={dev}] seen={len(seen_names)}, holdout={len(holdout_names)}, "
            f"frames={total_frames}, {total_jpg_bytes / (1024**3):.2f} GB jpeg, "
            f"B_gpu={g_local}x{a.frames_per_task}={g_local*a.frames_per_task} (global={world*g_local*a.frames_per_task}, stratified={stratified}), "
            f"p_max={p_max}, y_max={y_max}, history={a.history}, "
            f"jepa=({a.jepa_mode}, w={a.jepa_weight}, h={a.jepa_horizon}), "
            f"sigreg_w={a.sigreg_weight}, sadl_w={a.sadl_weight}, "
            f"keep_every_set={sorted(ke_summary)}, loaded in {time.time() - t0:.1f}s",
            flush=True,
        )

    # Optional shared /dev/shm read-only mmap raw uint8 RGB cache (eliminates CPU JPEG decode bottleneck!)
    shm_path, raw_meta = build_shared_raw_cache(seen_tasks_list, max_cams, img, a.raw_cache_gb, rank, is_ddp)
    if rank == 0 and shm_path:
        def _rm_shm(p_del=shm_path):
            try:
                if os.path.exists(p_del):
                    os.unlink(p_del)
            except Exception:
                pass
        atexit.register(_rm_shm)

    val_mm, val_raw_views = _open_shm_views(shm_path, raw_meta) if (rank == 0 and shm_path) else (None, {})

    try:
        n_seen = len(seen_names)
        raw_model = UnifiedCNNJepaPolicy(
            d_out=y_max, p_max=p_max, max_cams=max_cams, img=img, history=a.history,
            num_kp=a.num_kp, pooled=a.pooled, hidden=a.hidden, rank=a.rank,
            bias_delta=not a.no_bias_delta, share_b=True,
            num_tasks=n_seen, use_film=use_film, per_task_norm=per_task_norm,
        ).to(dev)
        for n in seen_names:
            raw_model.add_task(n, dev)

        if per_task_norm:
            # Compute STRICTLY per-task proprio & per-dim action stats from drv==0 expert training frames (zero OOD poisoning!)
            pm_all = torch.zeros((n_seen, p_max), dtype=torch.float32)
            ps_all = torch.ones((n_seen, p_max), dtype=torch.float32)
            pv_all = torch.zeros((n_seen, p_max), dtype=torch.float32)
            am_all = torch.zeros((n_seen, y_max), dtype=torch.float32)
            as_all = torch.ones((n_seen, y_max), dtype=torch.float32)
            alo_all = torch.full((n_seen, y_max), -1.0, dtype=torch.float32)
            ahi_all = torch.full((n_seen, y_max), 1.0, dtype=torch.float32)

            for tid, td in enumerate(seen_tasks_list):
                stat_idx = td["tr_exp"] if len(td["tr_exp"]) > 1 else td["tr"]
                sel = stat_idx[::max(1, len(stat_idx) // 4000)][:4000]
                pd = td["p"].shape[1]
                ad = td["act_dim"]
                p_sub = td["p"][sel].double()
                y_sub = td["y"][sel, :ad].double()
                pm_t = p_sub.mean(dim=0)
                ps_t = p_sub.std(dim=0, unbiased=False)
                ps_t = torch.where(ps_t < 1e-4, torch.ones_like(ps_t), ps_t.clamp_min(1e-2))
                pm_all[tid, :pd] = pm_t.float()
                ps_all[tid, :pd] = ps_t.float()
                pv_all[tid, :pd] = 1.0

                am_t = y_sub.mean(dim=0)
                as_t = y_sub.std(dim=0, unbiased=False)
                as_t = torch.where(as_t < 1e-4, torch.ones_like(as_t), as_t.clamp_min(1e-2))
                am_all[tid, :ad] = am_t.float()
                as_all[tid, :ad] = as_t.float()
                # Safe native inference bounds: [-1, 1] for standard bounded tasks; empirical margin for unclipped Isaac rsl_rl_mlp
                y_min = td["y"][stat_idx, :ad].min(dim=0).values
                y_max_v = td["y"][stat_idx, :ad].max(dim=0).values
                if float(y_min.min().item()) < -1.02 or float(y_max_v.max().item()) > 1.02:
                    span = (y_max_v - y_min).clamp_min(1.0)
                    alo_all[tid, :ad] = (y_min - 0.15 * span).float()
                    ahi_all[tid, :ad] = (y_max_v + 0.15 * span).float()
                else:
                    alo_all[tid, :ad] = -1.0
                    ahi_all[tid, :ad] = 1.0

            raw_model.p_mean.copy_(pm_all.to(dev))
            raw_model.p_std.copy_(ps_all.to(dev))
            raw_model.p_valid.copy_(pv_all.to(dev))
            raw_model.a_mean.copy_(am_all.to(dev))
            raw_model.a_std.copy_(as_all.to(dev))
            raw_model.a_lo.copy_(alo_all.to(dev))
            raw_model.a_hi.copy_(ahi_all.to(dev))
        else:
            s1 = torch.zeros(p_max, dtype=torch.float64)
            s2 = torch.zeros(p_max, dtype=torch.float64)
            cnt = 0
            for td in seen_tasks_list:
                tr = td["tr"]
                sel = tr[::max(1, len(tr) // 1000)][:1000]
                pp = torch.zeros((len(sel), p_max), dtype=torch.float64)
                pd = td["p"].shape[1]
                pp[:, :pd] = td["p"][sel].double()
                s1 += pp.sum(0)
                s2 += (pp * pp).sum(0)
                cnt += len(sel)
            pm = s1 / max(1, cnt)
            ps = ((s2 / max(1, cnt) - pm ** 2).clamp_min(0) * cnt / max(1, cnt - 1)).sqrt().clamp_min(1e-3)
            raw_model.p_mean.copy_(pm.float().to(dev))
            raw_model.p_std.copy_(ps.float().to(dev))

        init_aux_sd = None
        if a.init_ckpt and os.path.exists(a.init_ckpt):
            ck0 = torch.load(a.init_ckpt, map_location=dev, weights_only=False)
            c0 = ck0["config"]
            if (
                c0["p_max"] == p_max
                and c0["d_out"] == y_max
                and c0["rank"] == a.rank
                and c0.get("history", 1) == a.history
                and bool(c0.get("use_film", False)) == use_film
                and bool(c0.get("per_task_norm", False)) == per_task_norm
            ):
                src_sd = ck0["model"] if "model" in ck0 else ck0["raw_model"]
                reset_sim_set = {s.strip() for s in a.reset_sims.split(",") if s.strip()}
                reset_tids = [i for i, td in enumerate(seen_tasks_list) if td["simulator"] in reset_sim_set]
                reset_prefixes = tuple(_prefix(seen_names[i]) for i in reset_tids)
                sd0 = {}
                for k, v in src_sd.items():
                    if k.startswith("jepa_aux."):
                        continue
                    if reset_prefixes and (k.startswith("mlp.delta.") or k.startswith("film.")):
                        subk = k.split(".", 2)[-1] if k.startswith("mlp.delta.") else k.split(".", 1)[-1]
                        if subk.startswith(reset_prefixes):
                            continue
                    sd0[k] = v
                # Preserve freshly computed per-task norm buffers for any reset simulators
                saved_fresh_norm = {}
                if per_task_norm and reset_tids:
                    for bname in ("p_mean", "p_std", "p_valid", "a_mean", "a_std", "a_lo", "a_hi"):
                        saved_fresh_norm[bname] = getattr(raw_model, bname).detach().clone()
                missing, unexpected = raw_model.load_state_dict(sd0, strict=False)
                if saved_fresh_norm:
                    idx_r = torch.tensor(reset_tids, dtype=torch.long, device=dev)
                    for bname, buf in saved_fresh_norm.items():
                        getattr(raw_model, bname)[idx_r] = buf[idx_r]
                if ck0.get("jepa_aux") is not None:
                    init_aux_sd = ck0["jepa_aux"]
                elif os.path.exists(a.init_ckpt + ".aux.pt"):
                    aux_ck = torch.load(a.init_ckpt + ".aux.pt", map_location=dev, weights_only=False)
                    init_aux_sd = aux_ck.get("jepa_aux", aux_ck)
                if rank == 0:
                    print(
                        f"Warm-started from {a.init_ckpt} (missing={len(missing)}, unexpected={len(unexpected)}, "
                        f"aux_restored={init_aux_sd is not None}, reset_sims={sorted(reset_sim_set)}/{len(reset_tids)} tasks)",
                        flush=True,
                    )

        # Pack all per-task deltas (+ FiLM) into contiguous tensors and freeze raw_model per-task ParameterDicts during DDP
        packed_deltas = PackedTaskDeltas(raw_model, seen_names).to(dev)
        for q in raw_model.mlp.delta.parameters():
            q.requires_grad_(False)
        if use_film and raw_model.film is not None:
            for q in raw_model.film.parameters():
                q.requires_grad_(False)

        jepa_aux = None
        aux_train_params = 0
        if use_aux:
            jepa_aux = ACJepaAux(
                vis_dim=raw_model.vis_dim,
                p_max=p_max,
                y_max=y_max,
                pred_hidden=a.jepa_pred_hidden,
                online_encs=raw_model.encs,
                jepa_mode=a.jepa_mode,
                proj_dim=a.jepa_proj_dim,
                loss_type=a.jepa_loss,
                cos_weight=a.jepa_cos_weight,
                sadl_snr=a.sadl_snr,
                sadl_ridge=a.sadl_ridge,
                num_tasks=n_seen,
                task_emb_dim=32,
            ).to(dev)
            if init_aux_sd is not None:
                jepa_aux.load_state_dict(init_aux_sd, strict=False)
            if not need_proj:
                for q in jepa_aux.proj.parameters():
                    q.requires_grad_(False)
            if not use_jepa:
                for q in jepa_aux.predictor.parameters():
                    q.requires_grad_(False)
                if jepa_aux.task_emb is not None:
                    for q in jepa_aux.task_emb.parameters():
                        q.requires_grad_(False)
            aux_train_params = sum(
                q.numel() for q in jepa_aux.trainable_parameters(include_jepa=use_jepa, include_proj=need_proj)
            )

        enc_params = sum(q.numel() for q in raw_model.encs.parameters())
        base_params = sum(q.numel() for q in raw_model.mlp.base.parameters())
        share_b_params = sum(q.numel() for q in raw_model.mlp.B) if (raw_model.mlp.share_b and raw_model.mlp.rank > 0) else 0
        film_one = (2 * max_cams * raw_model.film_ch) if use_film else 0
        delta_one = raw_model.mlp.delta_numel(seen_names[0]) + film_one
        total_params = sum(q.numel() for q in raw_model.parameters())

        class _TrainAdapter(torch.nn.Module):
            def __init__(self, policy, p_deltas, aux=None):
                super().__init__()
                self.policy = policy
                self.p_deltas = p_deltas
                self.aux = aux

            def forward(self, tids_g, imgs_chw, cam_mask, prop, act_norm=None, fut_imgs_chw=None, fut_valid=None,
                        augment=True, drq_pad=1, compute_diag=False, cam_counts=None, cam_active_indices=None):
                G, K = imgs_chw.shape[:2]
                deltas = self.p_deltas.gather(tids_g)
                fg, fb = self.p_deltas.gather_film(tids_g)
                if self.aux is None:
                    pred, vis = self.policy.forward_batch_tasks(
                        None, imgs_chw, cam_mask, prop,
                        packed_deltas=deltas, tids=tids_g, film_gamma=fg, film_beta=fb,
                        augment=augment, pad=drq_pad, return_vis=True,
                    )
                    return pred, vis, None
                pred, vis, shifts = self.policy.forward_batch_tasks(
                    None, imgs_chw, cam_mask, prop,
                    packed_deltas=deltas, tids=tids_g, film_gamma=fg, film_beta=fb,
                    augment=augment, pad=drq_pad,
                    return_vis=True, return_shifts=True,
                )
                pn = self.policy.normalize_prop(prop, tids=tids_g)
                tids_flat = tids_g[:, None].expand(G, K).reshape(G * K)
                fg_flat = fg[:, None].expand(G, K, self.policy.max_cams, self.policy.film_ch).reshape(G * K, self.policy.max_cams, self.policy.film_ch) if fg is not None else None
                fb_flat = fb[:, None].expand(G, K, self.policy.max_cams, self.policy.film_ch).reshape(G * K, self.policy.max_cams, self.policy.film_ch) if fb is not None else None
                aux_aug = bool(augment) and (a.jepa_shift_mode != "none") and (drq_pad > 0)
                aux_out = self.aux.compute_all_losses(
                    vis, pn, act_norm, imgs_chw, fut_imgs_chw, cam_mask, fut_valid,
                    use_jepa=use_jepa, use_sigreg=use_sigreg, use_sadl=use_sadl,
                    augment=aux_aug, pad=drq_pad,
                    shifts=(shifts if (aux_aug and a.jepa_shift_mode == "same") else None),
                    curr_shifts=(shifts if aux_aug else None),
                    task_ids_flat=tids_flat,
                    film_gamma_flat=fg_flat, film_beta_flat=fb_flat,
                    compute_diag=compute_diag,
                    cam_counts=cam_counts,
                    cam_active_indices=cam_active_indices,
                )
                return pred, vis, aux_out

        adapter = _TrainAdapter(raw_model, packed_deltas, jepa_aux)
        if is_ddp:
            # All trainable parameters (encs, mlp.base, mlp.B, 6 packed delta tensors, proj, predictor)
            # are guaranteed used on EVERY step -> find_unused_parameters=False!
            train_mod = DDP(
                adapter,
                device_ids=[local_rank],
                find_unused_parameters=False,
                gradient_as_bucket_view=True,
                broadcast_buffers=False,
            )
        else:
            train_mod = adapter

        all_params = [q for q in adapter.parameters() if q.requires_grad]
        if rank == 0:
            print(
                f"UnifiedCNNJepaPolicy(history={a.history}): enc={enc_params/1e6:.3f}M, "
                f"mlp_base={base_params/1e6:.3f}M, share_B={share_b_params}, "
                f"per_task_delta={delta_one}, deploy_total={total_params/1e6:.3f}M"
                + (f", train_only_aux={aux_train_params/1e6:.3f}M (discarded at save)" if use_aux else "")
                + f" | DDP trainable tensors={len(all_params)} (packed, find_unused=False)",
                flush=True,
            )

        try:
            opt = torch.optim.AdamW(all_params, lr=a.lr, weight_decay=a.wd, fused=(dev.type == "cuda"))
        except Exception:
            opt = torch.optim.AdamW(all_params, lr=a.lr, weight_decay=a.wd)
        warmup = a.warmup_steps if a.warmup_steps > 0 else min(500, max(50, a.steps // 20))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lambda s: min(1.0, (s + 1) / warmup) * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(s, a.steps) / max(1, a.steps)))),
        )

        # Auto-resume from <out>.resume.pt if present (crash/reboot-proof mid-training resume!)
        resume_path = a.out + ".resume.pt"
        start_step = 1
        prior_elapsed = 0.0
        last_metrics = {}
        if a.save_every > 0 and os.path.exists(resume_path) and os.path.getsize(resume_path) > 1024:
            rck = torch.load(resume_path, map_location=dev, weights_only=False)
            rc = rck.get("config", {})
            if (
                rc.get("p_max") == p_max
                and rc.get("d_out") == y_max
                and rc.get("rank") == a.rank
                and rc.get("history") == a.history
                and bool(rc.get("use_film", False)) == use_film
                and bool(rc.get("per_task_norm", False)) == per_task_norm
                and rc.get("seen_tasks") == seen_names
            ):
                raw_model.load_state_dict(rck["raw_model"], strict=True)
                packed_deltas.load_state_dict(rck["packed_deltas"], strict=True)
                if jepa_aux is not None and rck.get("jepa_aux") is not None:
                    jepa_aux.load_state_dict(rck["jepa_aux"], strict=True)
                opt.load_state_dict(rck["opt"])
                sched.load_state_dict(rck["sched"])
                start_step = int(rck["step"]) + 1
                prior_elapsed = float(rck.get("elapsed_sec", 0.0))
                last_metrics = dict(rck.get("last_metrics", {}))
                if rank == 0:
                    print(
                        f"RESUMED from {resume_path} at step {start_step - 1}/{a.steps} "
                        f"(prior_elapsed={prior_elapsed:.0f}s, lr={sched.get_last_lr()[0]:.2e})",
                        flush=True,
                    )
            del rck

        ds = MultiTaskJpegStream(
            seen_tasks_list, seen_names, p_max, y_max, max_cams, img, a.history, use_jepa,
            g_local, a.frames_per_task, a.seed + start_step, rank, world, shm_path=shm_path, raw_meta=raw_meta,
            expert_sample_ratio=a.expert_sample_ratio, sample_weights=sample_weights,
        )
        pdrop_sim_set = {s.strip() for s in a.proprio_drop_sims.split(",") if s.strip()}
        pdrop_mask_all = torch.tensor(
            [td["simulator"] in pdrop_sim_set for td in seen_tasks_list], dtype=torch.bool, device=dev
        )
        use_pdrop = bool(pdrop_sim_set) and (a.proprio_drop_prob > 0.0 or a.proprio_noise > 0.0)
        if rank == 0 and use_pdrop:
            print(
                f"[AntiCopycat] proprio_drop_sims={sorted(pdrop_sim_set)} ({int(pdrop_mask_all.sum().item())} tasks), "
                f"drop_prob={a.proprio_drop_prob}, noise={a.proprio_noise}",
                flush=True,
            )
        loader = DataLoader(
            ds,
            batch_size=None,
            num_workers=a.num_workers,
            pin_memory=(dev.type == "cuda"),
            prefetch_factor=4 if a.num_workers > 0 else None,
            persistent_workers=(a.num_workers > 0),
        )
        it = iter(loader)

        raw_model.train()
        packed_deltas.train()
        if jepa_aux is not None:
            jepa_aux.proj.train()
            jepa_aux.predictor.train()
            jepa_aux.target_encs.eval()
            jepa_aux.target_proj.eval()

        # GPU scalar accumulators -> ZERO .item() CUDA syncs on non-log steps!
        run_bc_t = torch.zeros((), device=dev)
        run_jepa_t = torch.zeros((), device=dev)
        run_jcos_t = torch.zeros((), device=dev)
        run_sigreg_t = torch.zeros((), device=dev)
        run_sadl_t = torch.zeros((), device=dev)
        run_kq_t = torch.zeros((), device=dev)
        run_erank_sum, n_erank, n_run = 0.0, 0, 0
        t_train = time.time() - prior_elapsed

        best_val_mse = None
        eff_end_step = a.steps
        cooldown_start_step = None
        cooldown_start_lr = None
        actual_last_step = start_step - 1

        step = start_step
        while step <= eff_end_step:
            actual_last_step = step
            tids_t, tweight, imgs, cmask, prop, act, amask, adim, fut_imgs, fut_valid = next(it)

            # Precompute active camera counts & indices on CPU (ZERO CUDA-CPU syncs in SADL!)
            cm_flat_cpu = cmask.reshape(-1, max_cams)
            cam_counts_cpu = []
            cam_active_g = []
            B_cur = cm_flat_cpu.shape[0]
            for c in range(max_cams):
                idx_c = (cm_flat_cpu[:, c] > 0.5).nonzero(as_tuple=False).squeeze(1)
                n_c = int(idx_c.numel())
                cam_counts_cpu.append(n_c)
                if 2 <= n_c < B_cur:
                    cam_active_g.append(idx_c.to(dev, non_blocking=True))
                else:
                    cam_active_g.append(None)

            tids_g = tids_t.to(dev, non_blocking=True)
            tweight_g = tweight.to(dev, non_blocking=True).unsqueeze(1)
            imgs_g = imgs.to(dev, non_blocking=True)
            cmask_g = cmask.to(dev, non_blocking=True)
            prop_g = prop.to(dev, non_blocking=True)
            act_g = act.to(dev, non_blocking=True)
            amask_g = amask.to(dev, non_blocking=True)
            adim_g = adim.to(dev, non_blocking=True)
            fut_imgs_g = fut_imgs.to(dev, non_blocking=True) if use_jepa else None
            fut_valid_g = fut_valid.to(dev, non_blocking=True) if use_jepa else None

            do_diag = (rank == 0) and (step % a.diag_every == 0 or step % 500 == 0 or step == eff_end_step)

            # During cooldown (auto-stop cooldown OR final cooldown_steps of fixed run):
            # disable DrQ shift for exact sub-pixel eye-hand calibration & smoothly anneal aux weights -> 0.
            in_fixed_tail = (cooldown_start_step is None) and (a.cooldown_steps > 0) and (step > eff_end_step - a.cooldown_steps)
            if cooldown_start_step is not None:
                cd_frac = min(1.0, float(step - cooldown_start_step) / float(max(1, eff_end_step - cooldown_start_step)))
                use_aug_step = False
                aux_scale = max(0.0, 1.0 - cd_frac)
            elif in_fixed_tail:
                cd_frac = min(1.0, float(step - (eff_end_step - a.cooldown_steps)) / float(max(1, a.cooldown_steps)))
                use_aug_step = False
                aux_scale = max(0.0, 1.0 - cd_frac)
            else:
                use_aug_step = (a.drq_pad > 0)
                aux_scale = 1.0

            act_norm_g = raw_model.normalize_act(act_g, tids_g) * amask_g
            prop_in_g = prop_g
            if use_pdrop and per_task_norm:
                is_pd_task = pdrop_mask_all.index_select(0, tids_g)  # [G]
                if bool(is_pd_task.any().item()):
                    prop_in_g = prop_g.clone()
                    pm_g = raw_model.p_mean.index_select(0, tids_g).unsqueeze(1)
                    ps_g = raw_model.p_std.index_select(0, tids_g).unsqueeze(1)
                    pv_g = raw_model.p_valid.index_select(0, tids_g).unsqueeze(1)
                    pd_g = is_pd_task[:, None, None]  # [G, 1, 1]
                    if a.proprio_noise > 0.0:
                        noise_scale = a.proprio_noise * (0.5 if not use_aug_step else 1.0)
                        prop_in_g = torch.where(
                            pd_g,
                            prop_in_g + torch.randn_like(prop_in_g) * (noise_scale * ps_g) * pv_g,
                            prop_in_g,
                        )
                    if a.proprio_drop_prob > 0.0:
                        dp = a.proprio_drop_prob * (0.5 if not use_aug_step else 1.0)
                        drop_f = (torch.rand((prop_g.shape[0], prop_g.shape[1], 1), device=dev) < dp) & pd_g
                        prop_in_g = torch.where(drop_f, pm_g.expand_as(prop_in_g), prop_in_g)
            pred, vis, aux_out = train_mod(
                tids_g, imgs_g, cmask_g, prop_in_g, act_norm_g, fut_imgs_g, fut_valid_g,
                augment=use_aug_step, drq_pad=(a.drq_pad if use_aug_step else 0),
                compute_diag=do_diag, cam_counts=cam_counts_cpu, cam_active_indices=cam_active_g,
            )

            # Masked per-task BC loss in unit-variance normalized action space.
            # Always log unweighted raw MSE for apples-to-apples comparisons; optionally optimize scaled Huber + per-task cap!
            sq = ((pred - act_norm_g) ** 2) * amask_g
            bc_loss_raw = (sq.sum(dim=-1) / adim_g).mean()
            if a.huber_beta > 0.0:
                per_dim = (2.0 * a.huber_beta) * F.smooth_l1_loss(pred, act_norm_g, beta=a.huber_beta, reduction="none") * amask_g
            else:
                per_dim = sq
            frame_l = per_dim.sum(dim=-1) / adim_g  # [G, K]
            if a.task_loss_cap > 0.0:
                task_mean = frame_l.mean(dim=1, keepdim=True).detach()
                cap_scale = a.task_loss_cap / task_mean.clamp_min(a.task_loss_cap)
                frame_l = frame_l * cap_scale
            bc_loss = (frame_l * tweight_g).mean()
            loss = bc_loss
            if aux_out is not None and aux_scale > 0.0:
                if use_jepa:
                    loss = loss + (a.jepa_weight * aux_scale) * aux_out["jepa_loss"]
                if use_sigreg:
                    loss = loss + (a.sigreg_weight * aux_scale) * aux_out["sigreg_loss"]
                if use_sadl:
                    loss = loss + (a.sadl_weight * aux_scale) * aux_out["sadl_loss"]
            elif aux_out is not None:
                # Keep DDP find_unused_parameters=False happy even at aux_scale==0.0 (zero gradient contribution!)
                loss = loss + 0.0 * (aux_out["jepa_loss"] + aux_out["sigreg_loss"] + aux_out["sadl_loss"])

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, 5.0)
            opt.step()

            if use_jepa and jepa_aux is not None:
                ema_m = ema_momentum_schedule(step, a.steps, a.ema_start, a.ema_end)
                jepa_aux.ema_update(raw_model.encs, ema_m)

            if cooldown_start_step is not None:
                frac = min(1.0, float(step - cooldown_start_step) / float(max(1, eff_end_step - cooldown_start_step)))
                target_lr = 0.05 * a.lr + (cooldown_start_lr - 0.05 * a.lr) * 0.5 * (1.0 + math.cos(math.pi * frac))
                for pg in opt.param_groups:
                    pg["lr"] = target_lr
            else:
                sched.step()
            cur_lr = opt.param_groups[0]["lr"]
            run_bc_t += bc_loss_raw.detach()
            n_run += 1

            if aux_out is not None:
                run_jepa_t += aux_out["jepa_loss"].detach()
                run_jcos_t += aux_out["jepa_cos_t"].detach()
                run_sigreg_t += aux_out["sigreg_loss"].detach()
                run_sadl_t += aux_out["sadl_loss"].detach()
                run_kq_t += aux_out["k_over_q_t"].detach()
                if do_diag:
                    run_erank_sum += float(aux_out["erank_h"])
                    n_erank += 1
                    last_metrics = dict(
                        jepa_loss=float(aux_out["jepa_loss"].detach().item()),
                        jepa_mag=float(aux_out.get("jepa_mag", 0.0)),
                        jepa_cos=float(aux_out.get("jepa_cos", 0.0)),
                        sigreg_loss=float(aux_out["sigreg_loss"].detach().item()),
                        sadl_loss=float(aux_out["sadl_loss"].detach().item()),
                        erank_h=float(aux_out["erank_h"]),
                        erank_z=float(aux_out.get("erank_z", 0.0)),
                        k_exc=float(aux_out.get("k_exc", 0.0)),
                        k_tr=float(aux_out.get("k_tr", 0.0)),
                        k=float(aux_out.get("k", 0.0)),
                        q=float(aux_out.get("q", 0.0)),
                        k_over_q=float(aux_out.get("k_over_q", 0.0)),
                    )
            elif rank == 0 and (step % 500 == 0 or step == eff_end_step):
                vis_flat = vis.detach().reshape(-1, raw_model.vis_dim)
                cm_flat = cmask_g.detach().reshape(-1, max_cams)
                er_now = compute_per_camera_erank(vis_flat, cm_flat, max_cams, raw_model.cam_dim)
                run_erank_sum += er_now
                n_erank += 1
                last_metrics = dict(erank_h=er_now)

            if rank == 0 and (step % 500 == 0 or step == eff_end_step):
                dt = time.time() - t_train
                ms = dt / step * 1000.0
                fps = (step * world * g_local * a.frames_per_task) / max(1e-6, dt)
                parts = [f"step {step}/{eff_end_step}", f"train_mse={run_bc_t.item()/n_run:.5f}"]
                if use_jepa:
                    parts.append(f"jepa={run_jepa_t.item()/n_run:.5f}")
                    if a.jepa_mode == "delta":
                        parts.append(f"jcos={run_jcos_t.item()/n_run:.4f}")
                    parts.append(f"ema={ema_momentum_schedule(step, a.steps, a.ema_start, a.ema_end):.5f}")
                if use_sigreg:
                    parts.append(f"sigreg={run_sigreg_t.item()/n_run:.4f}")
                if use_sadl:
                    parts.append(f"sadl={run_sadl_t.item()/n_run:.5f}")
                    parts.append(f"k/q={run_kq_t.item()/n_run:.3f}")
                parts.append(f"erank(H)={run_erank_sum/max(1, n_erank):.1f}")
                parts.append(f"lr={cur_lr:.2e}")
                parts.append(f"({dt:.0f}s, {ms:.1f}ms/step, {fps:.0f} fr/s)")
                print(" ".join(parts), flush=True)
                run_bc_t.zero_()
                run_jepa_t.zero_()
                run_jcos_t.zero_()
                run_sigreg_t.zero_()
                run_sadl_t.zero_()
                run_kq_t.zero_()
                run_erank_sum, n_erank, n_run = 0.0, 0, 0

            if a.save_every > 0 and step < eff_end_step and (step % a.save_every == 0):
                if is_ddp:
                    dist.barrier()
                if rank == 0:
                    packed_deltas.sync_to_policy(raw_model)
                    os.makedirs(os.path.dirname(os.path.abspath(resume_path)), exist_ok=True)
                    rck = dict(
                        step=step,
                        raw_model=raw_model.state_dict(),
                        packed_deltas=packed_deltas.state_dict(),
                        jepa_aux=jepa_aux.state_dict() if jepa_aux is not None else None,
                        opt=opt.state_dict(),
                        sched=sched.state_dict(),
                        last_metrics=last_metrics,
                        elapsed_sec=time.time() - t_train,
                        config=dict(
                            p_max=p_max, d_out=y_max, rank=a.rank, history=a.history,
                            use_film=use_film, per_task_norm=per_task_norm, seen_tasks=seen_names,
                        ),
                    )
                    torch.save(rck, resume_path + ".tmp")
                    os.replace(resume_path + ".tmp", resume_path)
                    print(f"  [ResumeCkpt] saved {resume_path} at step {step}/{eff_end_step}", flush=True)
                if is_ddp:
                    dist.barrier()

            if a.val_every > 0 and (step % a.val_every == 0 or step == eff_end_step):
                if is_ddp:
                    dist.barrier()
                trigger_cd = False
                if rank == 0:
                    packed_deltas.sync_to_policy(raw_model)
                    vd, vb, _, er_v, vraw = evaluate_val(
                        raw_model, seen_names, seen_tasks_list, p_max, y_max, max_cams, img, a.history, dev,
                        raw_views=val_raw_views,
                    )
                    print(
                        f"  val_mse={vd:.5f} (raw={vraw:.5f}, base_only={vb:.5f}, val_erank(H)={er_v:.1f}) at step {step}",
                        flush=True,
                    )
                    if a.auto_stop_bc and cooldown_start_step is None and step < eff_end_step:
                        if best_val_mse is not None and step >= a.min_steps:
                            rel_imp = (best_val_mse - vd) / max(1e-8, best_val_mse)
                            if rel_imp < a.plateau_rel_tol:
                                trigger_cd = True
                                print(
                                    f"  [AutoStopBC] BC plateau detected (best_val={best_val_mse:.5f} -> {vd:.5f}, "
                                    f"rel_imp={rel_imp*100:.2f}% < {a.plateau_rel_tol*100:.1f}%) — "
                                    f"entering {min(a.cooldown_steps, a.steps - step)}-step cosine cooldown!",
                                    flush=True,
                                )
                        if best_val_mse is None or vd < best_val_mse:
                            best_val_mse = vd
                if is_ddp:
                    flag = [trigger_cd]
                    dist.broadcast_object_list(flag, src=0)
                    trigger_cd = bool(flag[0])
                if trigger_cd and cooldown_start_step is None:
                    cooldown_start_step = step
                    cooldown_start_lr = cur_lr
                    eff_end_step = min(a.steps, step + max(1, a.cooldown_steps))
                if is_ddp:
                    dist.barrier()

            step += 1

        if is_ddp:
            dist.barrier()

        if rank == 0:
            packed_deltas.sync_to_policy(raw_model)
            vd, vb, per_task_val, seen_erank, vraw = evaluate_val(
                raw_model, seen_names, seen_tasks_list, p_max, y_max, max_cams, img, a.history, dev,
                raw_views=val_raw_views,
            )

            hold_vd, hold_vb, hold_val, hold_base, hold_erank = None, None, {}, {}, None
            saved_tasks = list(seen_names)
            saved_tasks_list = list(seen_tasks_list)
            if holdout_names and a.adapt_steps > 0:
                print(
                    f"=== Adapting {len(holdout_names)} held-out tasks on FROZEN base "
                    f"({a.adapt_steps} steps/task, lr={a.adapt_lr}) ===",
                    flush=True,
                )
                hold_vd, hold_vb, hold_val, hold_base, hold_erank = adapt_holdout_tasks(
                    raw_model, holdout_names, holdout_tasks_list, p_max, y_max, max_cams, img,
                    a.history, a.adapt_steps, a.adapt_batch, a.adapt_lr, a.wd, a.num_workers, a.seed, dev,
                )
                print(
                    f"  Holdout mean val_mse={hold_vd:.5f} (base_only={hold_vb:.5f}, holdout_erank(H)={hold_erank:.1f})",
                    flush=True,
                )
                saved_tasks += holdout_names
                saved_tasks_list += holdout_tasks_list

            final_deploy_params = sum(q.numel() for q in raw_model.parameters())
            os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
            # Deployment checkpoint strictly saves raw_model.state_dict() WITHOUT proj / g_phi / EMA / SIGReg / SADL / packed!
            ck = dict(
                model=raw_model.state_dict(),
                tasks=saved_tasks,
                config=dict(
                    arch="unified_cnn_jepa_lowrank",
                    history=a.history,
                    jepa_mode=a.jepa_mode if use_jepa else None,
                    jepa_weight=a.jepa_weight,
                    jepa_horizon=a.jepa_horizon,
                    jepa_proj_dim=a.jepa_proj_dim if need_proj else None,
                    jepa_loss=a.jepa_loss if use_jepa else None,
                    jepa_cos_weight=a.jepa_cos_weight if (use_jepa and a.jepa_mode == "delta") else None,
                    jepa_shift_mode=a.jepa_shift_mode if use_jepa else None,
                    sigreg_weight=a.sigreg_weight,
                    sadl_weight=a.sadl_weight,
                    ema_start=a.ema_start if use_jepa else None,
                    ema_end=a.ema_end if use_jepa else None,
                    max_cams=max_cams,
                    img=img,
                    num_kp=a.num_kp,
                    pooled=a.pooled,
                    p_max=p_max,
                    d_out=y_max,
                    hidden=a.hidden,
                    rank=a.rank,
                    bias_delta=not a.no_bias_delta,
                    share_b=True,
                    use_film=use_film,
                    per_task_norm=per_task_norm,
                    drq_pad=a.drq_pad,
                    expert_sample_ratio=a.expert_sample_ratio,
                    huber_beta=a.huber_beta,
                    task_loss_cap=a.task_loss_cap,
                    sim_balance_alpha=a.sim_balance_alpha,
                    proprio_drop_sims=sorted(pdrop_sim_set),
                    proprio_drop_prob=a.proprio_drop_prob,
                    proprio_noise=a.proprio_noise,
                    seen_tasks=seen_names,
                    holdout_tasks=holdout_names if (holdout_names and a.adapt_steps > 0) else [],
                    act_in={n: td["act_dim"] for n, td in zip(saved_tasks, saved_tasks_list)},
                    keep_every={n: td["keep_every"] for n, td in zip(saved_tasks, saved_tasks_list)},
                    prev_stride={n: td["prev_stride"] for n, td in zip(saved_tasks, saved_tasks_list)},
                    enc_params=enc_params,
                    base_params=base_params,
                    share_b_params=share_b_params,
                    delta_params=delta_one,
                    total_params=final_deploy_params,
                    aux_train_only_params=aux_train_params,
                ),
                report=dict(
                    val_mse=vd,
                    val_raw_mse=vraw,
                    val_base_only=vb,
                    encoder_erank=seen_erank,
                    holdout_encoder_erank=hold_erank,
                    steps=actual_last_step,
                    max_steps=a.steps,
                    auto_stopped=(eff_end_step < a.steps),
                    train_val=per_task_val,
                    holdout_val_mse=hold_vd,
                    holdout_base_only=hold_vb,
                    holdout_val=hold_val,
                    holdout_base=hold_base,
                    adapt_steps=a.adapt_steps if holdout_names else 0,
                    final_aux_metrics=last_metrics,
                    train_seconds=round(time.time() - t_train, 1),
                ),
            )
            torch.save(ck, a.out + ".tmp")
            os.replace(a.out + ".tmp", a.out)
            # Save training-only jepa_aux sidecar for shock-free DAgger warm-starts (deploy .pt stays 100% aux-free!)
            if jepa_aux is not None:
                aux_path = a.out + ".aux.pt"
                torch.save(dict(jepa_aux=jepa_aux.state_dict()), aux_path + ".tmp")
                os.replace(aux_path + ".tmp", aux_path)
            if os.path.exists(resume_path):
                try:
                    os.unlink(resume_path)
                except Exception:
                    pass
            mb = os.path.getsize(a.out) / (1024 * 1024)
            print(
                f"CNN_JEPA_TRAIN_SAVED {a.out} ({mb:.2f} MB, deploy_params={final_deploy_params/1e6:.3f}M, "
                f"seen_val_mse={vd:.5f}, erank(H)={seen_erank:.1f}"
                + (f", holdout_val_mse={hold_vd:.5f}" if hold_vd is not None else "")
                + f", total_time={time.time() - t_train:.0f}s)",
                flush=True,
            )
    finally:
        val_raw_views.clear()
        if val_mm is not None:
            try:
                val_mm.close()
            except BufferError:
                pass
        if is_ddp:
            try:
                dist.barrier()
            except Exception:
                pass
        if rank == 0 and shm_path and os.path.exists(shm_path):
            try:
                os.unlink(shm_path)
            except Exception:
                pass
        if is_ddp:
            try:
                dist.destroy_process_group()
            except Exception:
                pass


if __name__ == "__main__":
    main()
