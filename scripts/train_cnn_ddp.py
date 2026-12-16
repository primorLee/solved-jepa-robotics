"""End-to-end 4-GPU DDP trainer for UnifiedCNNPolicy (No-DINO, ~4.6M total params across all 177 tasks):
  - Shared 3-slot 4-layer ConvEncoder + SpatialSoftmax keypoints (0.78M params)
  - Shared 3-layer 512-wide MLP base + shared down-projections B (0.65M params)
  - Per-task low-rank delta (A_l, b_l): ~18K params/task (rank=16) or ~9.5K (rank=8)
  - Masked per-task MSE loss so 1-dim..38-dim tasks get equal gradient weight
  - Forked CPU DataLoader decoding in-RAM JPEG-95 slices on the fly (zero disk I/O during training)
  - Warm-start support (--init-ckpt) across DAgger rounds for faster & higher convergence!

Run single GPU:
  python scripts/train_cnn_ddp.py --data-dir runs/cnn/img_r0 --steps 40000 --out runs/cnn/fit_r0.pt
Run 4-GPU DDP:
  torchrun --nproc_per_node=4 scripts/train_cnn_ddp.py --data-dir runs/cnn/img_r0 --steps 40000 --out runs/cnn/fit_r0.pt
"""

import argparse
import math
import os
import random
import sys
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, IterableDataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from solved_jepa.lowrank import _prefix  # noqa: E402
from solved_jepa.unified_cnn import UnifiedCNNPolicy, decode_jpeg_frame  # noqa: E402


class MultiTaskJpegStream(IterableDataset):
    """Infinite stream of decoded multi-task mini-batches: (task_ids [G], imgs [G,K,3,3,H,W], mask [G,K,3], p [G,K,p_max], y [G,K,y_max], amask [G,K,y_max], adim [G,K])."""

    def __init__(self, tasks_list, names, p_max, y_max, max_cams, img, g_local, k_frames, seed, rank):
        super().__init__()
        self.tasks_list = tasks_list
        self.names = names
        self.p_max = p_max
        self.y_max = y_max
        self.max_cams = max_cams
        self.img = img
        self.g_local = min(g_local, len(names))
        self.k_frames = k_frames
        self.seed = seed
        self.rank = rank

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi is not None else 0
        rng = random.Random(self.seed * 10000 + self.rank * 100 + wid)
        n_tasks = len(self.names)
        G = self.g_local
        K = self.k_frames
        C = self.max_cams
        H = self.img

        while True:
            tids = rng.sample(range(n_tasks), G)
            imgs = torch.zeros((G, K, C, 3, H, H), dtype=torch.uint8)
            cmask = torch.zeros((G, K, C), dtype=torch.float32)
            prop = torch.zeros((G, K, self.p_max), dtype=torch.float32)
            act = torch.zeros((G, K, self.y_max), dtype=torch.float32)
            amask = torch.zeros((G, K, self.y_max), dtype=torch.float32)
            adim = torch.zeros((G, K), dtype=torch.float32)

            for gi, tid in enumerate(tids):
                td = self.tasks_list[tid]
                tr = td["tr"]
                ntr = len(tr)
                ad = td["act_dim"]
                pd = td["p"].shape[1]
                jbuf = td["jpg_buf"]
                joff = td["jpg_off"]
                amask[gi, :, :ad] = 1.0
                adim[gi, :] = float(ad)
                for ki in range(K):
                    idx = int(tr[rng.randrange(ntr)])
                    im_c, mk_c = decode_jpeg_frame(jbuf, joff[idx], max_cams=C, img=H)
                    imgs[gi, ki] = im_c
                    cmask[gi, ki] = mk_c
                    prop[gi, ki, :pd] = td["p"][idx]
                    act[gi, ki, :ad] = td["y"][idx, :ad]
            yield (tids, imgs, cmask, prop, act, amask, adim)


def load_all_tasks(data_dirs, explicit_tasks=None):
    where = {}
    for d in data_dirs:
        for f in sorted(os.listdir(d)):
            if f.endswith(".pt"):
                where[f[:-3]] = os.path.join(d, f)
    names = explicit_tasks or sorted(where.keys())
    tasks_list = []
    p_max, y_max, max_cams = 0, 0, 3
    img = 128
    total_frames = 0
    total_jpg_bytes = 0
    for n in names:
        d = torch.load(where[n], map_location="cpu", weights_only=False)
        ep = d["ep"]
        val = (ep % 10 == 9)
        tr = (~val).nonzero().squeeze(1)
        va = val.nonzero().squeeze(1)
        if len(va) == 0:
            va = tr[:min(64, len(tr))]
        p = d["p"].float()
        y = d["y"].float()
        ad = int(d.get("act_dim", y.shape[1]))
        p_max = max(p_max, p.shape[1])
        y_max = max(y_max, ad)
        img = int(d.get("img", 128))
        total_frames += len(p)
        total_jpg_bytes += d["jpg_buf"].numel()
        tasks_list.append(dict(
            name=n, jpg_buf=d["jpg_buf"], jpg_off=d["jpg_off"],
            p=p, y=y, tr=tr, va=va, act_dim=ad,
            n_cams=int(d.get("n_cams", d["jpg_off"].shape[1])),
            simulator=d.get("simulator", "?"),
        ))
    return names, tasks_list, p_max, y_max, max_cams, img, total_frames, total_jpg_bytes


@torch.no_grad()
def evaluate_val(model, names, tasks_list, p_max, y_max, max_cams, img, dev, max_per_task=128):
    model.eval()
    tot_delta, tot_base = 0.0, 0.0
    per_task = {}
    for n, td in zip(names, tasks_list):
        va = td["va"]
        step = max(1, len(va) // max_per_task)
        sel = va[::step][:max_per_task]
        K = len(sel)
        imgs = torch.zeros((1, K, max_cams, 3, img, img), dtype=torch.uint8)
        cmask = torch.zeros((1, K, max_cams), dtype=torch.float32)
        prop = torch.zeros((1, K, p_max), dtype=torch.float32)
        act = torch.zeros((1, K, y_max), dtype=torch.float32)
        ad = td["act_dim"]
        pd = td["p"].shape[1]
        for ki, idx in enumerate(sel.tolist()):
            im_c, mk_c = decode_jpeg_frame(td["jpg_buf"], td["jpg_off"][idx], max_cams=max_cams, img=img)
            imgs[0, ki] = im_c
            cmask[0, ki] = mk_c
            prop[0, ki, :pd] = td["p"][idx]
            act[0, ki, :ad] = td["y"][idx, :ad]
        imgs_g = imgs.to(dev, non_blocking=True)
        cmask_g = cmask.to(dev, non_blocking=True)
        prop_g = prop.to(dev, non_blocking=True)
        act_g = act.to(dev, non_blocking=True)
        pred = model.forward_batch_tasks([n], imgs_g, cmask_g, prop_g, augment=False)[0, :, :ad]
        pred_b = model.forward_batch_tasks([n], imgs_g, cmask_g, prop_g, augment=False, base_only=True)[0, :, :ad]
        m_d = F.mse_loss(pred, act_g[0, :, :ad]).item()
        m_b = F.mse_loss(pred_b, act_g[0, :, :ad]).item()
        per_task[n] = m_d
        tot_delta += m_d
        tot_base += m_b
    model.train()
    return tot_delta / len(names), tot_base / len(names), per_task


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", nargs="+", required=True)
    p.add_argument("--tasks", nargs="*", default=None)
    p.add_argument("--init-ckpt", default=None, help="Optional warm-start checkpoint from previous DAgger round")
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--num-kp", type=int, default=48)
    p.add_argument("--pooled", type=int, default=96)
    p.add_argument("--no-bias-delta", action="store_true")
    p.add_argument("--steps", type=int, default=40000)
    p.add_argument("--tasks-per-gpu", type=int, default=16)
    p.add_argument("--frames-per-task", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--val-every", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world > 1
    if is_ddp:
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl")
    dev = torch.device(f"cuda:{local_rank}")

    torch.manual_seed(a.seed + rank)
    random.seed(a.seed + rank)
    torch.backends.cudnn.benchmark = True

    t0 = time.time()
    names, tasks_list, p_max, y_max, max_cams, img, total_frames, total_jpg_bytes = load_all_tasks(a.data_dir, a.tasks)
    if rank == 0:
        print(
            f"[DDP world={world}] {len(names)} tasks, {total_frames} frames, "
            f"{total_jpg_bytes / (1024**3):.2f} GB jpeg in RAM, p_max={p_max}, y_max={y_max}, "
            f"loaded in {time.time() - t0:.1f}s",
            flush=True,
        )

    # Compute fixed proprio standardization stats across training frames
    s1 = torch.zeros(p_max, dtype=torch.float64)
    s2 = torch.zeros(p_max, dtype=torch.float64)
    cnt = 0
    for td in tasks_list:
        tr = td["tr"]
        sel = tr[::max(1, len(tr) // 1000)][:1000]
        pp = torch.zeros((len(sel), p_max), dtype=torch.float64)
        pd = td["p"].shape[1]
        pp[:, :pd] = td["p"][sel].double()
        s1 += pp.sum(0)
        s2 += (pp * pp).sum(0)
        cnt += len(sel)
    pm = s1 / cnt
    ps = ((s2 / cnt - pm ** 2).clamp_min(0) * cnt / max(1, cnt - 1)).sqrt().clamp_min(1e-3)

    raw_model = UnifiedCNNPolicy(
        d_out=y_max, p_max=p_max, max_cams=max_cams, img=img,
        num_kp=a.num_kp, pooled=a.pooled, hidden=a.hidden, rank=a.rank,
        bias_delta=not a.no_bias_delta, share_b=True,
    ).to(dev)
    for n in names:
        raw_model.add_task(n, dev)
    raw_model.p_mean.copy_(pm.float().to(dev))
    raw_model.p_std.copy_(ps.float().to(dev))

    if a.init_ckpt and os.path.exists(a.init_ckpt):
        ck0 = torch.load(a.init_ckpt, map_location=dev, weights_only=False)
        if ck0["config"]["p_max"] == p_max and ck0["config"]["d_out"] == y_max and ck0["config"]["rank"] == a.rank:
            missing, unexpected = raw_model.load_state_dict(ck0["model"], strict=False)
            if rank == 0:
                print(f"Warm-started from {a.init_ckpt} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)

    enc_params = sum(q.numel() for q in raw_model.encs.parameters())
    base_params = sum(q.numel() for q in raw_model.mlp.base.parameters())
    delta_one = raw_model.mlp.delta_numel(names[0])
    total_params = sum(q.numel() for q in raw_model.parameters())
    if rank == 0:
        print(
            f"UnifiedCNNPolicy: enc={enc_params/1e6:.2f}M, mlp_base={base_params/1e6:.2f}M, "
            f"per_task_delta={delta_one}, total={total_params/1e6:.2f}M",
            flush=True,
        )

    # IMPORTANT: build task_delta_refs BEFORE DDP wrap (references the same nn.Parameter objects)
    task_delta_refs = {
        n: {(kind, l): raw_model.mlp.delta[_prefix(n) + f"{kind}{l}"] for kind, l, _ in raw_model.lay.items}
        for n in names
    }

    if is_ddp:
        # Wrap only forward_batch_tasks via a tiny module adapter so DDP hooks trigger properly
        class _DDPAdapter(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, group, imgs_chw, cam_mask, prop):
                return self.m.forward_batch_tasks(group, imgs_chw, cam_mask, prop,
                                                  task_delta_refs=task_delta_refs, augment=True)

        train_mod = DDP(_DDPAdapter(raw_model), device_ids=[local_rank], find_unused_parameters=True)
    else:
        train_mod = None

    all_params = list(raw_model.parameters())
    try:
        opt = torch.optim.AdamW(all_params, lr=a.lr, weight_decay=a.wd, fused=True)
    except Exception:
        opt = torch.optim.AdamW(all_params, lr=a.lr, weight_decay=a.wd)
    warmup = min(500, max(50, a.steps // 20))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / warmup) * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(s, a.steps) / a.steps))),
    )

    # Fork-based DataLoader shares read-only JPEG buffers via Linux COW (zero extra RAM copy!)
    ds = MultiTaskJpegStream(tasks_list, names, p_max, y_max, max_cams, img,
                             a.tasks_per_gpu, a.frames_per_task, a.seed, rank)
    loader = DataLoader(
        ds, batch_size=None, num_workers=a.num_workers,
        pin_memory=True, prefetch_factor=4 if a.num_workers > 0 else None,
        persistent_workers=(a.num_workers > 0),
    )
    it = iter(loader)

    raw_model.train()
    run_loss, n_run = 0.0, 0
    t_train = time.time()
    for step in range(1, a.steps + 1):
        tids, imgs, cmask, prop, act, amask, adim = next(it)
        group = [names[i] for i in tids]
        imgs_g = imgs.to(dev, non_blocking=True)
        cmask_g = cmask.to(dev, non_blocking=True)
        prop_g = prop.to(dev, non_blocking=True)
        act_g = act.to(dev, non_blocking=True)
        amask_g = amask.to(dev, non_blocking=True)
        adim_g = adim.to(dev, non_blocking=True)

        if is_ddp:
            pred = train_mod(group, imgs_g, cmask_g, prop_g)
        else:
            pred = raw_model.forward_batch_tasks(group, imgs_g, cmask_g, prop_g,
                                                 task_delta_refs=task_delta_refs, augment=True)

        # Masked per-task MSE: equal gradient weight regardless of action_dim (1..38)
        sq = ((pred - act_g) ** 2) * amask_g
        loss = (sq.sum(dim=-1) / adim_g).mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_params, 5.0)
        opt.step()
        sched.step()

        run_loss += loss.item()
        n_run += 1

        if rank == 0 and (step % 500 == 0 or step == a.steps):
            dt = time.time() - t_train
            ms = dt / step * 1000.0
            print(f"step {step}/{a.steps} train_mse={run_loss/n_run:.5f} lr={sched.get_last_lr()[0]:.2e} ({dt:.0f}s, {ms:.1f}ms/step)", flush=True)
            run_loss, n_run = 0.0, 0

        if step % a.val_every == 0 or step == a.steps:
            if is_ddp:
                dist.barrier()
            if rank == 0:
                vd, vb, _ = evaluate_val(raw_model, names, tasks_list, p_max, y_max, max_cams, img, dev)
                print(f"  val_mse={vd:.5f} (base_only={vb:.5f}) at step {step}", flush=True)
            if is_ddp:
                dist.barrier()

    if rank == 0:
        vd, vb, per_task_val = evaluate_val(raw_model, names, tasks_list, p_max, y_max, max_cams, img, dev)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        ck = dict(
            model=raw_model.state_dict(),
            tasks=names,
            config=dict(
                arch="unified_cnn_lowrank",
                max_cams=max_cams, img=img, num_kp=a.num_kp, pooled=a.pooled,
                p_max=p_max, d_out=y_max, hidden=a.hidden, rank=a.rank,
                bias_delta=not a.no_bias_delta, share_b=True,
                act_in={n: td["act_dim"] for n, td in zip(names, tasks_list)},
                enc_params=enc_params, base_params=base_params,
                delta_params=delta_one, total_params=total_params,
            ),
            report=dict(val_mse=vd, val_base_only=vb, steps=a.steps, train_val=per_task_val),
        )
        torch.save(ck, a.out + ".tmp")
        os.replace(a.out + ".tmp", a.out)
        mb = os.path.getsize(a.out) / (1024 * 1024)
        print(f"CNN_TRAIN_SAVED {a.out} ({mb:.2f} MB, val_mse={vd:.5f}, total_time={time.time()-t_train:.0f}s)", flush=True)

    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
