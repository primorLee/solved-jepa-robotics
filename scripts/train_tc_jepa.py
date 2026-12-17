"""Standalone trainer for Tangent-Cotangent JEPA (TC-JEPA) on `.pt` trajectory datasets.

Supports:
  - Retinex zero-augmentation local-contrast optical invariance + Precision-Weighted Shannon entity channel
  - Non-contrastive Causal Markov-Blanket Action Reciprocity (works even at batch_size == 1, EMA-free)
  - Unified Control-Affine Jacobian mechanics + Gauss Least-Constraint motor control
  - Optional Polar Lie-algebraic language grounding & 4-Byte Riemannian arclength 1-form (`--enable-lang`)
  - 0..K-step observation lag randomization for communication-delay robustness
  - Quick `--synthetic-demo` mode verifying end-to-end training & checkpoint save in seconds

Usage:
  python scripts/train_tc_jepa.py --synthetic-demo --steps 60 --out runs/tc_jepa_demo.pt
  python scripts/train_tc_jepa.py --data-dir runs/rgb_dataset --delay-max 2 --out runs/tc_jepa.pt
"""

from __future__ import annotations

import argparse
import glob
import os
import random
import sys
import time
from typing import Dict, List

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from solved_jepa.tc_jepa import TCJepaPolicy  # noqa: E402
from solved_jepa.unified_cnn_jepa import (  # noqa: E402
    build_episode_index,
    compute_effective_rank,
    decode_jpeg_frame,
    infer_keep_every,
)


def infer_embodiment_name(task_name: str) -> str:
    """Group tasks by robot morphology so same-arm tasks share one Control-Affine Jacobian trunk."""
    low = task_name.lower()
    for tag in ("openarm_bi", "tworobot", "openarm", "franka", "widowx", "ur5e", "ur10", "kinova", "fetch", "panda"):
        if tag in low.replace("-", "_"):
            return tag
    if low.endswith("-v3"):
        return "sawyer"
    if ":" in low:
        return "dmc_" + low.split(":", 1)[0]
    return "default_arm"


def sample_trajectory_window(
    td: Dict,
    batch_size: int,
    horizon: int,
    max_cams: int,
    img_sz: int,
    history: int,
    delay_max: int,
    rng: np.random.Generator,
    device: torch.device,
):
    """Decode contiguous (H+1)-step visual windows [B, H+1, max_cams, 3*history, img, img]."""
    ep = td["ep"].numpy()
    n = len(ep)
    prev_idx = td["prev_idx"].numpy()

    valid_starts = np.where(ep[: n - horizon] == ep[horizon:])[0]
    if len(valid_starts) == 0:
        valid_starts = np.arange(max(1, n - horizon))
    starts = rng.choice(valid_starts, size=batch_size, replace=(len(valid_starts) < batch_size))

    jbuf, joff = td["jpg_buf"], td["jpg_off"]
    imgs_seq = []
    masks_0 = None
    for b_i, s in enumerate(starts):
        delay = int(rng.integers(0, delay_max + 1)) if delay_max > 0 else 0
        ep_s = s
        while ep_s > 0 and ep[ep_s - 1] == ep[s] and (s - ep_s) < delay:
            ep_s -= 1
        step_frames = []
        for k in range(horizon + 1):
            idx_k = max(ep_s, int(s + k - delay))
            curr, mk = decode_jpeg_frame(jbuf, joff[idx_k], max_cams=max_cams, img=img_sz)
            if history >= 2:
                prev, _ = decode_jpeg_frame(jbuf, joff[int(prev_idx[idx_k])], max_cams=max_cams, img=img_sz)
                stacked = torch.cat([prev, curr], dim=1)
            else:
                stacked = curr
            step_frames.append(stacked)
            if k == 0 and b_i == 0:
                masks_0 = mk
        imgs_seq.append(torch.stack(step_frames, dim=0))

    imgs_t = torch.stack(imgs_seq, dim=0).to(device)
    cam_mask = masks_0.unsqueeze(0).expand(batch_size, -1).to(device)
    p_0 = td["p"][starts].float().to(device)
    a_seq = torch.stack([td["y"][starts + k].float() for k in range(horizon)], dim=1).to(device)
    txt = td["text_tokens"][starts].float().to(device) if "text_tokens" in td else None
    return imgs_t, cam_mask, p_0, a_seq, txt


def run_synthetic_demo(args) -> None:
    """Self-contained synthetic training verification (zero external dataset needed)."""
    dev = torch.device(args.device)
    torch.manual_seed(args.seed)
    policy = TCJepaPolicy(
        d_out=7, p_max=14, max_cams=2, img=64, history=2,
        num_kp=12, slot_dim=8, hidden=128, rank=8, text_dim=64, op_dim=16,
    ).to(dev)
    policy.add_embodiment("franka", device=dev)
    policy.add_task_operator("pick_cube", device=dev)

    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=1e-4)
    b, h = args.batch_size, args.horizon
    t0 = time.time()

    for step in range(1, args.steps + 1):
        imgs = torch.randint(0, 256, (b, h + 1, 2, 6, 64, 64), dtype=torch.uint8, device=dev)
        cmask = torch.ones((b, 2), dtype=torch.float32, device=dev)
        p_0 = torch.randn((b, 14), device=dev)
        a_seq = torch.randn((b, h, 7), device=dev).clamp(-1.0, 1.0)
        txt = torch.randn((b, 2, 64), device=dev)

        flat_imgs = imgs.reshape(b * (h + 1), 2, 6, 64, 64)
        flat_mask = cmask.unsqueeze(1).expand(b, h + 1, 2).reshape(b * (h + 1), 2)
        z_seq = policy.encode_chw(flat_imgs, flat_mask).reshape(b, h + 1, -1)

        phys = policy.causal_markov_blanket_loss(
            z_seq, p_0, a_seq, beta_shannon=args.beta_shannon,
            text_tokens=txt, cam_mask=cmask, embodiment="franka",
        )
        lang = policy.language_tangent_loss(z_seq, txt, num_neg=max(0, min(7, b - 1)), tau_lang=args.tau_lang)
        loss = phys["loss"] + args.lambda_lang * lang["loss_lang"]

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 5.0)
        opt.step()

        if step == 1 or step % 20 == 0 or step == args.steps:
            er = compute_effective_rank(z_seq[:, 0]) if b >= 2 else 1.0
            print(
                f"[demo] step {step:4d}/{args.steps} | loss={loss.item():.4f} "
                f"act_id={phys['loss_action_id'].item():.4f} teleo={phys['loss_teleo'].item():.4f} "
                f"shannon={phys['loss_shannon'].item():.4f} lang={lang['loss_lang'].item():.4f} "
                f"erank(z)={er:.1f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(
        {
            "config": {
                "d_out": 7, "p_max": 14, "max_cams": 2, "img": 64, "history": 2,
                "num_kp": 12, "slot_dim": 8, "hidden": 128, "rank": 8, "text_dim": 64, "op_dim": 16,
            },
            "embodiments": ["franka"],
            "tasks": ["pick_cube"],
            "model": policy.state_dict(),
        },
        args.out,
    )
    print(f"Saved TC-JEPA checkpoint to {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Tangent-Cotangent JEPA (Variational Free Energy).")
    ap.add_argument("--data-dir", default=None, help="Directory of `.pt` RGB trajectory files")
    ap.add_argument("--synthetic-demo", action="store_true", help="Run self-contained synthetic verification")
    ap.add_argument("--out", default="runs/tc_jepa.pt", help="Output checkpoint path")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--horizon", type=int, default=4)
    ap.add_argument("--history", type=int, default=2, choices=[1, 2])
    ap.add_argument("--num-kp", type=int, default=16)
    ap.add_argument("--slot-dim", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--beta-shannon", type=float, default=2e-2)
    ap.add_argument("--tau-lang", type=float, default=0.1)
    ap.add_argument("--lambda-lang", type=float, default=1.0)
    ap.add_argument("--enable-lang", action="store_true")
    ap.add_argument("--delay-max", type=int, default=1, help="Max randomized observation lag steps")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.synthetic_demo:
        run_synthetic_demo(args)
        return

    if not args.data_dir:
        raise ValueError("Specify --data-dir <path> or --synthetic-demo")

    pt_paths = sorted(glob.glob(os.path.join(args.data_dir, "*.pt")))
    if not pt_paths:
        raise FileNotFoundError(f"No .pt files found in {args.data_dir}")

    dev = torch.device(args.device)
    tasks_data: List[Dict] = []
    p_max, d_out = 1, 1
    max_cams, img_sz, text_dim = 3, 128, 768

    for p in pt_paths:
        name = os.path.splitext(os.path.basename(p))[0]
        d = torch.load(p, map_location="cpu", weights_only=False)
        ke = int(d.get("keep_every", 0)) or infer_keep_every(d["ep"], int(d.get("episode_len", 0)))
        prev_idx, _, _, _, _ = build_episode_index(d["ep"], keep_every=ke, jepa_horizon=args.horizon)
        d["name"] = name
        d["embodiment"] = infer_embodiment_name(name)
        d["prev_idx"] = prev_idx
        p_max = max(p_max, int(d["p"].shape[1]))
        d_out = max(d_out, int(d["y"].shape[1]))
        if "text_tokens" in d:
            text_dim = int(d["text_tokens"].shape[-1])
        tasks_data.append(d)

    policy = TCJepaPolicy(
        d_out=d_out, p_max=p_max, max_cams=max_cams, img=img_sz, history=args.history,
        num_kp=args.num_kp, slot_dim=args.slot_dim, hidden=args.hidden, rank=args.rank,
        text_dim=text_dim,
    ).to(dev)

    embodiments = sorted({td["embodiment"] for td in tasks_data})
    for emb in embodiments:
        policy.add_embodiment(emb, device=dev)
    for td in tasks_data:
        policy.add_task_operator(td["name"], device=dev)

    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=1e-4)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    for step in range(1, args.steps + 1):
        td = tasks_data[int(rng.integers(0, len(tasks_data)))]
        imgs_t, cmask, p_0, a_seq, txt = sample_trajectory_window(
            td, args.batch_size, args.horizon, max_cams, img_sz,
            args.history, args.delay_max, rng, dev,
        )
        if a_seq.shape[-1] < d_out:
            a_seq = torch.nn.functional.pad(a_seq, (0, d_out - a_seq.shape[-1]))

        b, hp1 = imgs_t.shape[:2]
        z_seq = policy.encode_chw(
            imgs_t.reshape(b * hp1, max_cams, policy.in_ch, img_sz, img_sz),
            cmask.unsqueeze(1).expand(b, hp1, max_cams).reshape(b * hp1, max_cams),
        ).reshape(b, hp1, -1)

        use_txt = txt if (args.enable_lang and txt is not None) else None
        phys = policy.causal_markov_blanket_loss(
            z_seq, p_0, a_seq, beta_shannon=args.beta_shannon,
            task_name=td["name"], text_tokens=use_txt,
            cam_mask=cmask, embodiment=td["embodiment"],
        )
        loss = phys["loss"]
        if use_txt is not None:
            lang = policy.language_tangent_loss(z_seq, use_txt, tau_lang=args.tau_lang)
            loss = loss + args.lambda_lang * lang["loss_lang"]

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 5.0)
        opt.step()

        if step == 1 or step % 200 == 0 or step == args.steps:
            er = compute_effective_rank(z_seq[:, 0].detach()) if b >= 2 else 1.0
            print(
                f"step {step:5d}/{args.steps} | task={td['name']} loss={loss.item():.4f} "
                f"act_id={phys['loss_action_id'].item():.4f} teleo={phys['loss_teleo'].item():.4f} "
                f"erank(z)={er:.1f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(
        {
            "config": {
                "d_out": d_out, "p_max": p_max, "max_cams": max_cams, "img": img_sz,
                "history": args.history, "num_kp": args.num_kp, "slot_dim": args.slot_dim,
                "hidden": args.hidden, "rank": args.rank, "text_dim": text_dim,
            },
            "embodiments": embodiments,
            "tasks": [td["name"] for td in tasks_data],
            "model": policy.state_dict(),
        },
        args.out,
    )
    print(f"Saved TC-JEPA checkpoint to {args.out}")


if __name__ == "__main__":
    main()
