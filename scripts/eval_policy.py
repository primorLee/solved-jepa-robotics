"""Standalone checkpoint inspector, offline evaluator, and closed-loop inference helper
for UnifiedCNNJepaPolicy checkpoints.

Usage:
  # Inspect deploy parameter count and config:
  python scripts/eval_policy.py --ckpt runs/solved_jepa.pt

  # Evaluate offline action MSE and per-camera encoder effective rank erank(H):
  python scripts/eval_policy.py --ckpt runs/solved_jepa.pt --data-dir runs/rgb_dataset --out eval_summary.json
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from solved_jepa.unified_cnn_jepa import (  # noqa: E402
    FrameHistoryBuffer,
    build_episode_index,
    compute_per_camera_erank,
    decode_jpeg_frame,
    infer_keep_every,
    load_unified_cnn_jepa,
)


class ClosedLoopRunner:
    """Minimal episode-scoped closed-loop inference wrapper for any simulator.

    Example:
        runner = ClosedLoopRunner("runs/solved_jepa.pt", task="drawer-open-v3", device="cuda")
        runner.reset()
        action = runner.act(imgs_hwc, proprio_vec)  # imgs_hwc: [N, C, H, W, 3] uint8
    """

    def __init__(self, ckpt_path: str, task: str, act_dim: int | None = None,
                 prev_stride: int | None = None, device: str = "cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model, self.tasks, self.cfg = load_unified_cnn_jepa(ckpt_path, self.device)
        if task not in self.tasks:
            raise KeyError(f"Task '{task}' not found in checkpoint ({len(self.tasks)} tasks loaded)")
        self.task = task
        self.act_dim = act_dim
        self.history = int(self.cfg.get("history", 2))
        if prev_stride is None:
            ps_map = self.cfg.get("prev_stride", {})
            prev_stride = int(ps_map.get(task, 2)) if isinstance(ps_map, dict) else 2
        self.buf = FrameHistoryBuffer(prev_stride=prev_stride) if self.history >= 2 else None

    def reset(self):
        if self.buf is not None:
            self.buf.reset()

    @torch.no_grad()
    def act(self, imgs_hwc: torch.Tensor, prop: torch.Tensor) -> torch.Tensor:
        imgs_hwc = imgs_hwc.to(self.device)
        prop = prop.to(self.device).float()
        prev_im = self.buf.step_and_get_prev(imgs_hwc) if self.buf is not None else None
        return self.model.act(imgs_hwc, prop, task=self.task, act_dim=self.act_dim, prev_imgs_hwc=prev_im)


@torch.no_grad()
def evaluate_offline(model, tasks, cfg, data_dir: str, max_frames_per_task: int = 128, device="cuda"):
    """Evaluate offline validation MSE and per-camera encoder effective rank on `.pt` trajectory files."""
    history = int(cfg.get("history", 2))
    max_cams = int(cfg.get("max_cams", 3))
    img_sz = int(cfg.get("img", 128))
    p_max = int(cfg.get("p_max", model.p_max))

    pt_files = {}
    for p in sorted(glob.glob(os.path.join(data_dir, "*.pt"))):
        stem = os.path.splitext(os.path.basename(p))[0]
        pt_files[stem] = p

    per_task = {}
    all_h, all_masks = [], []
    rng = np.random.default_rng(0)

    for task in tasks:
        if task not in pt_files:
            continue
        d = torch.load(pt_files[task], map_location="cpu", weights_only=False)
        jbuf, joff = d["jpg_buf"], d["jpg_off"]
        p_all, y_all = d["p"].float(), d["y"].float()
        ep = d["ep"]
        ke = int(d.get("keep_every", 0)) or infer_keep_every(ep, int(d.get("episode_len", 0)))
        prev_idx, _, _ = build_episode_index(ep, keep_every=ke, jepa_horizon=1)
        n = len(p_all)
        val_start = int(n * 0.9)
        pool = np.arange(val_start, n) if n - val_start >= 8 else np.arange(n)
        picks = rng.choice(pool, size=min(max_frames_per_task, len(pool)), replace=False)

        imgs_list, masks_list = [], []
        for idx in picks:
            curr, mk = decode_jpeg_frame(jbuf, joff[int(idx)], max_cams=max_cams, img=img_sz)
            if history >= 2:
                prev, _ = decode_jpeg_frame(jbuf, joff[int(prev_idx[int(idx)])], max_cams=max_cams, img=img_sz)
                stacked = torch.cat([prev, curr], dim=1)
            else:
                stacked = curr
            imgs_list.append(stacked)
            masks_list.append(mk)

        imgs_t = torch.stack(imgs_list).unsqueeze(0).to(device)    # [1, K, max_cams, 3*H, img, img]
        masks_t = torch.stack(masks_list).unsqueeze(0).to(device)  # [1, K, max_cams]
        prop_t = p_all[picks].to(device)
        if prop_t.shape[1] < p_max:
            prop_t = torch.nn.functional.pad(prop_t, (0, p_max - prop_t.shape[1]))
        elif prop_t.shape[1] > p_max:
            prop_t = prop_t[:, :p_max]
        prop_t = prop_t.unsqueeze(0)  # [1, K, p_max]
        y_true = y_all[picks].to(device)
        act_dim = y_true.shape[1]

        pred_norm, vis = model.forward_batch_tasks([task], imgs_t, masks_t, prop_t, return_vis=True)
        all_h.append(vis[0].cpu())
        all_masks.append(masks_t[0].cpu())

        tid = model.task_to_idx[task] if getattr(model, "per_task_norm", False) else None
        pred = model.denormalize_act(pred_norm[0], tid, act_dim=act_dim) if tid is not None else pred_norm[0, :, :act_dim]
        mse = float(torch.nn.functional.mse_loss(pred, y_true).item())
        per_task[task] = {"val_mse": mse, "n_frames": int(len(picks)), "act_dim": int(act_dim)}

    mean_mse = float(np.mean([v["val_mse"] for v in per_task.values()])) if per_task else None
    erank = None
    if all_h:
        h_cat = torch.cat(all_h, dim=0)
        m_cat = torch.cat(all_masks, dim=0)
        erank = float(compute_per_camera_erank(h_cat, m_cat, max_cams=max_cams, cam_dim=model.cam_dim))

    return {"evaluated_tasks": len(per_task), "mean_val_mse": mean_mse, "val_erank_H": erank, "per_task": per_task}


def main():
    ap = argparse.ArgumentParser(description="Inspect and evaluate a UnifiedCNNJepaPolicy checkpoint.")
    ap.add_argument("--ckpt", required=True, help="Path to saved deployment checkpoint (.pt)")
    ap.add_argument("--data-dir", default=None, help="Optional directory of .pt RGB datasets for offline evaluation")
    ap.add_argument("--max-frames", type=int, default=128, help="Validation frames sampled per task")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None, help="Optional JSON output path")
    args = ap.parse_args()

    model, tasks, cfg = load_unified_cnn_jepa(args.ckpt, args.device)
    total_params = sum(p.numel() for p in model.parameters())
    enc_params = sum(p.numel() for p in model.encs.parameters())
    summary = {
        "ckpt": args.ckpt,
        "num_tasks": len(tasks),
        "history": int(cfg.get("history", 2)),
        "hidden": int(cfg.get("hidden", 512)),
        "rank": int(cfg.get("rank", 32)),
        "deploy_params": int(total_params),
        "encoder_params": int(enc_params),
        "file_size_mb": round(os.path.getsize(args.ckpt) / (1024 * 1024), 2),
    }
    if args.data_dir:
        summary["offline_eval"] = evaluate_offline(
            model, tasks, cfg, args.data_dir, max_frames_per_task=args.max_frames, device=args.device
        )

    print(json.dumps(summary, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)


if __name__ == "__main__":
    main()
