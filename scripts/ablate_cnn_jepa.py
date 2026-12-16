"""Controlled 4-Way Ablation Driver for solved-jepa-robotics:
  - Arm A: 1-Frame CNN Baseline                     (history=1, jepa=0, sigreg=0, sadl=0)
  - Arm B: 2-Frame CNN                              (history=2, jepa=0, sigreg=0, sadl=0)
  - Arm C: 2-Frame + Static AC-JEPA                 (history=2, jepa_mode=static, jepa_w=0.5, sigreg=0, sadl=0)
  - Arm D: 2-Frame + Delta-z AC-JEPA + SIGReg + SADL (history=2, jepa_mode=delta, jepa_w=0.5, sigreg_w=0.1, sadl_w=0.5)

Protocol (strictly matched seed, batch size, and optimization budget across all 4 arms):
  1. Trains shared ConvEncoderMultiFrame + LowRankMLP base + seen-task deltas on `--seen-tasks`
     (auto-split 75%/25% from `--data-dir` when not explicitly specified).
  2. Freezes the shared visual encoder and MLP base, adapting ONLY the compact per-task low-rank
     deltas on `--holdout-tasks` (`--adapt-steps`) to measure frozen-backbone transfer.
  3. Evaluates every arm with `scripts/eval_policy.py` and writes `ABLATION_SUMMARY.md` + `ablation_results.json`.

Usage:
  python scripts/ablate_cnn_jepa.py \
    --data-dir runs/rgb_dataset \
    --out-dir runs/ablation_4way \
    --gpus 0,1,2,3 --steps 15000 --adapt-steps 2000
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import time


def build_arm_specs(jepa_weight=0.5, jepa_horizon=2, sigreg_weight=0.1, sadl_weight=0.5):
    return [
        dict(
            key="A",
            name="arm_a_1f",
            title="1-Frame CNN Baseline",
            history=1,
            jepa_mode="static",
            jepa_weight=0.0,
            jepa_horizon=jepa_horizon,
            sigreg_weight=0.0,
            sadl_weight=0.0,
        ),
        dict(
            key="B",
            name="arm_b_2f",
            title="2-Frame CNN",
            history=2,
            jepa_mode="static",
            jepa_weight=0.0,
            jepa_horizon=jepa_horizon,
            sigreg_weight=0.0,
            sadl_weight=0.0,
        ),
        dict(
            key="C",
            name="arm_c_2f_static_jepa",
            title="2-Frame + Static AC-JEPA",
            history=2,
            jepa_mode="static",
            jepa_weight=float(jepa_weight),
            jepa_horizon=int(jepa_horizon),
            sigreg_weight=0.0,
            sadl_weight=0.0,
        ),
        dict(
            key="D",
            name="arm_d_2f_delta_jepa_sadl",
            title="2-Frame + Delta-z AC-JEPA + SIGReg + SADL (Solved-JEPA)",
            history=2,
            jepa_mode="delta",
            jepa_weight=float(jepa_weight),
            jepa_horizon=int(jepa_horizon),
            sigreg_weight=float(sigreg_weight),
            sadl_weight=float(sadl_weight),
        ),
    ]


def discover_tasks(data_dirs):
    tags = []
    seen = set()
    for d in data_dirs:
        for p in sorted(glob.glob(os.path.join(d, "*.pt"))):
            t = os.path.splitext(os.path.basename(p))[0]
            if t not in seen:
                seen.add(t)
                tags.append(t)
    return tags


def run_cmd(cmd, env, log_path):
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as lf:
        p = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    return p.returncode


def build_train_cmd(py_main, repo_dir, gpus, data_dirs, seen_tasks, holdout_tasks, arm, out_ckpt, args):
    torchrun = os.path.join(os.path.dirname(py_main), "torchrun")
    if len(gpus) > 1 and os.path.exists(torchrun):
        cmd = [
            torchrun, "--standalone", f"--nproc_per_node={len(gpus)}",
            os.path.join(repo_dir, "scripts", "train_cnn_jepa_ddp.py"),
        ]
    else:
        cmd = [py_main, os.path.join(repo_dir, "scripts", "train_cnn_jepa_ddp.py")]
    cmd += [
        "--data-dir", *data_dirs,
        "--tasks", *(seen_tasks + holdout_tasks),
        "--holdout", *holdout_tasks,
        "--history", str(arm["history"]),
        "--jepa-mode", str(arm["jepa_mode"]),
        "--jepa-weight", str(arm["jepa_weight"]),
        "--jepa-horizon", str(arm["jepa_horizon"]),
        "--sigreg-weight", str(arm["sigreg_weight"]),
        "--sadl-weight", str(arm["sadl_weight"]),
        "--ema-start", str(args.ema_start),
        "--ema-end", str(args.ema_end),
        "--hidden", str(args.hidden),
        "--rank", str(args.rank),
        "--num-kp", str(args.num_kp),
        "--pooled", str(args.pooled),
        "--steps", str(args.steps),
        "--adapt-steps", str(args.adapt_steps),
        "--adapt-batch", str(args.adapt_batch),
        "--adapt-lr", str(args.adapt_lr),
        "--tasks-per-gpu", str(args.tasks_per_gpu),
        "--frames-per-task", str(args.frames_per_task),
        "--num-workers", str(args.num_workers),
        "--lr", str(args.lr),
        "--wd", str(args.wd),
        "--val-every", str(args.val_every),
        "--seed", str(args.seed),
        "--out", out_ckpt,
    ]
    return cmd


def main():
    ap = argparse.ArgumentParser(description="Run a controlled 4-arm Solved-JEPA ablation.")
    ap.add_argument("--data-dir", nargs="+", required=True, help="Directory(ies) containing .pt RGB task datasets")
    ap.add_argument("--out-dir", required=True, help="Output directory for checkpoints, logs, and summary")
    ap.add_argument("--gpus", default="0", help="Comma-separated GPU IDs (e.g. 0,1,2,3)")
    ap.add_argument("--arms", default="A,B,C,D", help="Subset of arms to run (e.g. A,B,C,D)")
    ap.add_argument("--seen-tasks", nargs="*", default=None, help="Explicit seen task tags (optional)")
    ap.add_argument("--holdout-tasks", nargs="*", default=None, help="Explicit holdout task tags (optional)")
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--adapt-steps", type=int, default=2000)
    ap.add_argument("--adapt-batch", type=int, default=256)
    ap.add_argument("--adapt-lr", type=float, default=1e-3)
    ap.add_argument("--tasks-per-gpu", type=int, default=12)
    ap.add_argument("--frames-per-task", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--num-kp", type=int, default=48)
    ap.add_argument("--pooled", type=int, default=96)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--val-every", type=int, default=2500)
    ap.add_argument("--jepa-weight", type=float, default=0.5)
    ap.add_argument("--jepa-horizon", type=int, default=2)
    ap.add_argument("--sigreg-weight", type=float, default=0.1)
    ap.add_argument("--sadl-weight", type=float, default=0.5)
    ap.add_argument("--ema-start", type=float, default=0.996)
    ap.add_argument("--ema-end", type=float, default=0.9995)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(args.out_dir, exist_ok=True)
    gpus = [int(g.strip()) for g in args.gpus.split(",") if g.strip()]
    want_arms = {k.strip().upper() for k in args.arms.split(",") if k.strip()}

    all_tags = discover_tasks(args.data_dir)
    if not all_tags:
        raise RuntimeError(f"No .pt datasets found in {args.data_dir}")

    if args.seen_tasks is not None and args.holdout_tasks is not None:
        seen_tasks, holdout_tasks = list(args.seen_tasks), list(args.holdout_tasks)
    else:
        n_hold = max(1, len(all_tags) // 4) if len(all_tags) >= 4 else 0
        holdout_tasks = all_tags[-n_hold:] if n_hold > 0 else []
        seen_tasks = all_tags[: len(all_tags) - n_hold]

    arms = [a for a in build_arm_specs(args.jepa_weight, args.jepa_horizon, args.sigreg_weight, args.sadl_weight) if a["key"] in want_arms]
    results = []

    for arm in arms:
        ckpt = os.path.join(args.out_dir, f"{arm['name']}.pt")
        log_path = os.path.join(args.out_dir, "logs", f"train_{arm['name']}.log")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpus)
        env["PYTHONPATH"] = repo_dir

        t0 = time.time()
        cmd = build_train_cmd(sys.executable, repo_dir, gpus, args.data_dir, seen_tasks, holdout_tasks, arm, ckpt, args)
        rc = run_cmd(cmd, env, log_path)
        elapsed = round(time.time() - t0, 1)
        if rc != 0 or not os.path.exists(ckpt):
            raise RuntimeError(f"Arm {arm['key']} failed (rc={rc}); inspect {log_path}")

        eval_json = os.path.join(args.out_dir, f"eval_{arm['name']}.json")
        eval_cmd = [
            sys.executable, os.path.join(repo_dir, "scripts", "eval_policy.py"),
            "--ckpt", ckpt, "--data-dir", args.data_dir[0], "--out", eval_json,
        ]
        subprocess.run(eval_cmd, env=env, check=True)
        with open(eval_json, encoding="utf-8") as fh:
            ev = json.load(fh)
        off = ev.get("offline_eval", {})
        results.append({
            "arm": arm["key"],
            "title": arm["title"],
            "deploy_params": ev["deploy_params"],
            "mean_val_mse": off.get("mean_val_mse"),
            "val_erank_H": off.get("val_erank_H"),
            "train_seconds": elapsed,
            "ckpt": ckpt,
        })

    out_json = os.path.join(args.out_dir, "ablation_results.json")
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump({"seen_tasks": seen_tasks, "holdout_tasks": holdout_tasks, "arms": results}, fh, indent=2)

    lines = [
        "# Controlled 4-Arm Ablation Summary\n",
        "| Arm | Configuration | Deploy Params | Mean Val MSE | Encoder `erank(H)` | Train Time |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in results:
        mse_s = f"{r['mean_val_mse']:.5f}" if r["mean_val_mse"] is not None else "—"
        er_s = f"{r['val_erank_H']:.1f}" if r["val_erank_H"] is not None else "—"
        lines.append(f"| {r['arm']} | {r['title']} | {r['deploy_params']/1e6:.3f}M | {mse_s} | {er_s} | {r['train_seconds']:.0f}s |")

    summary_md = os.path.join(args.out_dir, "ABLATION_SUMMARY.md")
    with open(summary_md, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"Wrote {summary_md} and {out_json}")


if __name__ == "__main__":
    main()
