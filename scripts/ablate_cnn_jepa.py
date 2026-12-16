"""Controlled 4-Way Ablation on 4 GPUs for Upgraded Unified No-DINO CNN Visual Expert:
  - Arm A: 1-Frame CNN Baseline                     (history=1, jepa=0, sigreg=0, sadl=0)
  - Arm B: 2-Frame (t-2, t) CNN                     (history=2, jepa=0, sigreg=0, sadl=0)
  - Arm C: 2-Frame + Static AC-JEPA                 (history=2, jepa_mode=static, jepa_w=0.5, sigreg=0, sadl=0)
  - Arm D: 2-Frame + Delta-z AC-JEPA + SIGReg + SADL (history=2, jepa_mode=delta, jepa_w=0.5, sigreg_w=0.1, sadl_w=0.5)

Protocol (strictly matched across all 4 arms):
  1. Jointly trains shared ConvEncoder + LowRankMLP base + seen-task deltas on 12 seen tasks (identical seed/steps/batch).
  2. Freezes encs + mlp.base + mlp.B and fits ONLY the ~18K per-task low-rank delta (--adapt-steps 2000)
     on 4 held-out unseen tasks (2 dynamic velocity + 2 tight precision) to directly measure frozen-base transfer!
  3. Evaluates ALL seen + held-out tasks closed-loop in parallel across --gpus on unseen --eval-seed 2000.
  4. Writes crisp side-by-side comparison markdown table (ABLATION_SUMMARY.md) & JSON (ablation_results.json)
     reporting Encoder Effective Rank erank(H), k/q, Seen closed-loop success, and Held-Out frozen-base transfer success!

Usage:
  python scripts/ablate_cnn_jepa.py \\
    --data-dir runs/armD_all177/img_r0 \\
    --out-dir runs/ablate_cnn_jepa_4way \\
    --gpus 0,1,2,3 --steps 15000 --adapt-steps 2000
"""

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from collections import defaultdict

import torch


# Default 12 seen tasks: diverse dynamic velocity, articulation, precision, and grasping
DEFAULT_SEEN_TASKS = [
    "dg_catchball_opn",                                   # Dyn-CatchFallingBall-v1 (dynamic)
    "a1_af_dgp_keepballinzone_density600_radius0p04",     # Dyn-KeepBallInZone-v1 (dynamic)
    "a1_af_keeppuckinzone_max0p2_min0p1_density2000",     # Dyn-KeepPuckInZone-v1 (dynamic)
    "a1_af_dgp_dyn_redirectpuck_density1000_size0p03",    # Dyn-RedirectSlidingPuck-v1 (dynamic)
    "a1_af_stopball_density1000_radius0p035_c9",          # Dyn-StopBall-v1 (dynamic)
    "a1_af_closedrawer_damping4_density150",              # Dyn-CloseDrawer-v1 (articulation)
    "a1_af_closeslidingdoor_damping8_w0p05",              # Dyn-CloseSlidingDoor-v1 (articulation)
    "a1_dyn_closedoor",                                   # Dyn-CloseDoor-v1 (articulation)
    "a1_dyn_fliplever",                                   # Dyn-FlipLever-v1 (contact/articulation)
    "a1_af_placering_density1500_outer0p045",             # Dyn-PlaceRing-v1 (precision)
    "fd_pickcube_panda_cube0p02_goalth0p025_maxgoa0p1",   # PickCube-v1 (grasping)
    "a1_stackcube_s7b_c9",                                # StackCube-v1 (precision)
]

# Default 4 held-out unseen tasks: 2 dynamic velocity + 2 tight precision
DEFAULT_HOLDOUT_TASKS = [
    "n7_af_catchrollingball_density2500_radius0p0365",    # Dyn-CatchRollingBall-v1 (dynamic velocity)
    "a1_af_hitball_c2_density4500_radius0p0475_c9",       # Dyn-HitMovingBall-v1 (dynamic velocity)
    "a1_af_dgp_dyn_inserttileinslot_r2_clear0p003_h0p03", # Dyn-InsertTileInSlot-v1 (3mm precision)
    "a1_af_bp_peginsert_clearance0p005",                  # PegInsertionSide-v1 (5mm precision)
]

TASK_CATEGORY = {
    "n7_af_catchrollingball_density2500_radius0p0365": "dynamic_vel",
    "a1_af_hitball_c2_density4500_radius0p0475_c9": "dynamic_vel",
    "a1_af_dgp_dyn_inserttileinslot_r2_clear0p003_h0p03": "precision",
    "a1_af_bp_peginsert_clearance0p005": "precision",
    "dg_catchball_opn": "dynamic_vel",
    "a1_af_dgp_keepballinzone_density600_radius0p04": "dynamic_vel",
    "a1_af_keeppuckinzone_max0p2_min0p1_density2000": "dynamic_vel",
    "a1_af_dgp_dyn_redirectpuck_density1000_size0p03": "dynamic_vel",
    "a1_af_stopball_density1000_radius0p035_c9": "dynamic_vel",
    "a1_af_closedrawer_damping4_density150": "articulation",
    "a1_af_closeslidingdoor_damping8_w0p05": "articulation",
    "a1_dyn_closedoor": "articulation",
    "a1_dyn_fliplever": "articulation",
    "a1_af_placering_density1500_outer0p045": "precision",
    "fd_pickcube_panda_cube0p02_goalth0p025_maxgoa0p1": "grasping",
    "a1_stackcube_s7b_c9": "precision",
}


def build_arm_specs(jepa_weight=0.5, jepa_horizon=2, sigreg_weight=0.1, sadl_weight=0.5):
    return [
        dict(
            key="A",
            name="arm_a_1f",
            title="Arm A: 1-Frame CNN (Baseline)",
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
            title="Arm B: 2-Frame CNN",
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
            title="Arm C: 2-Frame + Static AC-JEPA",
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
            title="Arm D: 2-Frame + Delta-z AC-JEPA + SIGReg + SADL",
            history=2,
            jepa_mode="delta",
            jepa_weight=float(jepa_weight),
            jepa_horizon=int(jepa_horizon),
            sigreg_weight=float(sigreg_weight),
            sadl_weight=float(sadl_weight),
        ),
    ]


def check_gpus_free(gpus, max_used_mib=2000, allow_busy=False):
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
    )
    info = {}
    for line in out.strip().splitlines():
        idx, mem, util = [int(x.strip()) for x in line.split(",")]
        info[idx] = (mem, util)
    busy = [(g, *info[g]) for g in gpus if g in info and info[g][0] > max_used_mib]
    if busy and not allow_busy:
        raise RuntimeError(f"Refusing to run on occupied GPUs: {busy} (pass --allow-busy to override)")
    return info


def run_cmd(cmd, env, log_path):
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as lf:
        p = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    return p.returncode


def load_done_eval_tags(eval_path, label):
    done = set()
    if not eval_path or not os.path.exists(eval_path):
        return done
    with open(eval_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                if r.get("label") == label:
                    done.add(r["tag"])
            except Exception:
                pass
    return done


def build_train_cmd(py_main, code_dir, gpus, data_dirs, seen_tasks, holdout_tasks, arm, out_ckpt, a):
    torchrun = os.path.join(os.path.dirname(py_main), "torchrun")
    if len(gpus) > 1 and os.path.exists(torchrun):
        cmd = [
            torchrun, "--standalone", f"--nproc_per_node={len(gpus)}",
            os.path.join(code_dir, "scripts", "train_cnn_jepa_ddp.py"),
        ]
    else:
        cmd = [py_main, os.path.join(code_dir, "scripts", "train_cnn_jepa_ddp.py")]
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
        "--ema-start", str(a.ema_start),
        "--ema-end", str(a.ema_end),
        "--hidden", str(a.hidden),
        "--rank", str(a.rank),
        "--num-kp", str(a.num_kp),
        "--pooled", str(a.pooled),
        "--steps", str(a.steps),
        "--adapt-steps", str(a.adapt_steps),
        "--adapt-batch", str(a.adapt_batch),
        "--adapt-lr", str(a.adapt_lr),
        "--tasks-per-gpu", str(a.tasks_per_gpu),
        "--frames-per-task", str(a.frames_per_task),
        "--num-workers", str(a.num_workers),
        "--lr", str(a.lr),
        "--wd", str(a.wd),
        "--val-every", str(a.val_every),
        "--seed", str(a.seed),
        "--out", out_ckpt,
    ]
    return cmd


def run_eval_wave(tags, by_tag, gpus, py_main, code_dir, experts_dir, ckpt, eval_out, label,
                  eval_seed, ms_envs, ms_batches, cpu_envs, per_worker, log_dir):
    q = queue.Queue()
    for tag in tags:
        q.put(tag)
    done = load_done_eval_tags(eval_out, label)
    results = []
    lock = threading.Lock()

    def worker(gpu_id):
        while True:
            try:
                tag = q.get_nowait()
            except queue.Empty:
                return
            if tag in done:
                with lock:
                    results.append((tag, 0, "skipped_exists"))
                q.task_done()
                continue
            m = by_tag[tag]
            sim = m["simulator"]
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            env["MUJOCO_GL"] = "egl"
            env["PYOPENGL_PLATFORM"] = "egl"
            env["MUJOCO_EGL_DEVICE_ID"] = str(gpu_id)
            env["OMP_NUM_THREADS"] = "1"
            env["OPENBLAS_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"
            env["MS_SKIP_ASSET_DOWNLOAD_PROMPT"] = "1"
            env["PYTHONPATH"] = code_dir

            def build_cmd(cur_ms_envs, cur_batches):
                c = [
                    py_main, os.path.join(code_dir, "scripts", "cnn_eval_jepa.py"),
                    "--experts-dir", experts_dir,
                    "--tag", tag,
                    "--drivers", "cnn",
                    "--ckpt", ckpt,
                    "--seed", str(eval_seed),
                    "--eval-out", eval_out,
                    "--label", label,
                ]
                if sim == "ManiSkill3":
                    c += ["--n-envs", str(cur_ms_envs), "--batches", str(cur_batches)]
                else:
                    c += ["--n-envs", str(cpu_envs), "--per-worker", str(per_worker)]
                return c

            t0 = time.time()
            lp = os.path.join(log_dir, f"eval_{label}_{tag}.log")
            rc = run_cmd(build_cmd(ms_envs, ms_batches), env, lp)
            if rc != 0 and sim == "ManiSkill3" and ms_envs > 16:
                lp2 = os.path.join(log_dir, f"eval_{label}_{tag}_retry.log")
                rc = run_cmd(build_cmd(max(16, ms_envs // 2), ms_batches * 2), env, lp2)
            dt = time.time() - t0
            status = "ok" if rc == 0 else f"fail_rc{rc}"
            with lock:
                results.append((tag, rc, f"{status} ({dt:.1f}s)"))
                ok_n = sum(1 for _, r, _ in results if r == 0)
                print(f"  [GPU {gpu_id}] [{label}] {len(results)}/{len(tags)} {tag} -> {status} ({dt:.1f}s) | ok={ok_n}", flush=True)
            q.task_done()

    threads = [threading.Thread(target=worker, args=(g,), daemon=True) for g in gpus]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    return results


def _fmt_pct(val):
    return f"{100.0 * val:.1f}%" if val is not None else "—"


def _fmt_mse(val):
    return f"{val:.5f}" if val is not None else "—"


def _fmt_num(val, fmt=".1f"):
    return format(val, fmt) if val is not None else "—"


def _mean_or_none(vals):
    clean = [v for v in vals if v is not None]
    return sum(clean) / len(clean) if clean else None


def generate_ablation_report(arms, seen_tasks, holdout_tasks, by_tag, out_dir, eval_path):
    eval_by_label = defaultdict(dict)
    if os.path.exists(eval_path):
        with open(eval_path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    eval_by_label[r.get("label", "")][r["tag"]] = r
                except Exception:
                    pass

    arm_summaries = {}
    for arm in arms:
        name = arm["name"]
        ckpt_path = os.path.join(out_dir, f"{name}.pt")
        ck_cfg, ck_rep = {}, {}
        if os.path.exists(ckpt_path):
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            ck_cfg = ck.get("config", {})
            ck_rep = ck.get("report", {})

        ev = eval_by_label.get(name, {})
        seen_once = _mean_or_none([ev[t]["success_once"] for t in seen_tasks if t in ev])
        seen_end = _mean_or_none([ev[t]["success_at_end"] for t in seen_tasks if t in ev])
        hold_once = _mean_or_none([ev[t]["success_once"] for t in holdout_tasks if t in ev])
        hold_end = _mean_or_none([ev[t]["success_at_end"] for t in holdout_tasks if t in ev])

        dyn_hold = [t for t in holdout_tasks if TASK_CATEGORY.get(t) == "dynamic_vel"]
        prec_hold = [t for t in holdout_tasks if TASK_CATEGORY.get(t) == "precision"]
        hold_dyn_once = _mean_or_none([ev[t]["success_once"] for t in dyn_hold if t in ev])
        hold_prec_once = _mean_or_none([ev[t]["success_once"] for t in prec_hold if t in ev])

        aux_m = ck_rep.get("final_aux_metrics") or {}
        arm_summaries[name] = dict(
            arm=arm,
            ckpt_path=ckpt_path,
            deploy_params=ck_cfg.get("total_params"),
            enc_params=ck_cfg.get("enc_params"),
            delta_params=ck_cfg.get("delta_params"),
            aux_train_only_params=ck_cfg.get("aux_train_only_params"),
            train_seconds=ck_rep.get("train_seconds"),
            seen_val_mse=ck_rep.get("val_mse"),
            seen_base_mse=ck_rep.get("val_base_only"),
            holdout_val_mse=ck_rep.get("holdout_val_mse"),
            holdout_base_mse=ck_rep.get("holdout_base_only"),
            seen_erank=ck_rep.get("encoder_erank"),
            holdout_erank=ck_rep.get("holdout_encoder_erank"),
            final_k_over_q=aux_m.get("k_over_q") if arm["sadl_weight"] > 0 else None,
            seen_success_once=seen_once,
            seen_success_at_end=seen_end,
            holdout_success_once=hold_once,
            holdout_success_at_end=hold_end,
            holdout_dyn_success_once=hold_dyn_once,
            holdout_prec_success_once=hold_prec_once,
            per_task_val={**(ck_rep.get("train_val") or {}), **(ck_rep.get("holdout_val") or {})},
            per_task_eval=ev,
        )

    lines = [
        "# 4-Way Controlled Ablation: 2-Frame + Delta-z AC-JEPA + SIGReg + SADL\n",
        f"- **Seen tasks ({len(seen_tasks)})**: joint shared encoder + base MLP + per-task low-rank delta",
        f"- **Held-out tasks ({len(holdout_tasks)})**: **FROZEN** `encs + mlp.base + mlp.B`, fitting **ONLY** ~18K per-task low-rank delta\n",
        "## Headline Comparison\n",
        "| Arm | History / Aux | Deploy Params | Seen erank(H) | Hold erank(H) | Final k/q | Seen Succ (Once) | Seen Val MSE | **Holdout Succ (Once)** | Holdout Dyn-Vel | Holdout Precision | Holdout Val MSE |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for arm in arms:
        s = arm_summaries[arm["name"]]
        cfg_desc = (
            f"h={arm['history']}"
            + (f", {arm['jepa_mode']}-JEPA({arm['jepa_weight']})" if arm["jepa_weight"] > 0 else "")
            + (f", SIGReg({arm['sigreg_weight']})" if arm["sigreg_weight"] > 0 else "")
            + (f", SADL({arm['sadl_weight']})" if arm["sadl_weight"] > 0 else "")
        )
        dp = f"{s['deploy_params']/1e6:.3f}M" if s["deploy_params"] else "—"
        lines.append(
            f"| **{arm['title']}** | `{cfg_desc}` | {dp} | "
            f"{_fmt_num(s['seen_erank'], '.1f')} | {_fmt_num(s['holdout_erank'], '.1f')} | "
            f"{_fmt_num(s['final_k_over_q'], '.2f')} | "
            f"{_fmt_pct(s['seen_success_once'])} | {_fmt_mse(s['seen_val_mse'])} | "
            f"**{_fmt_pct(s['holdout_success_once'])}** | "
            f"{_fmt_pct(s['holdout_dyn_success_once'])} | {_fmt_pct(s['holdout_prec_success_once'])} | "
            f"{_fmt_mse(s['holdout_val_mse'])} |"
        )

    # Deltas section
    sA = arm_summaries.get("arm_a_1f")
    sB = arm_summaries.get("arm_b_2f")
    sC = arm_summaries.get("arm_c_2f_static_jepa")
    sD = arm_summaries.get("arm_d_2f_delta_jepa_sadl")
    lines.append("\n### Marginal Gains\n")
    for desc, hi, lo in [
        ("2-Frame vs 1-Frame (`Arm B - Arm A`)", sB, sA),
        ("Static AC-JEPA vs 2-Frame (`Arm C - Arm B`)", sC, sB),
        ("Delta-z + SIGReg + SADL vs Static AC-JEPA (`Arm D - Arm C`)", sD, sC),
        ("Full Upgrade vs 1-Frame Baseline (`Arm D - Arm A`)", sD, sA),
    ]:
        if hi and lo:
            ds = (hi["seen_success_once"] - lo["seen_success_once"]) if (hi["seen_success_once"] is not None and lo["seen_success_once"] is not None) else None
            dh = (hi["holdout_success_once"] - lo["holdout_success_once"]) if (hi["holdout_success_once"] is not None and lo["holdout_success_once"] is not None) else None
            der = (hi["seen_erank"] - lo["seen_erank"]) if (hi["seen_erank"] is not None and lo["seen_erank"] is not None) else None
            ds_s = f"{100*ds:+.1f} pp" if ds is not None else "—"
            dh_s = f"{100*dh:+.1f} pp" if dh is not None else "—"
            der_s = f"{der:+.1f}" if der is not None else "—"
            lines.append(f"- **{desc}**: Seen `{ds_s}` | Holdout Transfer `{dh_s}` | Encoder `erank(H)` `{der_s}`")

    # Per-task closed-loop success table
    lines.append("\n## Per-Task Closed-Loop `success_once` (and Val MSE)\n")
    arm_headers = " | ".join(f"Arm {arm['key']} Succ (MSE)" for arm in arms)
    arm_sep = " | ".join("---:" for _ in arms)
    lines.append(f"| Split | Category | Tag | Env | Expert | {arm_headers} | Gain (D-A) |")
    lines.append(f"| --- | --- | --- | --- | ---: | {arm_sep} | ---: |")

    for split_name, tag_list in [("HOLDOUT", holdout_tasks), ("SEEN", seen_tasks)]:
        for tag in tag_list:
            m = by_tag.get(tag, {})
            cat = TASK_CATEGORY.get(tag, m.get("simulator", "?"))
            env_id = m.get("env_id", "?")
            exp_s = _fmt_pct(m.get("success_once"))
            cells = []
            for arm in arms:
                s = arm_summaries[arm["name"]]
                ev_t = s["per_task_eval"].get(tag)
                succ_v = ev_t["success_once"] if ev_t else None
                mse_v = s["per_task_val"].get(tag)
                cells.append(f"{_fmt_pct(succ_v)} ({_fmt_mse(mse_v)})")
            gain_str = "—"
            if sA and sD:
                evA = sA["per_task_eval"].get(tag)
                evD = sD["per_task_eval"].get(tag)
                if evA and evD:
                    gain_str = f"{100.0 * (evD['success_once'] - evA['success_once']):+.1f} pp"
            lines.append(f"| **{split_name}** | {cat} | `{tag}` | {env_id} | {exp_s} | {' | '.join(cells)} | {gain_str} |")

    md_path = os.path.join(out_dir, "ABLATION_SUMMARY.md")
    json_path = os.path.join(out_dir, "ablation_results.json")
    os.makedirs(out_dir, exist_ok=True)
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(arm_summaries, fh, indent=2, default=str)
    print(f"ABLATION_REPORT_SAVED {md_path} and {json_path}", flush=True)
    return md_path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project-root", default=".")
    p.add_argument("--data-dir", nargs="+", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--gpus", default="0,1,2,3")
    p.add_argument("--arms", default="A,B,C,D", help="Subset of arms to run (e.g. A,B,C,D)")
    p.add_argument("--seen", default="", help="Comma-separated seen task tags (default: 12 diverse tasks)")
    p.add_argument("--holdout", default="", help="Comma-separated held-out task tags (default: 4 dynamic+precision tasks)")
    p.add_argument("--jepa-weight", type=float, default=0.5)
    p.add_argument("--jepa-horizon", type=int, default=2)
    p.add_argument("--sigreg-weight", type=float, default=0.1)
    p.add_argument("--sadl-weight", type=float, default=0.5)
    p.add_argument("--ema-start", type=float, default=0.996)
    p.add_argument("--ema-end", type=float, default=0.9995)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--num-kp", type=int, default=48)
    p.add_argument("--pooled", type=int, default=96)
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--adapt-steps", type=int, default=2000)
    p.add_argument("--adapt-batch", type=int, default=64)
    p.add_argument("--adapt-lr", type=float, default=1e-3)
    p.add_argument("--tasks-per-gpu", type=int, default=12)
    p.add_argument("--frames-per-task", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--val-every", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-seed", type=int, default=2000)
    p.add_argument("--ms-envs", type=int, default=32)
    p.add_argument("--ms-batches", type=int, default=2)
    p.add_argument("--cpu-envs", type=int, default=32)
    p.add_argument("--per-worker", type=int, default=4)
    p.add_argument("--allow-busy", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Print plan and exact commands without touching GPUs")
    p.add_argument("--report-only", action="store_true", help="Only regenerate ABLATION_SUMMARY.md from existing outputs")
    a = p.parse_args()

    gpus = [int(x) for x in a.gpus.split(",") if x.strip()]
    code_dir = os.path.join(a.project_root, "code")
    experts_dir = os.path.join(a.project_root, "experts", "state")
    py_main = os.path.join(a.project_root, ".venv", "bin", "python")

    manifest_path = os.path.join(experts_dir, "manifest.jsonl")
    manifest = [json.loads(l) for l in open(manifest_path, encoding="utf-8") if l.strip()]
    by_tag = {m["tag"]: m for m in manifest}

    seen_tasks = [x.strip() for x in a.seen.split(",") if x.strip()] or list(DEFAULT_SEEN_TASKS)
    holdout_tasks = [x.strip() for x in a.holdout.split(",") if x.strip()] or list(DEFAULT_HOLDOUT_TASKS)
    overlap = set(seen_tasks) & set(holdout_tasks)
    assert not overlap, f"Overlap between seen and holdout tasks: {overlap}"
    all_tags = seen_tasks + holdout_tasks
    unknown = [t for t in all_tags if t not in by_tag]
    assert not unknown, f"Unknown tags not in manifest.jsonl: {unknown}"

    wanted_arms = {x.strip().upper() for x in a.arms.split(",") if x.strip()}
    all_arms = build_arm_specs(a.jepa_weight, a.jepa_horizon, a.sigreg_weight, a.sadl_weight)
    arms = [arm for arm in all_arms if arm["key"] in wanted_arms]
    assert arms, f"No valid arms selected from {a.arms}"

    log_dir = os.path.join(a.out_dir, "logs")
    eval_path = os.path.join(a.out_dir, "eval.jsonl")

    if a.report_only:
        generate_ablation_report(all_arms, seen_tasks, holdout_tasks, by_tag, a.out_dir, eval_path)
        return

    # Check data availability in --data-dir
    available = set()
    for d in a.data_dir:
        if os.path.isdir(d):
            for f in os.listdir(d):
                if f.endswith(".pt"):
                    available.add(f[:-3])
    missing_pts = [t for t in all_tags if t not in available]

    if a.dry_run:
        print(f"[DRY RUN] GPUs={gpus}, seen={len(seen_tasks)}, holdout={len(holdout_tasks)}, missing_pts={len(missing_pts)}")
        if missing_pts:
            print("  Missing .pt files:", missing_pts)
        for arm in arms:
            ckpt = os.path.join(a.out_dir, f"{arm['name']}.pt")
            cmd = build_train_cmd(py_main, code_dir, gpus, a.data_dir, seen_tasks, holdout_tasks, arm, ckpt, a)
            print(f"\n[{arm['title']}]")
            print("  TRAIN:", " ".join(cmd))
            print(f"  EVAL:  {len(all_tags)} tasks on GPUs {gpus} with seed={a.eval_seed} -> {eval_path}")
        return

    if missing_pts:
        raise FileNotFoundError(
            f"Data not ready in {a.data_dir}: missing {len(missing_pts)}/{len(all_tags)} .pt files: {missing_pts}"
        )

    check_gpus_free(gpus, allow_busy=a.allow_busy)
    os.makedirs(log_dir, exist_ok=True)

    for arm in arms:
        name = arm["name"]
        ckpt = os.path.join(a.out_dir, f"{name}.pt")
        print(f"\n==================== {arm['title']} ====================", flush=True)

        # 1. Train joint base + seen tasks, then adapt ONLY ~18K delta on frozen base for holdout tasks
        if os.path.exists(ckpt) and os.path.getsize(ckpt) > 1024:
            print(f"Skipping existing checkpoint: {ckpt}", flush=True)
        else:
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpus)
            env["PYTHONPATH"] = code_dir
            env["OMP_NUM_THREADS"] = "1"
            env["OPENBLAS_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"
            cmd = build_train_cmd(py_main, code_dir, gpus, a.data_dir, seen_tasks, holdout_tasks, arm, ckpt, a)
            t0 = time.time()
            lp = os.path.join(log_dir, f"train_{name}.log")
            print(f"Training {name} on GPUs {gpus} -> {ckpt} (log: {lp})", flush=True)
            rc = run_cmd(cmd, env, lp)
            assert rc == 0, f"Training {name} failed (rc={rc}), see {lp}"
            print(f"Trained {name} in {time.time() - t0:.1f}s", flush=True)

        # 2. Closed-loop evaluation on ALL seen + holdout tasks (unseen eval_seed)
        print(f"Evaluating {name} closed-loop on {len(all_tags)} tasks (seed={a.eval_seed})...", flush=True)
        res = run_eval_wave(
            all_tags, by_tag, gpus, py_main, code_dir, experts_dir, ckpt, eval_path, name,
            a.eval_seed, a.ms_envs, a.ms_batches, a.cpu_envs, a.per_worker, log_dir,
        )
        failed = [(t, msg) for t, rc, msg in res if rc != 0]
        if failed:
            print(f"WARNING {name} had {len(failed)} failed evals: {failed}", flush=True)

    generate_ablation_report(all_arms, seen_tasks, holdout_tasks, by_tag, a.out_dir, eval_path)
    print("ABLATION_4WAY_COMPLETE", a.out_dir, flush=True)


if __name__ == "__main__":
    main()
