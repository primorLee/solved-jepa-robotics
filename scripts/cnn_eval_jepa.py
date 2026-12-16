"""Closed-loop evaluator & DAgger collector for ANY UnifiedCNNJepaPolicy checkpoint (history=1 or history=2,
with or without AC-JEPA/SADL) across BOTH ManiSkill3 and CPU simulators (Meta-World, robosuite,
Gymnasium-Robotics, dm_control).

Features:
  - Episode-scoped FrameHistoryBuffer(prev_stride) reset cleanly at episode start, matching training's exact stride
  - Fork-safe on CPU simulators (spawns VisionVecExt workers BEFORE touching CUDA)
  - Supports --out + --base-data to double as a multi-round DAgger collector in the exact same .pt schema
  - Skips teacher forward passes during pure closed-loop CNN evaluation (--drivers cnn without --out) for speed

Examples:
  # Closed-loop evaluation (ManiSkill3 or CPU sim auto-detected from manifest.jsonl):
  python scripts/cnn_eval_jepa.py --experts-dir experts/state \\
    --tag a1_af_hitball_c2_density4500_radius0p0475_c9 --ckpt runs/ablate/arm_d.pt \\
    --drivers cnn --seed 2000 --eval-out runs/ablate/eval.jsonl --label arm_d

  # DAgger collection appending to Round 0 .pt:
  python scripts/cnn_eval_jepa.py --experts-dir experts/state \\
    --tag a1_af_hitball_c2_density4500_radius0p0475_c9 --ckpt runs/cnn/fit_r0.pt \\
    --drivers cnn --base-data runs/cnn/img_r0/a1_af_hitball_c2_density4500_radius0p0475_c9.pt \\
    --out runs/cnn/img_r1/a1_af_hitball_c2_density4500_radius0p0475_c9.pt --seed 1001
"""

import argparse
import importlib.util
import json
import os
import sys
import time

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("MS_SKIP_ASSET_DOWNLOAD_PROMPT", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def load_forward_module(experts_dir):
    fp = os.path.join(experts_dir, "forward.py")
    spec = importlib.util.spec_from_file_location("state-expert_state_forward", fp)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def resolve_prev_stride(explicit_stride, ck_cfg, task, tag, keep_every):
    if explicit_stride and explicit_stride > 0:
        return int(explicit_stride)
    if ck_cfg and isinstance(ck_cfg.get("prev_stride"), dict):
        ps_map = ck_cfg["prev_stride"]
        if task in ps_map:
            return int(ps_map[task])
        if tag in ps_map:
            return int(ps_map[tag])
    # Exact match with build_episode_index: prev_step = 2 if keep_every == 1 else 1 -> stride = prev_step * keep_every
    return 2 if keep_every <= 2 else int(keep_every)


def _load_base_data(path):
    b = torch.load(path, map_location="cpu", weights_only=False)
    return (
        [b["jpg_buf"]],
        [b["jpg_off"]],
        int(b["jpg_buf"].numel()),
        [b["p"]],
        [b["y"]],
        [b["ep"]],
        [b["drv"]],
        int(b["ep"].max()) + 1,
        int(b["drv"].max()) + 1,
        list(b.get("stats", [])),
    )


def _make_driver_fn(driver_name, model, task, act_dim, no_delta, history, prev_stride):
    from solved_jepa.unified_cnn_jepa import FrameHistoryBuffer

    if driver_name == "expert":
        return lambda im, p, ta: ta, lambda: None

    buf = FrameHistoryBuffer(prev_stride=prev_stride) if history >= 2 else None

    def reset_fn():
        if buf is not None:
            buf.reset()

    def drive_fn(im, p, ta):
        prev_im = buf.step_and_get_prev(im) if buf is not None else None
        return model.act(im, p, None if no_delta else task, act_dim=act_dim, prev_imgs_hwc=prev_im)

    return drive_fn, reset_fn


@torch.no_grad()
def run_batch_ms(env, base_id, T, seed, cams, teacher_policy, drive_fn, reset_fn,
                 record, keep_every=1, reconfigure=True, jpeg_q=85):
    import distill_vision_ppo as dvp
    from solved_jepa.unified_cnn_jepa import pack_jpeg_frames
    from solved_jepa.vision import camera_obs

    u = env.unwrapped
    if reconfigure:
        obs, _ = env.reset(seed=seed, options=dict(reconfigure=True))
    else:
        obs, _ = env.reset(seed=seed)
    n = obs["state"].shape[0]
    dev = obs["state"].device
    if teacher_policy is not None:
        teacher_policy.reset(n)
    reset_fn()

    once = torch.zeros(n, dtype=torch.bool, device=dev)
    s = once
    ims, ps, ys = [], [], []
    for t in range(T):
        im = camera_obs(obs, cams)  # [n, C, H, W, 3] uint8 on GPU
        p = dvp.student_proprio(u, base_id)
        if base_id == "PickCubeWidowXAI-v1" and hasattr(u, "goal_site"):
            p = torch.cat([p, u.goal_site.pose.p.float()], dim=-1)
        ta = None
        if teacher_policy is not None:
            st_np = obs["state"].float().cpu().numpy()
            ta_np = teacher_policy(st_np)
            ta = torch.from_numpy(np.asarray(ta_np, dtype=np.float32)).to(dev).clamp(-1.0, 1.0)
        a = drive_fn(im, p, ta)
        if record and (t % keep_every == 0):
            ims.append(im.cpu())
            ps.append(p.cpu())
            ys.append(ta.cpu())
        obs, _, _, _, info = env.step(a)
        s = info["success"].bool()
        once |= s

    stats = dict(
        success_once=once.float().mean().item(),
        success_at_end=s.float().mean().item(),
        success_once_first10=once[:10].float().mean().item(),
        success_at_end_first10=s[:10].float().mean().item(),
        n=int(n),
    )
    if not record:
        return None, stats
    im_all = torch.stack(ims, 1).flatten(0, 1)
    p_all = torch.stack(ps, 1).flatten(0, 1)
    y_all = torch.stack(ys, 1).flatten(0, 1)
    jbuf, joff = pack_jpeg_frames(im_all, quality=jpeg_q)
    return (jbuf, joff, p_all, y_all), stats


@torch.no_grad()
def run_batch_cpu(vec, T, dev, teacher_policy, lo, hi, drive_fn, reset_fn,
                  record, keep_every=1, jpeg_q=85):
    from solved_jepa.unified_cnn_jepa import pack_jpeg_frames

    state, im, pr = vec.reset()
    n = vec.n
    if teacher_policy is not None:
        teacher_policy.reset(n)
    reset_fn()

    once = np.zeros(n, bool)
    s = once
    ims, ps, ys = [], [], []
    for t in range(T):
        ta_np, ta = None, None
        if teacher_policy is not None:
            ta_np = np.clip(np.asarray(teacher_policy(state), dtype=np.float32), -1.0, 1.0)
            ta = torch.from_numpy(ta_np).to(dev)
        imt = torch.as_tensor(im, device=dev)
        p = torch.as_tensor(pr, device=dev)
        a = drive_fn(imt, p, ta)
        if record and (t % keep_every == 0):
            ims.append(torch.from_numpy(im.copy()))
            ps.append(torch.from_numpy(pr.copy()))
            ys.append(torch.from_numpy(ta_np.copy()))
        a_np = a.float().cpu().numpy()
        state, im, pr, _, _, succ = vec.step(lo + (a_np + 1.0) * 0.5 * (hi - lo))
        once |= succ
        s = succ

    stats = dict(
        success_once=float(once.mean()),
        success_at_end=float(s.mean()),
        success_once_first10=float(once[:10].mean()),
        success_at_end_first10=float(s[:10].mean()),
        n=int(n),
    )
    if not record:
        return None, stats
    im_all = torch.stack(ims, 1).flatten(0, 1)
    p_all = torch.stack(ps, 1).flatten(0, 1)
    y_all = torch.stack(ys, 1).flatten(0, 1)
    jbuf, joff = pack_jpeg_frames(im_all, quality=jpeg_q)
    return (jbuf, joff, p_all, y_all), stats


def _pick_cams_safe(u):
    import distill_vision_ppo as dvp

    cams = dvp.pick_cams(u)
    if cams:
        return cams
    names = sorted(u._sensors.keys())
    if not names:
        raise RuntimeError(f"No camera sensors found on {type(u).__name__}")
    return names[:3]


def _append_eval_jsonl(eval_out, st):
    if not eval_out:
        return
    os.makedirs(os.path.dirname(os.path.abspath(eval_out)), exist_ok=True)
    with open(eval_out, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(st) + "\n")


def run_maniskill(a, m, task, drivers, need_teacher, manifest_path):
    import distill_vision_ppo as dvp
    from solved_jepa.unified_cnn_jepa import load_unified_cnn_jepa

    t0 = time.time()
    teacher_policy = None
    if need_teacher:
        fwd = load_forward_module(a.experts_dir)
        sf_path = os.path.join(a.experts_dir, m["file"])
        params, _ = fwd.load_expert(sf_path, manifest_path, a.tag)
        teacher_policy = fwd.ExpertPolicy(params, m["network"])

    c = dict(m["args"])
    torch.manual_seed(a.seed)
    env, T = dvp.make_env(c, a.n_envs, a.img)
    u = env.unwrapped
    dev = u.device
    cams = _pick_cams_safe(u)
    base_id = c["env_id"]
    reconfigure = (base_id != "DrawTriangle-v1")
    keep_every = a.keep_every if a.keep_every > 0 else (1 if T <= 150 else 2)

    obs, _ = env.reset(seed=a.seed)
    obs_dim, act_dim = int(obs["state"].shape[-1]), int(env.action_space.shape[-1])
    assert obs_dim == int(m["obs_dim"]) and act_dim == int(m["act_dim"]), (
        f"dim mismatch for {a.tag}: env {obs_dim}/{act_dim}, manifest {m['obs_dim']}/{m['act_dim']}"
    )

    model, ck_cfg, history = None, None, 1
    if "cnn" in drivers:
        assert a.ckpt, "--ckpt is required when driver includes 'cnn'"
        model, lib_tasks, ck_cfg = load_unified_cnn_jepa(a.ckpt, dev)
        assert a.no_delta or task in lib_tasks, f"{task} is not in {a.ckpt}"
        history = model.history
    prev_stride = resolve_prev_stride(a.prev_stride, ck_cfg, task, a.tag, keep_every)

    B_, O_, P_, Y_, E_, D_, stats = [], [], [], [], [], [], []
    buf_cursor, ep0, drv0 = 0, 0, 0
    if a.base_data:
        B_, O_, buf_cursor, P_, Y_, E_, D_, ep0, drv0, stats = _load_base_data(a.base_data)

    for k, d in enumerate(drivers):
        drive_fn, reset_fn = _make_driver_fn(d, model, task, act_dim, a.no_delta, history, prev_stride)
        once_all, end_all = [], []
        first10_once, first10_end = 0.0, 0.0
        for bi in range(a.batches):
            frames, st_b = run_batch_ms(
                env, base_id, T, a.seed * 1000 + k * 100 + bi, cams, teacher_policy,
                drive_fn, reset_fn, a.out is not None,
                keep_every=keep_every, reconfigure=reconfigure, jpeg_q=a.jpeg_q,
            )
            if bi == 0:
                first10_once = st_b["success_once_first10"]
                first10_end = st_b["success_at_end_first10"]
            once_all.append(st_b["success_once"])
            end_all.append(st_b["success_at_end"])
            if frames is not None:
                jbuf, joff, pp, y = frames
                joff[:, :, 0] += buf_cursor
                buf_cursor += jbuf.numel()
                B_.append(jbuf); O_.append(joff); P_.append(pp); Y_.append(y)
                n = a.n_envs
                t_kept = len(pp) // n
                E_.append(ep0 + torch.arange(n).repeat_interleave(t_kept))
                D_.append(torch.full((len(pp),), drv0 + k, dtype=torch.int64))
                ep0 += n
        st = dict(
            success_once=float(np.mean(once_all)),
            success_at_end=float(np.mean(end_all)),
            success_once_first10=float(first10_once),
            success_at_end_first10=float(first10_end),
            n=int(a.n_envs * a.batches),
            driver=d, task=task, tag=a.tag, simulator="ManiSkill3", env_id=base_id,
            manifest_success_once=m.get("success_once"),
            seed=a.seed * 1000 + k * 100, label=a.label,
            ckpt=a.ckpt if d == "cnn" else None,
            history=history if d == "cnn" else None,
            prev_stride=prev_stride if d == "cnn" else None,
            jepa_mode=(ck_cfg.get("jepa_mode") if (d == "cnn" and ck_cfg) else None),
            no_delta=a.no_delta if d == "cnn" else None,
            steps=T,
        )
        stats.append(st)
        print("CNN_JEPA_BATCH", json.dumps(st), flush=True)
        _append_eval_jsonl(a.eval_out, st)

    if a.out:
        jpg_buf = torch.cat(B_)
        out_d = dict(
            jpg_buf=jpg_buf, jpg_off=torch.cat(O_),
            p=torch.cat(P_).float(), y=torch.cat(Y_).float(),
            ep=torch.cat(E_).long(), drv=torch.cat(D_),
            task=task, tag=a.tag, simulator="ManiSkill3", env_id=base_id,
            cams=cams, n_cams=len(cams), img=a.img, jpeg_q=a.jpeg_q,
            episode_len=T, keep_every=keep_every, act_dim=act_dim, teacher=f"{m['file']}:{a.tag}",
            stats=stats,
        )
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        torch.save(out_d, a.out + ".tmp")
        os.replace(a.out + ".tmp", a.out)
        mb = jpg_buf.numel() / (1024 * 1024)
        print(
            f"CNN_JEPA_SAVED {a.out}: {len(out_d['p'])} frames, {len(cams)} cams, {mb:.1f} MB jpeg, "
            f"proprio {out_d['p'].shape[1]}, action {act_dim}, {time.time() - t0:.1f}s",
            flush=True,
        )
    print("CNN_JEPA_EVAL_DONE", task, flush=True)
    sys.stdout.flush()
    os._exit(0)


def run_cpu_sim(a, m, task, drivers, need_teacher, manifest_path):
    t0 = time.time()
    c = dict(m["args"])
    bm = c["bm"]
    assert bm in ("metaworld", "robosuite", "gymrobotics", "dmc"), f"Unsupported bm={bm} for {a.tag}"

    keep_every = a.keep_every
    if keep_every <= 0:
        keep_every = 3 if bm == "metaworld" else (2 if bm == "dmc" else 1)

    np.random.seed(a.seed)
    from solved_jepa.cpu_vision_envs_ext import DEFAULT_CAMS, VisionVecExt

    cams = [x for x in a.cams.split(",") if x] or list(DEFAULT_CAMS[bm])
    # CRITICAL: Fork workers BEFORE anything touches CUDA!
    vec = VisionVecExt(
        (bm, c["task"], c["robot"], c["horizon"], c["controller"]),
        a.n_envs, img=a.img, cams=tuple(cams), per_worker=a.per_worker,
    )
    if bm == "metaworld":
        vec.skip((a.seed // 1000) * 500 + (a.seed % 1000) * 10)
    elif a.seed > 0:
        vec.skip(a.seed % 17)
    T = int(vec.horizon)
    cams = list(vec.cams)

    teacher_policy = None
    if need_teacher:
        fwd = load_forward_module(a.experts_dir)
        sf_path = os.path.join(a.experts_dir, m["file"])
        params, _ = fwd.load_expert(sf_path, manifest_path, a.tag)
        teacher_policy = fwd.ExpertPolicy(params, m["network"])

    from solved_jepa.unified_cnn_jepa import load_unified_cnn_jepa

    dev = torch.device(a.device if a.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    obs_dim, act_dim = int(m["obs_dim"]), int(m["act_dim"])
    assert vec.obs_dim == obs_dim, f"state size mismatch for {a.tag}: env {vec.obs_dim}, manifest {obs_dim}"
    lo = np.asarray(m["act_low"], np.float32) if m.get("act_low") else np.asarray(vec.action_low, np.float32)
    hi = np.asarray(m["act_high"], np.float32) if m.get("act_high") else np.asarray(vec.action_high, np.float32)

    model, ck_cfg, history = None, None, 1
    if "cnn" in drivers:
        assert a.ckpt, "--ckpt is required when driver includes 'cnn'"
        model, lib_tasks, ck_cfg = load_unified_cnn_jepa(a.ckpt, dev)
        assert a.no_delta or task in lib_tasks, f"{task} is not in {a.ckpt}"
        history = model.history
    prev_stride = resolve_prev_stride(a.prev_stride, ck_cfg, task, a.tag, keep_every)

    B_, O_, P_, Y_, E_, D_, stats = [], [], [], [], [], [], []
    buf_cursor, ep0, drv0 = 0, 0, 0
    if a.base_data:
        B_, O_, buf_cursor, P_, Y_, E_, D_, ep0, drv0, stats = _load_base_data(a.base_data)

    for k, d in enumerate(drivers):
        drive_fn, reset_fn = _make_driver_fn(d, model, task, act_dim, a.no_delta, history, prev_stride)
        frames, st = run_batch_cpu(
            vec, T, dev, teacher_policy, lo, hi, drive_fn, reset_fn,
            a.out is not None, keep_every=keep_every, jpeg_q=a.jpeg_q,
        )
        st.update(
            driver=d, task=task, tag=a.tag, simulator=m["simulator"], env_id=m["env_id"],
            manifest_success_once=m.get("success_once"),
            seed=a.seed * 1000 + k, label=a.label,
            ckpt=a.ckpt if d == "cnn" else None,
            history=history if d == "cnn" else None,
            prev_stride=prev_stride if d == "cnn" else None,
            jepa_mode=(ck_cfg.get("jepa_mode") if (d == "cnn" and ck_cfg) else None),
            no_delta=a.no_delta if d == "cnn" else None,
            steps=T,
        )
        stats.append(st)
        print("CNN_JEPA_BATCH", json.dumps(st), flush=True)
        _append_eval_jsonl(a.eval_out, st)
        if frames is not None:
            jbuf, joff, pp, y = frames
            joff[:, :, 0] += buf_cursor
            buf_cursor += jbuf.numel()
            B_.append(jbuf); O_.append(joff); P_.append(pp); Y_.append(y)
            n = a.n_envs
            E_.append(ep0 + torch.arange(n).repeat_interleave(len(pp) // n))
            D_.append(torch.full((len(pp),), drv0 + k, dtype=torch.int64))
            ep0 += n

    if a.out:
        jpg_buf = torch.cat(B_)
        out_d = dict(
            jpg_buf=jpg_buf, jpg_off=torch.cat(O_),
            p=torch.cat(P_).float(), y=torch.cat(Y_).float(),
            ep=torch.cat(E_).long(), drv=torch.cat(D_),
            task=task, tag=a.tag, simulator=m["simulator"], env_id=m["env_id"], bm=bm,
            cams=cams, n_cams=len(cams), img=a.img, jpeg_q=a.jpeg_q,
            episode_len=T, keep_every=keep_every, act_dim=act_dim, teacher=f"{m['file']}:{a.tag}",
            stats=stats,
        )
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        torch.save(out_d, a.out + ".tmp")
        os.replace(a.out + ".tmp", a.out)
        mb = jpg_buf.numel() / (1024 * 1024)
        print(
            f"CNN_JEPA_SAVED {a.out}: {len(out_d['p'])} frames, {len(cams)} cams, {mb:.1f} MB jpeg, "
            f"proprio {out_d['p'].shape[1]}, action {act_dim}, {time.time() - t0:.1f}s",
            flush=True,
        )
    print("CNN_JEPA_EVAL_DONE", task, flush=True)
    vec.close()
    sys.stdout.flush()
    os._exit(0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--experts-dir", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--task", default=None)
    p.add_argument("--out", default=None, help="Optional output .pt path (enables DAgger/data recording)")
    p.add_argument("--base-data", default=None, help="Optional previous .pt to append to (DAgger)")
    p.add_argument("--drivers", default="cnn", help="Comma list: cnn / expert")
    p.add_argument("--ckpt", default=None, help="UnifiedCNNJepaPolicy checkpoint for driver=cnn")
    p.add_argument("--no-delta", action="store_true")
    p.add_argument("--cams", default="", help="Optional camera override for CPU sims")
    p.add_argument("--n-envs", type=int, default=32)
    p.add_argument("--batches", type=int, default=2, help="Number of ManiSkill3 eval/collect batches")
    p.add_argument("--per-worker", type=int, default=4, help="Envs per worker for CPU sims")
    p.add_argument("--img", type=int, default=128)
    p.add_argument("--jpeg-q", type=int, default=85)
    p.add_argument("--keep-every", type=int, default=0, help="0 = auto")
    p.add_argument("--prev-stride", type=int, default=0, help="0 = auto from checkpoint config or keep_every")
    p.add_argument("--seed", type=int, default=2000)
    p.add_argument("--eval-out", default=None)
    p.add_argument("--label", default="")
    p.add_argument("--device", default=None)
    a = p.parse_args()

    task = a.task or a.tag
    drivers = [d.strip() for d in a.drivers.split(",") if d.strip()]
    need_teacher = (a.out is not None) or ("expert" in drivers)

    manifest_path = os.path.join(a.experts_dir, "manifest.jsonl")
    m = next(
        (json.loads(l) for l in open(manifest_path, encoding="utf-8") if l.strip() and json.loads(l)["tag"] == a.tag),
        None,
    )
    if m is None:
        raise KeyError(f"Tag '{a.tag}' not found in {manifest_path}")

    if m["simulator"] == "ManiSkill3":
        run_maniskill(a, m, task, drivers, need_teacher, manifest_path)
    elif m["simulator"] in ("Meta-World", "robosuite", "Gymnasium-Robotics", "dm_control"):
        run_cpu_sim(a, m, task, drivers, need_teacher, manifest_path)
    else:
        raise ValueError(f"Unsupported simulator '{m['simulator']}' for cnn_eval_jepa.py (tag={a.tag})")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        os._exit(1)
