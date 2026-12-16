<p align="center">
  <img src="assets/logo.png" height="86" alt="solved-jepa-robotics">
</p>

<h2 align="center">solved-jepa-robotics: One 7.87M No-DINO CNN Across 6 Physics Simulators</h2>

<p align="center">
  <a href="https://primorlee.github.io/solved-jepa-robotics/"><b>Project Page</b></a> ·
  <a href="https://primorlee.github.io/solved-jepa-robotics/#video"><b>Robotic-Arm Rollouts</b></a> ·
  <a href="https://primorlee.github.io/solved-jepa-robotics/#benchmarks"><b>Interactive Benchmarks</b></a> ·
  <a href="results/benchmarks.md"><b>Full 92-Task Tables</b></a>
</p>

<p align="center">
  <img src="assets/teaser.jpg" width="100%" alt="solved-jepa-robotics: one 7.87M No-DINO CNN controlling robotic arms across 6 physics simulators">
</p>

**solved-jepa-robotics** is a standalone open-source study testing how far a single tiny scratch-trained CNN can go in closed-loop multi-simulator robotic control when paired with **Solved-JEPA** representation primitives (**Tangent-Bundle $\Delta z$ AC-JEPA + SIGReg + SADL**) — with **zero** DINOv2, **zero** CLIP/VLM, and **zero** inference overhead. Distilling heterogeneous state-based RL policies into **one unified 7.87M-parameter (`31.1 MB`) 2-frame CNN** (`0.78M` shared vision encoder + `0.75M` shared MLP base + `35.8K` low-rank task delta per task), our single visual policy reaches **74.7% closed-loop success across 92 official benchmark tasks** spanning 6 simulators (**94.0%** on Meta-World 41 tasks, **87.5%** on robosuite, **65.8%** on dm_control, **60.7%** on Isaac Lab including **100%** AutoMate Assembly & **95.3%** Forge NutThread, and **47.0%** on ManiSkill3), while maintaining encoder effective rank at **`erank(H) = 149–163`** across DAgger rounds.

## Release status

- [x] Interactive project page & smooth 3×3 robotic-arm closed-loop rollout video ([Project Page](https://primorlee.github.io/solved-jepa-robotics/))
- [x] Standalone 2-frame Arm D CNN + $\Delta z$ AC-JEPA / SIGReg / SADL 4-GPU DDP training & evaluation code (`solved_jepa/`, `scripts/`)
- [x] Complete 92-task official closed-loop benchmark tables & structured JSON ([`results/benchmarks.md`](results/benchmarks.md), [`results/eval_official.json`](results/eval_official.json))
- [x] Balanced-mixing v3 training upgrades (`--huber-beta`, `--task-loss-cap`, `--sim-balance-alpha`, `--proprio-drop-sims`)
- [ ] Pretrained 7.87M visual policy checkpoint release (uploading upon v3 completion)

## Closed-loop benchmark results (v2 DAgger R1)

<p align="center">
  <img src="assets/benchmark_overview.svg" width="100%" alt="solved-jepa-robotics 6-simulator closed-loop success bar chart">
</p>

All numbers report **closed-loop `success_once`** across **92 official public benchmark tasks** from **one single 7.87M No-DINO checkpoint** (`128×128` RGB pixels, zero privileged object state):

| Simulator | Tasks | State Teacher | v1 R0 | v2 R0 (BC) | **v2 DAgger R1** | Gain (v1→v2 R1) | ≥ 90% | ≥ 80% | 100% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Gymnasium-Robotics** | 1 | 100.0% | 98.4% | 100.0% | **100.0%** | +1.6pp | 1 | 1 | 1 |
| **Meta-World** | 41 | 97.2% | 68.9% | 92.5% | **94.0%** | +25.1pp | 33 | 39 | 19 |
| **robosuite** | 2 | 100.0% | 50.0% | 62.5% | **87.5%** | +37.5pp | 1 | 1 | 1 |
| **dm_control** | 14 | 97.1% | 8.3% | 48.4% | **65.8%** | +57.6pp | 6 | 8 | 5 |
| **Isaac Lab** | 16 | 95.5% | 22.4% | 48.6% | **60.7%** | +38.4pp | 3 | 7 | 2 |
| **ManiSkill3** | 18 | 97.8% | 18.9% | 36.0% | **47.0%** | +28.1pp | 5 | 5 | 0 |
| **Official 6-Simulator Total** | **92** | **97.1%** | **42.0%** | **66.5%** | **74.7%** | **+32.7pp** | **49 (53%)** | **61 (66%)** | **28** |

> Browse all 92 official tasks interactively on the [Project Page](https://primorlee.github.io/solved-jepa-robotics/#benchmarks) or view the full Markdown tables in [`results/benchmarks.md`](results/benchmarks.md).

### Selected robotic-arm & control highlights (one shared 7.87M checkpoint)

| Simulator | Official Environment | v2 R0 (BC) | **v2 DAgger R1** | Gain |
|---|---|---:|---:|---:|
| Isaac Lab | `Isaac-AutoMate-Assembly-Direct-v0` | 98.4% | **100.0%** | +1.6pp |
| Isaac Lab | `Isaac-Open-Drawer-OpenArm-v0` | 84.4% | **100.0%** | +15.6pp |
| Isaac Lab | `Isaac-Forge-NutThread-Direct-v0` | 60.9% | **95.3%** | +34.4pp |
| Isaac Lab | `Isaac-Forge-GearMesh-Direct-v0` | 65.6% | **89.1%** | +23.4pp |
| Isaac Lab | `Isaac-Franka-Cabinet-Direct-v0` | 65.6% | **89.1%** | +23.4pp |
| robosuite | `Lift (UR5e)` | 25.0% | **100.0%** | +75.0pp |
| ManiSkill3 | `PullCube-v1` / `PushCube-v1` / `PickCubeWidowXAI-v1` | 99.2 / 96.9 / 93.8% | **99.2 / 98.4 / 97.7%** | +1.8pp avg |
| Meta-World | 41-task suite (`39/41 ≥ 80%`, `19` tasks at `100%`) | 92.5% | **94.0%** | +1.5pp |
| dm_control | `cartpole:swingup` / `cheetah:run` / `ball_in_cup:catch` | 0.0 / 93.8 / 37.5% | **100.0 / 100.0 / 96.9%** | +55.2pp avg |

## Method in brief

<p align="center">
  <img src="assets/architecture.svg" width="100%" alt="solved-jepa-robotics 2-Frame CNN and Training-Only Solved-JEPA Architecture">
</p>

1. **Compact 2-Frame Visual Backbone (`0.783M`)**: Stacks `(t − stride, t)` RGB frames (`128×128`, up to 3 camera slots) through a shared 4-layer Conv + GroupNorm + ReLU + **Per-Task Visual FiLM** + 48-keypoint `SpatialSoftmax` encoder.
2. **Low-Rank Multi-Task Policy Head (`solved_jepa/lowrank.py`)**: One shared 3×512 MLP base + shared down-projections `B` (`0.75M`) + compact per-task up-projections `A_l` & biases (`35.8K`/task at `rank=32`, or `18K`/task at `rank=16`), trained with per-task unit-variance action & proprio normalization.
3. **Training-Only Solved-JEPA Auxiliary Objectives (`0.637M`, discarded at export)**:
   - **Tangent-Bundle $\Delta z$ AC-JEPA**: Predicts `sg(Z_{t+k}^{ema} − Z_t^{ema})` from `(Z_t, p_t, a_t)` to cancel static backgrounds and focus features on action-driven dynamics.
   - **SIGReg + SADL**: Enforces isotropic projector demand and guards per-active-camera encoder effective rank (`erank(H) = 149–163`), paired with shock-free `.aux.pt` DAgger warm-start and DrQ-off sub-pixel cooldown.

## Repository layout

| Component | Files |
|---|---|
| Unified 2-frame Arm D policy & Solved-JEPA (`Δz` AC-JEPA / SIGReg / SADL) | `solved_jepa/unified_cnn_jepa.py`, `solved_jepa/unified_cnn.py` |
| Shared-base low-rank MLP & 4-layer SpatialSoftmax visual encoder | `solved_jepa/lowrank.py`, `solved_jepa/vision.py`, `solved_jepa/writer.py` |
| 4-GPU DDP trainer (`/dev/shm` raw cache, Huber+cap, balanced deck, anti-copycat) | `scripts/train_cnn_jepa_ddp.py`, `scripts/train_cnn_ddp.py` |
| Controlled 4-arm ablation & closed-loop evaluation | `scripts/ablate_cnn_jepa.py`, `scripts/cnn_eval_jepa.py` |
| Official 92-task closed-loop benchmark tables & JSON | `results/benchmarks.md`, `results/eval_official.json` |

## Quick Start

```bash
pip install -r requirements.txt

# Train unified 2-frame Arm D policy (4× GPU DDP, ~5,300 frames/s on 4×RTX 4090)
torchrun --standalone --nproc_per_node=4 scripts/train_cnn_jepa_ddp.py \
  --data-dir runs/rgb_dataset \
  --history 2 --jepa-mode delta --jepa-weight 0.02 --jepa-horizon 2 \
  --sigreg-weight 0.02 --sadl-weight 0.2 \
  --hidden 512 --rank 32 --num-kp 48 --pooled 96 \
  --steps 35000 --auto-stop-bc --min-steps 18000 --cooldown-steps 3000 \
  --tasks-per-gpu 45 --frames-per-task 8 --lr 4.5e-4 --raw-cache-gb 150.0 \
  --drq-pad 1 --expert-sample-ratio 0.5 \
  --huber-beta 1.0 --task-loss-cap 1.0 --sim-balance-alpha 0.5 \
  --out runs/solved_jepa_armD.pt

# Controlled 4-arm ablation (Arm A 1f BC vs Arm B 2f BC vs Arm C Static JEPA vs Arm D Solved-JEPA)
python scripts/ablate_cnn_jepa.py \
  --data-dir runs/rgb_dataset --out-dir runs/ablate_jepa --gpus 0,1,2,3
```

## Citation

```bibtex
@misc{li2026solvedjeparobotics,
  title  = {solved-jepa-robotics: One 7.87M No-DINO CNN Across 6 Physics Simulators},
  author = {Li, Wenzhen},
  year   = {2026},
  url    = {https://github.com/primorLee/solved-jepa-robotics}
}
```

## License

Released under the [Apache License 2.0](LICENSE). Representation primitives are inspired by `open_solved_jepa`, `SIGReg` / `VICReg`, and `zju3dv/SADL`.
