<p align="center">
  <img src="assets/logo.png" height="86" alt="solved-jepa-robotics">
</p>

<h2 align="center">solved-jepa-robotics: One 7.87M End-to-End CNN Across 6 Physics Simulators</h2>

<p align="center">
  <a href="https://primorlee.github.io/solved-jepa-robotics/"><b>Project Page</b></a> ·
  <a href="https://primorlee.github.io/solved-jepa-robotics/#video"><b>Robotic-Arm Rollouts</b></a> ·
  <a href="https://primorlee.github.io/solved-jepa-robotics/#benchmarks"><b>Interactive Benchmarks</b></a> ·
  <a href="results/benchmarks.md"><b>Full 92-Task Tables</b></a>
</p>

<p align="center">
  <img src="assets/teaser.jpg" width="100%" alt="solved-jepa-robotics: one 7.87M scratch-trained 2-frame CNN controlling robotic arms across 6 physics simulators">
</p>

**One 7.87M scratch-trained 2-frame CNN (`31.1 MB`) controls robotic arms across 6 heterogeneous physics simulators directly from raw `128×128` RGB — with zero inference overhead from Solved-JEPA representation training.**

Built on **Solved-JEPA** representation primitives (**Tangent-Bundle $\Delta z$ AC-JEPA + SIGReg + SADL**) attached strictly during training and stripped at export, a single unified visual policy (`0.78M` shared 4-layer CNN + `0.75M` shared MLP base + `35.8K` low-rank delta per task) achieves **74.7% closed-loop success across 92 official benchmark tasks** (`61/92 ≥ 80%`, `49/92 ≥ 90%`, **28 tasks at 100%**): **100.0%** on Gymnasium-Robotics, **94.0%** on Meta-World (41 tasks), **87.5%** on robosuite (`100.0%` Lift-UR5e), **65.8%** on dm_control, **60.7%** on Isaac Lab (`100.0%` AutoMate Assembly & Open-Drawer-OpenArm, `95.3%` Forge NutThread), and up to **99.2% / 98.4% / 97.7%** on ManiSkill3 (`PullCube` / `PushCube` / `PickCubeWidowX`), while holding visual encoder effective rank at **`erank(H) = 149–163`** across DAgger rounds.

## Highlights

- **Single 31.1 MB End-to-End Visual Policy**: One `0.78M` 4-layer GroupNorm CNN trained from scratch with 2-frame `(t − stride, t)` stacking and per-task FiLM drives Franka, OpenArm, Sawyer, Panda, WidowX, UR5e, Kinova3, Fetch, and dm_control embodiments from `128×128` RGB pixels.
- **Training-Only Solved-JEPA (`0` Inference Overhead)**: Tangent-Bundle $\Delta z$ AC-JEPA cancels static backgrounds by predicting latent action transitions, while SIGReg and SADL keep encoder rank high (`erank(H) = 149–163`). All `0.64M` auxiliary parameters are discarded at export.
- **High-Throughput Multi-GPU Training**: Packed multi-task low-rank deltas, shared `/dev/shm` raw uint8 RGB caching, scaled Huber loss with per-task gradient capping, simulator-balanced deck sampling, and DrQ-off sub-pixel cooldown sustain `> 5,100 frames/s` on 4 GPUs.

## Closed-Loop Benchmark Results

<p align="center">
  <img src="assets/benchmark_overview.svg" width="100%" alt="solved-jepa-robotics 6-simulator closed-loop success bar chart">
</p>

All metrics report **closed-loop `success_once`** across **92 official public benchmark environments** executed by **one unified 7.87M visual CNN checkpoint** from raw `128×128` RGB pixels:

| Simulator | Tasks | State Teacher | Baseline CNN | Solved-JEPA BC | **Solved-JEPA DAgger** | Gain vs Baseline | ≥ 90% | ≥ 80% | 100% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Gymnasium-Robotics** | 1 | 100.0% | 98.4% | 100.0% | **100.0%** | +1.6pp | 1 | 1 | 1 |
| **Meta-World** | 41 | 97.2% | 68.9% | 92.5% | **94.0%** | +25.1pp | 33 | 39 | 19 |
| **robosuite** | 2 | 100.0% | 50.0% | 62.5% | **87.5%** | +37.5pp | 1 | 1 | 1 |
| **dm_control** | 14 | 97.1% | 8.3% | 48.4% | **65.8%** | +57.6pp | 6 | 8 | 5 |
| **Isaac Lab** | 16 | 95.5% | 22.4% | 48.6% | **60.7%** | +38.4pp | 3 | 7 | 2 |
| **ManiSkill3** | 18 | 97.8% | 18.9% | 36.0% | **47.0%** | +28.1pp | 5 | 5 | 0 |
| **Official 6-Simulator Total** | **92** | **97.1%** | **42.0%** | **66.5%** | **74.7%** | **+32.7pp** | **49 (53%)** | **61 (66%)** | **28** |

> Explore all 92 official tasks interactively on the [Project Page](https://primorlee.github.io/solved-jepa-robotics/#benchmarks) or view complete per-environment tables in [`results/benchmarks.md`](results/benchmarks.md).

### Flagship Robotic-Arm & Control Results

| Simulator | Official Environment | Solved-JEPA BC | **Solved-JEPA DAgger** | Gain |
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

## Architecture

<p align="center">
  <img src="assets/architecture.svg" width="100%" alt="solved-jepa-robotics 2-Frame CNN and Training-Only Solved-JEPA Architecture">
</p>

1. **2-Frame Shared CNN + Visual FiLM (`0.783M`)**: Stacks `(t − stride, t)` RGB frames (`128×128`, up to 3 camera slots) through a 4-layer Conv + GroupNorm + ReLU + per-task FiLM + 48-keypoint `SpatialSoftmax` encoder.
2. **Low-Rank Multi-Task Policy Head (`solved_jepa/lowrank.py`)**: Shares a 3×512 MLP base and down-projections `B` (`0.75M`) across all tasks, specializing each task with compact up-projections `A_l` and bias deltas `b_l` (`35.8K`/task at `rank=32`, or `18K`/task at `rank=16`) under per-task unit-variance action and proprio normalization.
3. **Training-Only Solved-JEPA Objectives (`0.637M`, stripped at export)**:
   - **Tangent-Bundle $\Delta z$ AC-JEPA**: Predicts `sg(Z_{t+k}^{ema} − Z_t^{ema})` from `(Z_t, p_t, a_t)` to cancel static camera backgrounds and concentrate representation capacity on action-driven dynamics.
   - **SIGReg + SADL**: Enforces isotropic projector demand and guards per-camera encoder rank (`erank(H) = 149–163`), paired with shock-free `.aux.pt` warm-starting and DrQ-off sub-pixel cooldown.

## Repository Structure

```text
solved-jepa-robotics/
├── solved_jepa/
│   ├── unified_cnn_jepa.py   # 2-frame CNN + FiLM + Δz AC-JEPA / SIGReg / SADL policy
│   ├── unified_cnn.py        # 1-frame baseline policy & contiguous JPEG buffer codec
│   ├── lowrank.py            # Shared-base LowRankMLP policy head
│   ├── vision.py             # SpatialSoftmax, ConvEncoder, DrQ random_shift
│   └── writer.py             # Vectorized DeltaLayout & batched multi-task forward
├── scripts/
│   ├── train_cnn_jepa_ddp.py # Multi-GPU DDP trainer (/dev/shm raw cache, Huber+cap, balanced sampling)
│   ├── train_cnn_ddp.py      # 1-frame CNN baseline DDP trainer
│   ├── eval_policy.py        # Checkpoint inspector, offline MSE/erank evaluator & ClosedLoopRunner
│   └── ablate_cnn_jepa.py    # Controlled 4-arm ablation driver
├── tests/
│   └── test_smoke.py         # Synthetic end-to-end forward, loss & inference smoke test
├── results/
│   ├── benchmarks.md         # Full 92-task official closed-loop benchmark tables
│   └── eval_official.json    # Structured per-task evaluation results
└── assets/                   # Logo, teaser, architecture & benchmark charts
```

## Quick Start

```bash
pip install -e .

# Verify installation with synthetic forward, Solved-JEPA loss & inference smoke test
python tests/test_smoke.py

# Train unified 2-frame Solved-JEPA policy (4× GPU DDP)
torchrun --standalone --nproc_per_node=4 scripts/train_cnn_jepa_ddp.py \
  --data-dir runs/rgb_dataset \
  --history 2 --jepa-mode delta --jepa-weight 0.02 --jepa-horizon 2 \
  --sigreg-weight 0.02 --sadl-weight 0.2 \
  --hidden 512 --rank 32 --num-kp 48 --pooled 96 \
  --steps 35000 --auto-stop-bc --min-steps 18000 --cooldown-steps 3000 \
  --tasks-per-gpu 45 --frames-per-task 8 --lr 4.5e-4 --raw-cache-gb 150.0 \
  --drq-pad 1 --expert-sample-ratio 0.5 \
  --huber-beta 1.0 --task-loss-cap 1.0 --sim-balance-alpha 0.5 \
  --out runs/solved_jepa.pt

# Inspect checkpoint and evaluate offline validation MSE & encoder effective rank
python scripts/eval_policy.py --ckpt runs/solved_jepa.pt --data-dir runs/rgb_dataset

# Run controlled 4-arm ablation (1f BC vs 2f BC vs Static AC-JEPA vs Solved-JEPA)
python scripts/ablate_cnn_jepa.py --data-dir runs/rgb_dataset --out-dir runs/ablation_4way --gpus 0,1,2,3
```

## Release Checklist

- [x] Interactive project page & zero-twitch 3×3 robotic-arm closed-loop rollout video ([Project Page](https://primorlee.github.io/solved-jepa-robotics/))
- [x] Standalone 2-frame CNN + $\Delta z$ AC-JEPA / SIGReg / SADL training, ablation & evaluation codebase
- [x] Complete 92-task official closed-loop benchmark tables & structured JSON
- [ ] Pretrained 7.87M unified visual policy checkpoint & inference notebook

## Citation

```bibtex
@misc{li2026solvedjeparobotics,
  title  = {solved-jepa-robotics: One 7.87M End-to-End CNN Across 6 Physics Simulators},
  author = {Li, Wenzhen},
  year   = {2026},
  url    = {https://github.com/primorLee/solved-jepa-robotics}
}
```

## Acknowledgments & License

Released under the [Apache License 2.0](LICENSE). Representation primitives build upon ideas from `open_solved_jepa`, `SIGReg` / `VICReg`, and `zju3dv/SADL`.
