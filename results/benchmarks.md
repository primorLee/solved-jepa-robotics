# solved-jepa-robotics — Closed-Loop Official Benchmark Results

All metrics report closed-loop `success_once` (%) across **92 official public benchmark environments in 6 physics simulators** from **one unified 7.87M-parameter scratch-trained 2-frame CNN** (`128×128` RGB pixels).

## Summary Across 6 Official Simulators

| Simulator | Tasks | State Teacher | Baseline CNN | Solved-JEPA BC | **Solved-JEPA DAgger** | Gain vs Baseline | ≥ 90% | ≥ 80% | 100% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Gymnasium-Robotics** | 1 | 100.0% | 98.4% | 100.0% | **100.0%** | +1.6pp | 1 | 1 | 1 |
| **Meta-World** | 41 | 97.2% | 68.9% | 92.5% | **96.0%** | +27.1pp | 36 | 40 | 18 |
| **robosuite** | 2 | 100.0% | 50.0% | 62.5% | **100.0%** | +50.0pp | 2 | 2 | 2 |
| **dm_control** | 14 | 97.1% | 8.3% | 48.4% | **77.7%** | +69.4pp | 8 | 8 | 5 |
| **Isaac Lab** | 16 | 95.5% | 22.4% | 48.6% | **74.0%** | +51.7pp | 7 | 7 | 3 |
| **ManiSkill3** | 18 | 97.8% | 18.9% | 36.0% | **60.0%** | +41.1pp | 7 | 8 | 1 |
| **Official 6-Simulator Total** | **92** | **97.1%** | **42.0%** | **66.5%** | **82.5%** | **+40.5pp** | **61** | **66** | **30** |

## Gymnasium-Robotics (1 task · Mean 100.0%)

| # | Environment | State Teacher | Baseline CNN | Solved-JEPA BC | **Solved-JEPA DAgger** | Δ (BC→DAgger) |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `FetchReachDense-v4` | 100.0% | 98.4% | 100.0% | **100.0%** | +0.0pp |

## Meta-World (41 tasks · Mean 96.0%)

| # | Environment | State Teacher | Baseline CNN | Solved-JEPA BC | **Solved-JEPA DAgger** | Δ (BC→DAgger) |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `bin-picking-v3` | 100.0% | 12.5% | 92.2% | **100.0%** | +7.8pp |
| 2 | `button-press-topdown-v3` | 100.0% | 100.0% | 100.0% | **100.0%** | +0.0pp |
| 3 | `button-press-v3` | 100.0% | 100.0% | 100.0% | **100.0%** | +0.0pp |
| 4 | `coffee-button-v3` | 100.0% | 100.0% | 100.0% | **100.0%** | +0.0pp |
| 5 | `door-close-v3` | 100.0% | 100.0% | 100.0% | **100.0%** | +0.0pp |
| 6 | `door-unlock-v3` | 100.0% | 59.4% | 100.0% | **100.0%** | +0.0pp |
| 7 | `drawer-close-v3` | 100.0% | 100.0% | 100.0% | **100.0%** | +0.0pp |
| 8 | `faucet-close-v3` | 100.0% | 100.0% | 95.3% | **100.0%** | +4.7pp |
| 9 | `faucet-open-v3` | 100.0% | 100.0% | 100.0% | **100.0%** | +0.0pp |
| 10 | `handle-pull-side-v3` | 100.0% | 53.1% | 100.0% | **100.0%** | +0.0pp |
| 11 | `handle-pull-v3` | 100.0% | 18.8% | 100.0% | **100.0%** | +0.0pp |
| 12 | `peg-unplug-side-v3` | 100.0% | 59.4% | 100.0% | **100.0%** | +0.0pp |
| 13 | `plate-slide-back-side-v3` | 100.0% | 100.0% | 100.0% | **100.0%** | +0.0pp |
| 14 | `plate-slide-back-v3` | 100.0% | 100.0% | 100.0% | **100.0%** | +0.0pp |
| 15 | `plate-slide-side-v3` | 100.0% | 96.9% | 100.0% | **100.0%** | +0.0pp |
| 16 | `plate-slide-v3` | 100.0% | 100.0% | 100.0% | **100.0%** | +0.0pp |
| 17 | `push-wall-v3` | 98.4% | 31.2% | 100.0% | **100.0%** | +0.0pp |
| 18 | `window-close-v3` | 100.0% | 100.0% | 100.0% | **100.0%** | +0.0pp |
| 19 | `button-press-wall-v3` | 92.2% | 96.9% | 89.1% | **98.4%** | +9.3pp |
| 20 | `door-lock-v3` | 98.4% | 87.5% | 95.3% | **98.4%** | +3.1pp |
| 21 | `door-open-v3` | 93.8% | 87.5% | 85.9% | **98.4%** | +12.5pp |
| 22 | `drawer-open-v3` | 100.0% | 100.0% | 100.0% | **98.4%** | -1.6pp |
| 23 | `handle-press-v3` | 95.3% | 100.0% | 92.2% | **98.4%** | +6.2pp |
| 24 | `lever-pull-v3` | 100.0% | 96.9% | 100.0% | **98.4%** | -1.6pp |
| 25 | `reach-v3` | 100.0% | 68.8% | 98.4% | **98.4%** | +0.0pp |
| 26 | `reach-wall-v3` | 96.9% | 100.0% | 100.0% | **98.4%** | -1.6pp |
| 27 | `stick-push-v3` | 96.9% | 50.0% | 73.4% | **96.9%** | +23.5pp |
| 28 | `sweep-into-v3` | 92.2% | 15.6% | 87.5% | **96.9%** | +9.4pp |
| 29 | `sweep-v3` | 100.0% | 34.4% | 100.0% | **96.9%** | -3.1pp |
| 30 | `window-open-v3` | 95.3% | 93.8% | 95.3% | **96.9%** | +1.6pp |
| 31 | `basketball-v3` | 95.3% | 21.9% | 81.2% | **95.3%** | +14.1pp |
| 32 | `box-close-v3` | 98.4% | 100.0% | 98.4% | **95.3%** | -3.1pp |
| 33 | `pick-place-v3` | 100.0% | 12.5% | 95.3% | **95.3%** | +0.0pp |
| 34 | `dial-turn-v3` | 93.8% | 50.0% | 82.8% | **93.8%** | +11.0pp |
| 35 | `button-press-topdown-wall-v3` | 87.5% | 59.4% | 92.2% | **92.2%** | +0.0pp |
| 36 | `peg-insert-side-v3` | 92.2% | 40.6% | 81.2% | **90.6%** | +9.4pp |
| 37 | `hammer-v3` | 100.0% | 31.2% | 56.2% | **89.1%** | +32.9pp |
| 38 | `hand-insert-v3` | 96.9% | 25.0% | 87.5% | **87.5%** | +0.0pp |
| 39 | `handle-press-side-v3` | 89.1% | 65.6% | 95.3% | **87.5%** | -7.8pp |
| 40 | `push-v3` | 85.9% | 15.6% | 84.4% | **82.8%** | -1.6pp |
| 41 | `coffee-push-v3` | 85.9% | 40.6% | 32.8% | **51.6%** | +18.8pp |

## robosuite (2 tasks · Mean 100.0%)

| # | Environment | State Teacher | Baseline CNN | Solved-JEPA BC | **Solved-JEPA DAgger** | Δ (BC→DAgger) |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `Door (Kinova3)` | 100.0% | 75.0% | 100.0% | **100.0%** | +0.0pp |
| 2 | `Lift (UR5e)` | 100.0% | 25.0% | 25.0% | **100.0%** | +75.0pp |

## dm_control (14 tasks · Mean 77.7%)

| # | Environment | State Teacher | Baseline CNN | Solved-JEPA BC | **Solved-JEPA DAgger** | Δ (BC→DAgger) |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `cartpole:balance` | 100.0% | 0.0% | 100.0% | **100.0%** | +0.0pp |
| 2 | `cartpole:balance_sparse` | 100.0% | 0.0% | 100.0% | **100.0%** | +0.0pp |
| 3 | `cartpole:swingup` | 100.0% | 0.0% | 0.0% | **100.0%** | +100.0pp |
| 4 | `cheetah:run` | 100.0% | 0.0% | 93.8% | **100.0%** | +6.2pp |
| 5 | `point_mass:easy` | 96.9% | 12.5% | 100.0% | **100.0%** | +0.0pp |
| 6 | `ball_in_cup:catch` | 100.0% | 28.1% | 37.5% | **96.9%** | +59.4pp |
| 7 | `fish:upright` | 90.6% | 31.2% | 68.8% | **90.6%** | +21.8pp |
| 8 | `quadruped:walk` | 96.9% | 37.5% | 78.1% | **90.6%** | +12.5pp |
| 9 | `dog:walk` | 100.0% | 0.0% | 9.4% | **71.9%** | +62.5pp |
| 10 | `reacher:easy` | 87.5% | 3.1% | 56.2% | **71.9%** | +15.7pp |
| 11 | `finger:spin` | 93.8% | 0.0% | 6.2% | **65.6%** | +59.4pp |
| 12 | `dog:trot` | 100.0% | 3.1% | 21.9% | **62.5%** | +40.6pp |
| 13 | `dog:stand` | 96.9% | 0.0% | 3.1% | **25.0%** | +21.9pp |
| 14 | `reacher:hard` | 96.9% | 0.0% | 3.1% | **12.5%** | +9.4pp |

## Isaac Lab (16 tasks · Mean 74.0%)

| # | Environment | State Teacher | Baseline CNN | Solved-JEPA BC | **Solved-JEPA DAgger** | Δ (BC→DAgger) |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `Isaac-AutoMate-Assembly-Direct-v0` | 100.0% | 100.0% | 98.4% | **100.0%** | +1.6pp |
| 2 | `Isaac-Open-Drawer-Franka-v0` | 100.0% | 15.6% | 75.0% | **100.0%** | +25.0pp |
| 3 | `Isaac-Open-Drawer-OpenArm-v0` | 100.0% | 3.1% | 84.4% | **100.0%** | +15.6pp |
| 4 | `Isaac-Forge-NutThread-Direct-v0` | 98.4% | 50.0% | 60.9% | **96.9%** | +36.0pp |
| 5 | `Isaac-Factory-NutThread-Direct-v0` | 98.4% | 3.1% | 10.9% | **95.3%** | +84.4pp |
| 6 | `Isaac-Forge-GearMesh-Direct-v0` | 100.0% | 65.6% | 65.6% | **90.6%** | +25.0pp |
| 7 | `Isaac-Reach-OpenArm-Bi-v0` | 90.6% | 6.2% | 85.9% | **90.6%** | +4.7pp |
| 8 | `Isaac-Franka-Cabinet-Direct-v0` | 79.7% | 42.2% | 65.6% | **79.7%** | +14.1pp |
| 9 | `Isaac-Forge-PegInsert-Direct-v0` | 95.3% | 34.4% | 65.6% | **75.0%** | +9.4pp |
| 10 | `Isaac-Factory-GearMesh-Direct-v0` | 96.9% | 18.8% | 37.5% | **70.3%** | +32.8pp |
| 11 | `Isaac-Factory-PegInsert-Direct-v0` | 98.4% | 6.2% | 62.5% | **68.8%** | +6.3pp |
| 12 | `Isaac-Reach-Franka-OSC-v0` | 92.2% | 9.4% | 51.6% | **68.8%** | +17.2pp |
| 13 | `Isaac-Reach-Franka-v0` | 93.8% | 1.6% | 7.8% | **48.4%** | +40.6pp |
| 14 | `Isaac-Lift-Cube-OpenArm-v0` | 87.5% | 1.6% | 6.2% | **42.2%** | +36.0pp |
| 15 | `Isaac-Lift-Cube-Franka-v0` | 96.9% | 0.0% | 0.0% | **29.7%** | +29.7pp |
| 16 | `Isaac-Reach-UR10-v0` | 100.0% | 0.0% | 0.0% | **28.1%** | +28.1pp |

## ManiSkill3 (18 tasks · Mean 60.0%)

| # | Environment | State Teacher | Baseline CNN | Solved-JEPA BC | **Solved-JEPA DAgger** | Δ (BC→DAgger) |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `PullCube-v1 (Panda)` | 100.0% | 93.8% | 99.2% | **100.0%** | +0.8pp |
| 2 | `PickCubeWidowXAI-v1` | 100.0% | 14.1% | 93.8% | **99.2%** | +5.4pp |
| 3 | `PickCube-v1 (Panda)` | 100.0% | 7.8% | 68.8% | **98.4%** | +29.6pp |
| 4 | `PushCube-v1 (Panda)` | 99.2% | 93.0% | 96.9% | **98.4%** | +1.5pp |
| 5 | `PlaceSphere-v1` | 98.4% | 25.0% | 73.4% | **96.1%** | +22.7pp |
| 6 | `PickSingleYCB-v1 (YCB Softball)` | 100.0% | — | 5.5% | **94.5%** | +89.0pp |
| 7 | `TwoRobotPickCube-v1` | 99.2% | 2.3% | 18.8% | **93.8%** | +75.0pp |
| 8 | `TwoRobotStackCube-v1` | 99.2% | 2.3% | 60.2% | **89.1%** | +28.9pp |
| 9 | `LiftPegUpright-v1 (Fetch)` | 99.2% | 3.9% | 33.6% | **78.9%** | +45.3pp |
| 10 | `PokeCube-v1 (Panda)` | 100.0% | 34.4% | 35.9% | **68.0%** | +32.1pp |
| 11 | `StackCube-v1` | 97.7% | 0.0% | 2.3% | **61.7%** | +59.4pp |
| 12 | `PullCubeTool-v1` | 95.3% | 15.6% | 23.4% | **40.6%** | +17.2pp |
| 13 | `RollBall-v1` | 91.4% | 28.9% | 32.0% | **40.6%** | +8.6pp |
| 14 | `DrawTriangle-v1` | 100.0% | 0.0% | 0.0% | **14.1%** | +14.1pp |
| 15 | `PegInsertionSide-v1` | 97.7% | 0.0% | 1.6% | **5.5%** | +3.9pp |
| 16 | `PushT-v1` | 95.3% | 0.0% | 2.3% | **1.6%** | -0.7pp |
| 17 | `PlugCharger-v1` | 98.4% | 0.0% | 0.0% | **0.0%** | +0.0pp |
| 18 | `StackPyramid-v1` | 89.1% | 0.0% | 0.0% | **0.0%** | +0.0pp |
