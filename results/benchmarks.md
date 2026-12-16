# solved-jepa-robotics — Closed-Loop Official Benchmark Results

All metrics report closed-loop `success_once` (%) across **92 official public benchmark environments in 6 physics simulators** from **one unified 7.87M-parameter No-DINO 2-frame CNN** (`128×128` RGB, zero pretrained vision backbone, zero privileged object state).

## Summary Across 6 Official Simulators

| Simulator | Tasks | State Teacher | Baseline CNN | Solved-JEPA BC | **Solved-JEPA DAgger** | Gain vs Baseline | ≥ 90% | ≥ 80% | 100% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Gymnasium-Robotics** | 1 | 100.0% | 98.4% | 100.0% | **100.0%** | +1.6pp | 1 | 1 | 1 |
| **Meta-World** | 41 | 97.2% | 68.9% | 92.5% | **94.0%** | +25.1pp | 33 | 39 | 19 |
| **robosuite** | 2 | 100.0% | 50.0% | 62.5% | **87.5%** | +37.5pp | 1 | 1 | 1 |
| **dm_control** | 14 | 97.1% | 8.3% | 48.4% | **65.8%** | +57.6pp | 6 | 8 | 5 |
| **Isaac Lab** | 16 | 95.5% | 22.4% | 48.6% | **60.7%** | +38.4pp | 3 | 7 | 2 |
| **ManiSkill3** | 18 | 97.8% | 18.9% | 36.0% | **47.0%** | +28.1pp | 5 | 5 | 0 |
| **Official 6-Simulator Total** | **92** | **97.1%** | **42.0%** | **66.5%** | **74.7%** | **+32.7pp** | **49** | **61** | **28** |

## Gymnasium-Robotics (1 task · Mean 100.0%)

| # | Environment | State Teacher | Baseline CNN | Solved-JEPA BC | **Solved-JEPA DAgger** | Δ (BC→DAgger) |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `FetchReachDense-v4` | 100.0% | 98.4% | 100.0% | **100.0%** | +0.0pp |

## Meta-World (41 tasks · Mean 94.0%)

| # | Environment | State Teacher | Baseline CNN | Solved-JEPA BC | **Solved-JEPA DAgger** | Δ (BC→DAgger) |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `button-press-topdown-v3` | 100.0% | 100.0% | 100.0% | **100.0%** | +0.0pp |
| 2 | `button-press-v3` | 100.0% | 100.0% | 100.0% | **100.0%** | +0.0pp |
| 3 | `coffee-button-v3` | 100.0% | 100.0% | 100.0% | **100.0%** | +0.0pp |
| 4 | `door-close-v3` | 100.0% | 100.0% | 100.0% | **100.0%** | +0.0pp |
| 5 | `door-lock-v3` | 98.4% | 87.5% | 95.3% | **100.0%** | +4.7pp |
| 6 | `door-unlock-v3` | 100.0% | 59.4% | 100.0% | **100.0%** | +0.0pp |
| 7 | `drawer-close-v3` | 100.0% | 100.0% | 100.0% | **100.0%** | +0.0pp |
| 8 | `drawer-open-v3` | 100.0% | 100.0% | 100.0% | **100.0%** | +0.0pp |
| 9 | `faucet-open-v3` | 100.0% | 100.0% | 100.0% | **100.0%** | +0.0pp |
| 10 | `handle-pull-side-v3` | 100.0% | 53.1% | 100.0% | **100.0%** | +0.0pp |
| 11 | `handle-pull-v3` | 100.0% | 18.8% | 100.0% | **100.0%** | +0.0pp |
| 12 | `lever-pull-v3` | 100.0% | 96.9% | 100.0% | **100.0%** | +0.0pp |
| 13 | `peg-unplug-side-v3` | 100.0% | 59.4% | 100.0% | **100.0%** | +0.0pp |
| 14 | `plate-slide-back-side-v3` | 100.0% | 100.0% | 100.0% | **100.0%** | +0.0pp |
| 15 | `plate-slide-back-v3` | 100.0% | 100.0% | 100.0% | **100.0%** | +0.0pp |
| 16 | `plate-slide-side-v3` | 100.0% | 96.9% | 100.0% | **100.0%** | +0.0pp |
| 17 | `plate-slide-v3` | 100.0% | 100.0% | 100.0% | **100.0%** | +0.0pp |
| 18 | `push-wall-v3` | 98.4% | 31.2% | 100.0% | **100.0%** | +0.0pp |
| 19 | `window-close-v3` | 100.0% | 100.0% | 100.0% | **100.0%** | +0.0pp |
| 20 | `faucet-close-v3` | 100.0% | 100.0% | 95.3% | **98.4%** | +3.1pp |
| 21 | `sweep-v3` | 100.0% | 34.4% | 100.0% | **98.4%** | -1.6pp |
| 22 | `reach-wall-v3` | 96.9% | 100.0% | 100.0% | **96.9%** | -3.1pp |
| 23 | `stick-push-v3` | 96.9% | 50.0% | 73.4% | **96.9%** | +23.4pp |
| 24 | `box-close-v3` | 98.4% | 100.0% | 98.4% | **95.3%** | -3.1pp |
| 25 | `reach-v3` | 100.0% | 68.8% | 98.4% | **95.3%** | -3.1pp |
| 26 | `window-open-v3` | 95.3% | 93.8% | 95.3% | **95.3%** | +0.0pp |
| 27 | `button-press-wall-v3` | 92.2% | 96.9% | 89.1% | **93.8%** | +4.7pp |
| 28 | `handle-press-v3` | 95.3% | 100.0% | 92.2% | **93.8%** | +1.6pp |
| 29 | `basketball-v3` | 95.3% | 21.9% | 81.2% | **92.2%** | +10.9pp |
| 30 | `door-open-v3` | 93.8% | 87.5% | 85.9% | **92.2%** | +6.2pp |
| 31 | `pick-place-v3` | 100.0% | 12.5% | 95.3% | **92.2%** | -3.1pp |
| 32 | `button-press-topdown-wall-v3` | 87.5% | 59.4% | 92.2% | **90.6%** | -1.6pp |
| 33 | `sweep-into-v3` | 92.2% | 15.6% | 87.5% | **90.6%** | +3.1pp |
| 34 | `handle-press-side-v3` | 89.1% | 65.6% | 95.3% | **87.5%** | -7.8pp |
| 35 | `dial-turn-v3` | 93.8% | 50.0% | 82.8% | **85.9%** | +3.1pp |
| 36 | `push-v3` | 85.9% | 15.6% | 84.4% | **85.9%** | +1.6pp |
| 37 | `bin-picking-v3` | 100.0% | 12.5% | 92.2% | **84.4%** | -7.8pp |
| 38 | `peg-insert-side-v3` | 92.2% | 40.6% | 81.2% | **84.4%** | +3.1pp |
| 39 | `hand-insert-v3` | 96.9% | 25.0% | 87.5% | **82.8%** | -4.7pp |
| 40 | `hammer-v3` | 100.0% | 31.2% | 56.2% | **78.1%** | +21.9pp |
| 41 | `coffee-push-v3` | 85.9% | 40.6% | 32.8% | **42.2%** | +9.4pp |

## robosuite (2 tasks · Mean 87.5%)

| # | Environment | State Teacher | Baseline CNN | Solved-JEPA BC | **Solved-JEPA DAgger** | Δ (BC→DAgger) |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `Lift (UR5e)` | 100.0% | 25.0% | 25.0% | **100.0%** | +75.0pp |
| 2 | `Door (Kinova3)` | 100.0% | 75.0% | 100.0% | **75.0%** | -25.0pp |

## dm_control (14 tasks · Mean 65.8%)

| # | Environment | State Teacher | Baseline CNN | Solved-JEPA BC | **Solved-JEPA DAgger** | Δ (BC→DAgger) |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `cartpole:balance` | 100.0% | 0.0% | 100.0% | **100.0%** | +0.0pp |
| 2 | `cartpole:balance_sparse` | 100.0% | 0.0% | 100.0% | **100.0%** | +0.0pp |
| 3 | `cartpole:swingup` | 100.0% | 0.0% | 0.0% | **100.0%** | +100.0pp |
| 4 | `cheetah:run` | 100.0% | 0.0% | 93.8% | **100.0%** | +6.2pp |
| 5 | `point_mass:easy` | 96.9% | 12.5% | 100.0% | **100.0%** | +0.0pp |
| 6 | `ball_in_cup:catch` | 100.0% | 28.1% | 37.5% | **96.9%** | +59.4pp |
| 7 | `fish:upright` | 90.6% | 31.2% | 68.8% | **84.4%** | +15.6pp |
| 8 | `quadruped:walk` | 96.9% | 37.5% | 78.1% | **81.2%** | +3.1pp |
| 9 | `finger:spin` | 93.8% | 0.0% | 6.2% | **65.6%** | +59.4pp |
| 10 | `reacher:easy` | 87.5% | 3.1% | 56.2% | **56.2%** | +0.0pp |
| 11 | `dog:walk` | 100.0% | 0.0% | 9.4% | **21.9%** | +12.5pp |
| 12 | `dog:trot` | 100.0% | 3.1% | 21.9% | **9.4%** | -12.5pp |
| 13 | `dog:stand` | 96.9% | 0.0% | 3.1% | **3.1%** | +0.0pp |
| 14 | `reacher:hard` | 96.9% | 0.0% | 3.1% | **3.1%** | +0.0pp |

## Isaac Lab (16 tasks · Mean 60.7%)

| # | Environment | State Teacher | Baseline CNN | Solved-JEPA BC | **Solved-JEPA DAgger** | Δ (BC→DAgger) |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `Isaac-AutoMate-Assembly-Direct-v0` | 100.0% | 100.0% | 98.4% | **100.0%** | +1.6pp |
| 2 | `Isaac-Open-Drawer-OpenArm-v0` | 100.0% | 3.1% | 84.4% | **100.0%** | +15.6pp |
| 3 | `Isaac-Forge-NutThread-Direct-v0` | 98.4% | 50.0% | 60.9% | **95.3%** | +34.4pp |
| 4 | `Isaac-Forge-GearMesh-Direct-v0` | 100.0% | 65.6% | 65.6% | **89.1%** | +23.4pp |
| 5 | `Isaac-Franka-Cabinet-Direct-v0` | 79.7% | 42.2% | 65.6% | **89.1%** | +23.4pp |
| 6 | `Isaac-Open-Drawer-Franka-v0` | 100.0% | 15.6% | 75.0% | **85.9%** | +10.9pp |
| 7 | `Isaac-Reach-OpenArm-Bi-v0` | 90.6% | 6.2% | 85.9% | **82.8%** | -3.1pp |
| 8 | `Isaac-Forge-PegInsert-Direct-v0` | 95.3% | 34.4% | 65.6% | **70.3%** | +4.7pp |
| 9 | `Isaac-Factory-PegInsert-Direct-v0` | 98.4% | 6.2% | 62.5% | **68.8%** | +6.2pp |
| 10 | `Isaac-Factory-NutThread-Direct-v0` | 98.4% | 3.1% | 10.9% | **67.2%** | +56.2pp |
| 11 | `Isaac-Reach-Franka-OSC-v0` | 92.2% | 9.4% | 51.6% | **54.7%** | +3.1pp |
| 12 | `Isaac-Factory-GearMesh-Direct-v0` | 96.9% | 18.8% | 37.5% | **50.0%** | +12.5pp |
| 13 | `Isaac-Reach-Franka-v0` | 93.8% | 1.6% | 7.8% | **12.5%** | +4.7pp |
| 14 | `Isaac-Reach-UR10-v0` | 100.0% | 0.0% | 0.0% | **4.7%** | +4.7pp |
| 15 | `Isaac-Lift-Cube-OpenArm-v0` | 87.5% | 1.6% | 6.2% | **1.6%** | -4.7pp |
| 16 | `Isaac-Lift-Cube-Franka-v0` | 96.9% | 0.0% | 0.0% | **0.0%** | +0.0pp |

## ManiSkill3 (18 tasks · Mean 47.0%)

| # | Environment | State Teacher | Baseline CNN | Solved-JEPA BC | **Solved-JEPA DAgger** | Δ (BC→DAgger) |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `PullCube-v1 (Panda)` | 100.0% | 93.8% | 99.2% | **99.2%** | +0.0pp |
| 2 | `PushCube-v1 (Panda)` | 99.2% | 93.0% | 96.9% | **98.4%** | +1.6pp |
| 3 | `PickCubeWidowXAI-v1` | 100.0% | 14.1% | 93.8% | **97.7%** | +3.9pp |
| 4 | `PickCube-v1 (Panda)` | 100.0% | 7.8% | 68.8% | **94.5%** | +25.8pp |
| 5 | `PlaceSphere-v1` | 98.4% | 25.0% | 73.4% | **90.6%** | +17.2pp |
| 6 | `PickSingleYCB-v1 (YCB Softball)` | 100.0% | — | 5.5% | **78.9%** | +73.4pp |
| 7 | `TwoRobotStackCube-v1` | 99.2% | 2.3% | 60.2% | **72.7%** | +12.5pp |
| 8 | `PokeCube-v1 (Panda)` | 100.0% | 34.4% | 35.9% | **62.5%** | +26.6pp |
| 9 | `LiftPegUpright-v1 (Fetch)` | 99.2% | 3.9% | 33.6% | **39.1%** | +5.5pp |
| 10 | `RollBall-v1` | 91.4% | 28.9% | 32.0% | **37.5%** | +5.5pp |
| 11 | `TwoRobotPickCube-v1` | 99.2% | 2.3% | 18.8% | **27.3%** | +8.6pp |
| 12 | `StackCube-v1` | 97.7% | 0.0% | 2.3% | **22.7%** | +20.3pp |
| 13 | `PullCubeTool-v1` | 95.3% | 15.6% | 23.4% | **14.8%** | -8.6pp |
| 14 | `PegInsertionSide-v1` | 97.7% | 0.0% | 1.6% | **9.4%** | +7.8pp |
| 15 | `PushT-v1` | 95.3% | 0.0% | 2.3% | **0.8%** | -1.6pp |
| 16 | `DrawTriangle-v1` | 100.0% | 0.0% | 0.0% | **0.0%** | +0.0pp |
| 17 | `PlugCharger-v1` | 98.4% | 0.0% | 0.0% | **0.0%** | +0.0pp |
| 18 | `StackPyramid-v1` | 89.1% | 0.0% | 0.0% | **0.0%** | +0.0pp |

