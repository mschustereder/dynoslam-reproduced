# DynoSLAM, reproduced

A reproduction of "DynoSLAM: Dynamic SLAM with Generative Graph Neural Networks for Real-World Social Navigation" ([arXiv 2605.02759](https://arxiv.org/abs/2605.02759), code [makriot/dynoslam](https://github.com/makriot/dynoslam) at commit bc3bfc6).

<p align="center">
  <img src="figures/animation/episode_38_simple.gif" width="49%">
  <img src="figures/animation/episode_205_simple.gif" width="49%">
</p>

Two test episodes, one frame per SLAM window. Grey: where each pedestrian really is and goes in the next 1.1 s. Orange: constant velocity forecast. Purple: GAT forecast, starting at its SLAM estimate. Blue: the robot. The gap between a grey dot and a coloured dot is the SLAM error in the current position.

## The idea

A robot moving through a crowd has to know where it is (SLAM) and where people will go (prediction). Classic graph SLAM treats landmarks as static, so walking people corrupt the estimate. DynoSLAM keeps the pedestrians in the factor graph as moving landmarks and adds a kinematic factor: each pedestrian's step should match the velocity a small graph attention network (GAT) predicts from the last 5 positions and the neighbours within 5 m. The stochastic variant rolls the GAT out 5 times with injected noise and weights the factor by the spread of the rollouts. After each 20-step window the GAT forecasts the pedestrians for the planner.

## What I did

I generated 6000 episodes with the bundled simulator as described in the upstream README (5500 train, 500 test, seeded), evaluated the shipped weights unchanged on CPU, and added variants as wrappers without editing the upstream code.

| Pred. RMSE, 10 steps | Paper | Ours | Robot RMSE |
|---|---|---|---|
| No kinematic factor | 1.338 | 1.319 | 0.390 |
| Constant velocity | 1.210 | 1.178 | 0.390 |
| Deterministic GAT | 1.355 | 1.297 | 0.390 |
| Deterministic GAT, noise off | n/a | 1.209 | 0.390 |
| Stochastic GAT | 1.210 | 1.159 | 0.391 |
| Everyone stands still | n/a | **1.091** | 0.390 |

## Findings

- The table reproduces (SLAM columns within about 0.02, same ordering), but only with a 10-step forecast. The "20 steps" in the caption is most likely the SLAM window.
- The deterministic GAT is not deterministic: `forward()` injects noise by default and nothing turns it off. Without the noise it closes about two thirds of the gap to the stochastic GAT, and its median error is the best of all methods.
- Predicting that every pedestrian stands still beats every method in the table.
- The reported robot accuracy (0.39 m) is worse than plain odometry from the same start (0.10 m), so the optimiser sets that number, not the factors.
- In the evaluation the GAT history is ground truth, while the paper describes it as the solver's own estimates.

Details, numbers per finding and code references are in [RESULTS.md](RESULTS.md); a plain explanation of the method is in [EXPLAINER.md](EXPLAINER.md). `scripts/` holds everything I ran, `results/` the per-window CSVs and logs, `figures/` the plots and animations. To rerun: clone this repo to `~/dynoslam`, clone upstream into its `dynoslam/` folder, then run `make_cv_acc.sh`, `gen_all.sh`, `merge_shards.py`, `run_all.sh` and `run_extra.sh` from `scripts/`.
