# DynoSLAM, explained plainly

Paper: Tokhchukov, Morozova, "DynoSLAM: Dynamic SLAM with Generative Graph Neural Networks for Real-World Social Navigation", arXiv 2605.02759 (read: v2 HTML). Code: github.com/makriot/dynoslam, commit bc3bfc6 (2026-06-06). File:line pointers below refer to that commit.

## 1. The problem

A robot drives through a crowd. It has to do two things at once:

1. **Know where it is (SLAM).** Classic GraphSLAM assumes the landmarks it sees are static. People are not static, so treating them as landmarks pulls the robot estimate around. The paper's intro: dynamic landmarks "introduce false observation factors that corrupt the optimization".
2. **Know where the people will be (prediction)**, so a planner (MPC or PPO) can steer around them.

The usual fixes are to mask moving objects out, or to track them with a constant-velocity (CV) model. The paper's argument: CV cannot anticipate that people swerve around each other, and a deterministic neural predictor trained with MSE averages the possible futures (the authors call this the "argmax problem").

## 2. What DynoSLAM does

The idea in one sentence: keep the pedestrians in the SLAM factor graph as moving landmarks, and tie each pedestrian's step-to-step motion to what a small graph neural network (GAT) predicts, weighted by how sure the GAT is.

### 2.1 The factor graph (paper Sec. III-A, Eq. 1-3; code `slam/nn_dynamic_slam.py`)

Every SLAM window covers W=20 time steps. The unknowns are the robot poses `x_0..x_W` and every pedestrian position `m_{k,0..W}` (`nn_dynamic_slam.py:46-47`). The loss is a sum of squared, noise-weighted residuals, minimised with 100 Adam steps at lr 0.05 (`:124-193`, not a Gauss-Newton solver):

| Factor | What it says | Code |
|---|---|---|
| prior | first robot pose = known start pose | `:133` |
| odometry | robot pose i+1 = pose i moved by the (noisy) commanded v, w | `:136-143` |
| observation | measured range and bearing to each visible pedestrian match the estimate | `:146-158` |
| **kinematic** (the new part) | pedestrian displacement `m_i - m_{i-1}` matches the predicted velocity times dt | `:161-190` |

The simulator gives noisy odometry (sigma 0.05) and noisy range/bearing (0.05 m, 0.02 rad) within 10 m (`data_processor.py:69-85`).

### 2.2 The pedestrian predictor: a Graph Attention Network (paper Sec. III-D, Eq. 7-13; code `models/multi_agent_model.py`)

- Input per pedestrian: the last H=5 positions, turned into 4 velocities and encoded by an MLP (`:13-19`, `:93-96`).
- Social part: every pedestrian attends to the others within 5 m (`interaction_radius=5.0`, `:40`, `:64`); attention weights are a softmax over learned scores (`:48-56`).
- Output: next-step velocity from `[own encoding, social context]` (`:103-105`).
- Rollout: append the predicted position, drop the oldest, repeat (`:92-117`). That is the autoregressive rollout of Eq. 13.
- Trained with MSE on next-step velocity (`trainer.py:31-50`, `train.py:82-84`). Pretrained weights ship in `weights/gat_best.pth`.

### 2.3 Deterministic vs stochastic GAT (paper Eq. 14-20)

- **Deterministic (Eq. 19):** roll the GAT out once over the window, penalise `||(m_i - m_{i-1}) - v_hat * dt||^2 / sigma_kin^2` (`nn_dynamic_slam.py:81-84`, `:185-190`).
- **Stochastic (Eq. 14-18, 20):** roll it out N times, each time adding Gaussian noise to the predicted velocity (`multi_agent_model.py:107-111`, sigma 0.05). Take the mean and variance across the rollouts (`nn_dynamic_slam.py:66-80`, N=5) and use a Mahalanobis factor: displacement error squared divided by the variance (`:164-184`). Where the rollouts disagree, the spring is soft; where they agree, it is stiff. The paper sells this as "adaptive stiffness".
- No retraining: the stochastic version reuses the same weights and just injects noise (paper, Eq. 14). The authors list replacing this injected noise by Flow Matching as future work; a `FlowMatchingGATPredictor` exists in the code (`multi_agent_model.py:128-284`) but no weights ship for it.

### 2.4 Prediction for the planner (paper Sec. III-F; code `nn_dynamic_slam.py:198-223`)

After the window is optimised, the last 5 optimised pedestrian positions are fed to the GAT once more to predict `prediction_horizon` steps into the future. That forecast is what "Pred. RMSE" in Table I measures. The paper says mean and covariance go to an MPC/PPO controller; the repo has MPC controller scripts in `controllers/`, but the paper reports no planner results (its own future-work section says collision rates are still to be measured).

### 2.5 The simulator and data (paper Sec. IV-A; code `pyminisim/examples/data_generator.py`)

PyMiniSim 2D world, pedestrians move by the Headed Social Force Model towards random waypoints, the robot is driven by a do-mpc MPC to a random goal. 6000 episodes, 1 to 15 pedestrians, 5500 train / 500 test. Physics runs at 0.01 s; a record is written every 0.11 s in practice (see RESULTS.md, finding F1).

## 3. What Table I claims

Table I (paper; caption says horizon 20 steps, 2.0 s; lower is better):

| Method | Robot RMSE | LM RMSE | ATE | RPE | SDE | Pred. RMSE |
|---|---|---|---|---|---|---|
| No L_kin | 0.388 | 0.485 | 0.186 | 0.039 | 0.041 | 1.338 |
| CVM baseline | 0.388 | 0.479 | 0.186 | 0.04 | 0.037 | 1.21 |
| Single-agent MLP | 0.4 | 0.5 | 0.185 | 0.039 | 0.048 | 1.173 |
| Deterministic GAT | 0.388 | 0.477 | 0.184 | 0.039 | 0.038 | 1.355 |
| Stochastic GAT | 0.388 | 0.477 | 0.183 | 0.048 | 0.033 | 1.21 |

How to read it honestly:

- The SLAM metrics (robot RMSE, LM RMSE, ATE) are practically identical across all rows. The kinematic prior barely changes localisation in this setup.
- On forecasting, the stochastic GAT ties CV (1.21) and is worse than the single-agent MLP (1.173). The improvement the paper highlights is stochastic GAT (1.21) vs deterministic GAT (1.355), which it explains with the argmax problem.
- The multimodality and "safety envelope" claims rest on qualitative figures (paper Fig. 2-4), not on numbers.

What our reproduction says, in short (details and numbers in RESULTS.md):

- The table reproduces: same numbers within a few cm, same ordering, at a 10-step horizon (the caption's "20" is the SLAM window).
- The shipped CV baseline is the "No L_kin" row; the CVM row needs its acceleration factor uncommented.
- The "deterministic GAT" in the code is not deterministic: noise is injected on every GAT call by default. Without it, the deterministic GAT's typical (median) error is the best of the paper's methods; its mean suffers from rare exploding forecasts.
- The stochastic variance does help, but mostly by switching off the prior where the GAT's own rollout becomes unstable.
- A forecast of "every pedestrian stands still" beats every method in the table.
- The headline robot accuracy (0.39 m) is worse than the odometry the solver starts from (0.10 m); the optimiser, not the factors, sets that number.

## 4. Metrics, as computed in `evaluate.py`

All are averaged over every sliding window of every test episode.

- **Robot RMSE**: RMSE of the estimated vs true robot xy over the window (`evaluate.py:222-226`).
- **ATE**: same after a Procrustes rotation alignment (`:12-21`, `:228`).
- **RPE (mean)**: mean error of step-to-step robot displacement (`:23-29`).
- **LM RMSE**: RMSE of estimated vs true pedestrian positions inside the window (`:241-255`).
- **SDE**: error in the distance from the robot to the closest pedestrian (`:31-47`).
- **Pred. RMSE**: RMSE of the forecast vs the true future positions, horizon steps after the window (`:50-90`); truncated where the episode ends.

## 5. What to look at (figures/)

All from the 500-episode test set we generated; scripts in `scripts/`.

- `animation/episode_38.gif`, `animation/episode_205.gif`: one crowded test episode (15 and 14 pedestrians) played window by window. Blue: robot (true), red dashed: robot as SLAM estimates it, green: pedestrians (true past, dot = SLAM estimate now), orange dashed: CV forecast, thin purple: 20 noisy GAT rollouts (the "stochastic world model"), thick purple: the clean GAT rollout, cyan: what really happened. The title shows each method's error for that frame. This is the paper's Fig. 2 and 4 idea, animated. Note how far the green dots sit from the true trails: that is the SLAM estimation error (LM RMSE about 0.46 m), and every forecast inherits it.
- `animation/*_simple.gif`: the same two episodes, simplified and slower (1 frame per second): grey = true position now and true next 1.1 s, orange = CV forecast, purple = GAT forecast starting at its SLAM estimate, blue = robot.
- `animation/*_mid_frame.png`, `animation/*_simple_mid.png`: one still from each GIF.
- `panel_median_ep*_win*.png`: one typical window (median CV error in that episode), four methods side by side, drawn with the repo's own plot function (`evaluate.py:95-179`). Look at the orange SLAM estimates: jagged under the deterministic prior, smooth under the stochastic one.
- `panel_worst_ep*_win*.png`: the window where CV is worst in that episode. Shows the failure mode behind the means: CV and the deterministic GAT forecasts can explode to 10 to 25 m in about 1 s (episode 205).
- `mc_variance_growth.png`: how fast the GAT amplifies its own injected noise along a rollout, against the sigma_kin floor.
- `forecast_error_cdf.png`: per-window forecast error for each method; left the bulk, right the rare explosions that drive the mean.
- `windows/`: the individual plots behind the panels (3000 px, the repo's default size).
