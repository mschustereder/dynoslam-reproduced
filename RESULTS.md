# DynoSLAM reproduction: results

Machine: desktop with an i7-8700K (12 threads). All runs on CPU (`CUDA_VISIBLE_DEVICES=""`). Date: 2026-12-30/31.

## TL;DR

1. **The reproduction works.** With the shipped code, the shipped weights and freshly generated test data, every Table I row we ran comes out within about 0.02 m of the paper on the SLAM metrics. Pred. RMSE is 0.02 to 0.06 m lower than the paper on every row, with the same ordering. The distinctive stochastic RPE of 0.048 reappears exactly.
2. **The table's horizon is 10 steps, not 20.** The code evaluates 10-step forecasts (`evaluate.py:184`, `main_eval_gat_parallel.py:78`), and only the 10-step runs match the paper. The "20" in the caption is most likely the SLAM window W=20.
3. **The shipped "CVM baseline" is really the "No L_kin" row.** Its acceleration factor is commented out (`slam/cv_dynamic_slam.py:115-117`). With the factor restored we get the CVM row.
4. **The mc_noise claim holds.** `SimpleGATPredictor.forward` defaults to `mc_noise=True` (`models/multi_agent_model.py:81`) and no call passes False, so the "deterministic GAT", the training forward pass and the final forecast are all noisy single rollouts. Turning the noise off moves the deterministic GAT from 1.297 to 1.209 Pred. RMSE (paper 1.355). Its median error is then the best of the paper's methods.
5. **After the fix, the remaining gap is a tail effect.** Deterministic GAT with mc_noise=False has a lower median forecast error than the stochastic GAT (1.051 vs 1.090) and the same mean once errors are capped at 5 m (1.159 vs 1.157). Its higher mean comes from 0.5% of windows where the forecast explodes to more than 5 m error in about 1 s. The stochastic variant almost never does that (0.04%).
6. **The two factors differ in units by a factor of 100, but that is not the explanation.** The stochastic factor divides by `(var + sigma_kin^2) * dt^2` (`nn_dynamic_slam.py:80`, `:172`), the deterministic one by `sigma_kin^2` with no `dt` (`:190`), so at sigma_kin=0.5 the stochastic prior is up to 100x stiffer. A deterministic prior made just as stiff (sigma_kin=0.05) is much worse, though: Pred. RMSE 1.630, and robot RMSE rises from 0.390 to 0.499. So the stochastic variance does real work. It grows along the window and is largest for agents whose rollout is unstable (section 5a), which probably lets the optimizer discount exactly the rollouts that would be confidently wrong.
7. **The best forecaster is "the pedestrian stands still".** Forecasting that every pedestrian stays at its last SLAM estimate gives Pred. RMSE 1.091 (median 1.021), better than every method in Table I on mean, median and 90th percentile, and it never explodes (`figures/forecast_error_cdf.png`). So at a 1.1 s horizon, with about 0.46 m SLAM error on the pedestrian positions, no forecaster in this benchmark does better than the current position estimate. The comparison the paper needs, and does not report, is against this baseline.
8. **The headline "Robot RMSE 0.39 m" is worse than the odometry the optimizer starts from.** Plain dead-reckoning from the noisy odometry, which is exactly the solver's initial guess (`nn_dynamic_slam.py:100-107`), has robot RMSE 0.103 m with dt=0.1, and 0.027 m with the true 0.11 s step. After the 100 Adam steps every variant sits at 0.39 m or worse (section 6, F5).

## 1. Setup and exact commands

### Versions

| | |
|---|---|
| repo | github.com/makriot/dynoslam @ bc3bfc6998166ce0cb05b22be58a00390650d60f (2026-06-06), unmodified (`git status`: only the two generated CSVs are new) |
| Python-RVO2 | github.com/sybrenstuvel/Python-RVO2 @ c2c46ba (2020-08-07), built with `CMAKE_POLICY_VERSION_MINIMUM=3.5 pip install --no-build-isolation .` |
| Python | 3.12.16 (Miniforge, env `dynoslam`) |
| torch | 2.11.0+cpu (the pinned version, CPU wheel) |
| others | numpy 2.0.2, pandas 3.1.2, scipy 1.18.1, numba 0.60.0, pygame 2.6.0, do-mpc 5.1.2, casadi 3.8.2, matplotlib 3.11.2 |

`env.sh` activates the env and keeps pip/matplotlib caches inside the folder, sets `OMP_NUM_THREADS=1`, hides the GPU.

### Data (5500 train / 500 test, as in the paper)

The generator has no seed flag, so `scripts/gen_seeded.py` seeds numpy and then runs the bundled generator unchanged. 12 shards of 500 episodes, seed = shard index, settings exactly as the README:

```
cd dynoslam/pyminisim
python ../../scripts/gen_seeded.py $SEED --mode dataset --num_episodes 500 \
  --ped_count 1 15 --speed_range 0.8 1.5 --tau_range 0.2 0.6 --output ../../data_gen/shard_$SEED.csv
python scripts/merge_shards.py   # shard 0 -> data/data_test.csv, shards 1-11 -> data/data_train.csv
```

(`scripts/gen_all.sh` runs the 12 shards in parallel; about 55 min.) No episode was dropped for NaN. Test set: 500 episodes, 1 to 15 pedestrians (mean 7.8), 21 to 227 records (median 38), 23,117 SLAM windows. Episode ids are `shard*1000 + local id`. The train split is generated but not used: we evaluate the shipped weights, we did not retrain.

### Evaluation

`scripts/run_eval.py` imports the repo's `DataProcessor`, `evaluate_episode`, `CVDynamicSLAM`, `NeuralDynamicSLAM` and `SimpleGATPredictor` unchanged and runs them over all 500 test episodes in 11 processes, the same way `main_eval_gat_parallel.py` does (W=20, H=5, dt=0.1, 100 Adam epochs, sigma_kin=0.5, weights loaded with `weights_only=True`). Differences to the shipped script, none of which changes the computation:

- it loads the CSV once per worker instead of once per episode;
- it seeds numpy and torch per episode (`seed*100003 + episode`), so every variant sees identical odometry and observation noise (the original is unseeded, `data_processor.py:69-85`);
- it writes every window's metrics to `results/<variant>_h<H>_s0_windows.csv` and the means (nan-mean, as the original) to `..._summary.json`.

```
source env.sh
python scripts/run_eval.py --variant <variant> --horizon 10 --workers 11
python scripts/summarize.py    # -> results/summary_all.csv
```

Variants (all defined at the top of `run_eval.py`):

| variant | what it is | how |
|---|---|---|
| `cv_nokin` | `CVDynamicSLAM` as shipped, which is what `main_eval_gat.py` runs (`main_eval_gat.py:36-37`) | unchanged |
| `cv_acc` | CV with the acceleration factor of paper Eq. 6 restored | `scripts/cv_dynamic_slam_acc.py`, a copy with lines 115-117 uncommented |
| `gat_stoch` | `main_eval_gat_parallel.py` as shipped (`stochastic=True` is the default, `nn_dynamic_slam.py:26`) | unchanged |
| `gat_det` | deterministic GAT as the code can run it: `stochastic=False`, mc_noise left at its default | wrapper sets `stochastic=False` |
| `gat_det_nonoise` | same, `mc_noise=False` on every GAT call | wrapper, see section 4 |
| `gat_stoch_cleanpred` | stochastic factor unchanged (its 5 MC rollouts stay noisy), only the final forecast is clean | default flipped to False, explicit True kept |
| `gat_det_nonoise_sk005` | `gat_det_nonoise` with sigma_kin=0.05, which matches the stiffness of the stochastic factor's floor | see section 5 |
| `static_est` | `cv_acc` SLAM, but the forecast is "stays where it is" | wrapper replaces the forecast |

## 2. Main table: paper vs reproduced (horizon 10, 500 test episodes, 23,117 windows)

Means over all windows, computed exactly as the repo does (nan-mean). Paper values from Table I. Units: m.

| Row | | Robot RMSE | LM RMSE | ATE | RPE | SDE | Pred. RMSE |
|---|---|---|---|---|---|---|---|
| No L_kin | paper | 0.388 | 0.485 | 0.186 | 0.039 | 0.041 | 1.338 |
| | ours `cv_nokin` | 0.390 | 0.469 | 0.185 | 0.039 | 0.041 | 1.319 |
| CVM baseline | paper | 0.388 | 0.479 | 0.186 | 0.040 | 0.037 | 1.210 |
| | ours `cv_acc` | 0.390 | 0.463 | 0.185 | 0.040 | 0.037 | 1.178 |
| Deterministic GAT | paper | 0.388 | 0.477 | 0.184 | 0.039 | 0.038 | 1.355 |
| | ours `gat_det` (mc_noise on, as shipped) | 0.390 | 0.462 | 0.184 | 0.039 | 0.038 | 1.297 |
| | ours `gat_det_nonoise` (**mc_noise=False**) | 0.390 | 0.462 | 0.184 | 0.040 | 0.038 | **1.209** |
| Stochastic GAT | paper | 0.388 | 0.477 | 0.183 | 0.048 | 0.033 | 1.210 |
| | ours `gat_stoch` (as shipped) | 0.391 | 0.463 | 0.180 | 0.048 | 0.034 | 1.159 |
| | ours `gat_stoch_cleanpred` (clean final forecast) | 0.391 | 0.463 | 0.180 | 0.048 | 0.034 | 1.149 |
| (extra) | ours `gat_det_nonoise_sk005` | 0.499 | 0.606 | 0.286 | 0.079 | 0.049 | 1.630 |
| (extra) | ours `static_est`: forecast = stand still at the last SLAM estimate | 0.390 | 0.463 | 0.185 | 0.040 | 0.037 | **1.091** |

Single-agent MLP: not run.

The forecast error is heavy-tailed, so the mean hides most of the story. Per-window Pred. RMSE distribution (`results/summary_all.csv`, `figures/forecast_error_cdf.png`):

| run | mean | median | 90th pct | windows > 5 m | mean, capped at 5 m |
|---|---|---|---|---|---|
| `cv_nokin` | 1.319 | 1.229 | 1.863 | 0.39% | 1.310 |
| `cv_acc` | 1.178 | 1.086 | 1.726 | 0.14% | 1.177 |
| `gat_det` | 1.297 | 1.077 | 1.730 | 0.54% | 1.185 |
| `gat_det_nonoise` | 1.209 | **1.051** | 1.702 | 0.50% | 1.159 |
| `gat_stoch` | 1.159 | 1.090 | 1.640 | 0.04% | 1.157 |
| `gat_stoch_cleanpred` | 1.149 | 1.076 | **1.636** | 0.05% | **1.146** |
| `gat_det_nonoise_sk005` | 1.630 | 1.544 | 2.153 | 0.16% | 1.581 |
| `static_est` (stand still) | **1.091** | **1.021** | **1.587** | **0.00%** | **1.091** |

Reading: our numbers match the paper's pattern row by row. Our Pred. RMSE is consistently 0.02 to 0.06 lower, most likely our test episodes (fresh seeds) or a different weights/data pairing; the SLAM columns agree to about 0.02. The paper's deterministic vs stochastic gap (1.355 vs 1.210) is reproduced as 1.297 vs 1.159.

## 3. Horizon: 10 steps reproduces the table, 20 does not

`evaluate_episode` defaults to `prediction_horizon=10` (`evaluate.py:184`) and `main_eval_gat_parallel.py:78` passes 10. The paper caption says "20 steps, 2.0 s". We ran both:

| Pred. RMSE (mean / median) | paper | ours h10 | ours h20 |
|---|---|---|---|
| No L_kin (`cv_nokin`) | 1.338 | 1.319 / 1.229 | 1.901 / 1.837 |
| CVM (`cv_acc`) | 1.210 | 1.178 / 1.086 | 1.612 / 1.562 |
| Deterministic GAT (`gat_det`) | 1.355 | 1.297 / 1.077 | 6.715 / 1.500 |
| same, mc_noise=False | | 1.209 / 1.051 | 4.511 / 1.491 |
| Stochastic GAT (`gat_stoch`) | 1.210 | 1.159 / 1.090 | 1.896 / 1.558 |
| stand still (`static_est`) | | 1.091 / 1.021 | 1.385 / 1.355 |

Only horizon 10 matches the table. The "20" in the caption is most likely the SLAM window W=20 (the CSV names in the code say `horizon20` for the same reason, `main_eval_gat.py:37`, `main_eval_gat_parallel.py:21`). With the 0.11 s data step (finding F1), 10 steps are 1.1 s, not 2.0 s. At 20 steps the deterministic GAT means blow up (2.3% of windows above 5 m), and the stochastic GAT mean is pulled up the same way (median 1.558 vs mean 1.896).

## 4. The mc_noise claim (point 7)

**Claim verified.** Every forward call of the GAT in the repo:

| call | mc_noise | effect |
|---|---|---|
| `models/multi_agent_model.py:81` | default `True` | |
| `slam/nn_dynamic_slam.py:74` | `True` (explicit) | stochastic MC samples, intended |
| `slam/nn_dynamic_slam.py:84` | default, so `True` | the "deterministic" prior over the window is one noisy rollout |
| `slam/nn_dynamic_slam.py:212` | default, so `True` | the final forecast (Pred. RMSE, and what would go to the MPC) is one noisy rollout, in both modes |
| `trainer.py:31` | default, so `True` | training adds N(0, 0.05^2) to the output before the MSE. Unbiased, only gradient noise, probably not intended |
| `controllers/eval_gat_mpc.py:196` | default, so `True` | then adds its own perturbation on top (`:200`, `SIGMA_PERTURB=0.03`): noise is injected twice |

Also: `evaluate_episode` never passes `stochastic` (`evaluate.py:216-218`), so the shipped scripts can only run the stochastic variant. The paper's deterministic row needs a code edit we cannot see. Our `gat_det` flips that one default and reproduces the row.

The change, without touching the repo (from `scripts/run_eval.py`):

```python
class GATNoNoise(SimpleGATPredictor):
    # mc_noise=False on every call, also where nn_dynamic_slam passes True
    def forward(self, history_positions, num_steps, mc_noise=True):
        return super().forward(history_positions, num_steps, mc_noise=False)

class GATCleanDefault(SimpleGATPredictor):
    # only flips the default: explicit mc_noise=True (stochastic MC loop) still noisy
    def forward(self, history_positions, num_steps, mc_noise=False):
        return super().forward(history_positions, num_steps, mc_noise=mc_noise)

class DeterministicSLAM(NeuralDynamicSLAM):
    # evaluate_episode never passes stochastic, so the shipped default (True) always runs
    def forward(self, *args, **kwargs):
        kwargs.setdefault("stochastic", False)
        return super().forward(*args, **kwargs)
```

Equivalent in-place edit, for reference: `models/multi_agent_model.py:81` `mc_noise=True` -> `mc_noise=False` (and for `gat_det`, `slam/nn_dynamic_slam.py:26` `stochastic=True` -> `stochastic=False`).

Result (horizon 10, same seeds, same observation noise):

| | Pred. RMSE mean | median | windows > 5 m |
|---|---|---|---|
| deterministic, mc_noise on (what the code runs) | 1.297 | 1.077 | 0.54% |
| deterministic, mc_noise=False | 1.209 | 1.051 | 0.50% |
| stochastic, as shipped | 1.159 | 1.090 | 0.04% |
| stochastic, clean final forecast only | 1.149 | 1.076 | 0.05% |

- Removing the noise closes about two thirds of the deterministic vs stochastic gap in our runs (0.138 -> 0.050). SLAM metrics do not move.
- The rest of the gap is the 0.5% exploding windows. Without them the clean deterministic GAT is as good as or better than the stochastic one.
- For the stochastic variant the noisy final forecast (`nn_dynamic_slam.py:212`) costs only 0.01: its SLAM estimate of the last frames is smooth enough that the noise does not get amplified much.
- Why the noise hurts so much: the GAT amplifies its own injected velocity noise about 100x in variance within 5 steps (section 5a). A single noisy rollout is therefore a poor "deterministic" forecast.

What the paper calls the deterministic GAT's "argmax problem" (jittery, diverging forecasts, Fig. 4a) is, in this code, mostly (a) the injected noise and (b) rare exploding rollouts from a weak prior on jagged SLAM estimates (`figures/panel_median_*.png` shows the jagged estimates under the deterministic prior, `figures/panel_worst_ep205_win19.png` an explosion).

## 5. The two smaller points (point 8)

### 5a. N=5 samples, diagonal variance, sigma_kin^2 floor

Code: `nn_dynamic_slam.py:68` (N=5), `:79-80` (per-axis variance via `torch.var`, no covariance, `+ sigma_kin**2`), `:172` (`var * dt^2`), `:179` (squared error divided by that).

- **Diagonal only and N=5: true.** Paper Eq. 18 is a full sample covariance; the code keeps per-axis variances. With N=5 the variance estimate itself has a relative standard error of about 70% (chi-square with 4 dof).
- **"The floor dwarfs the noise variance": true only at the first step, and misleading.** Measured on 16,520 agent-windows (`figures/mc_variance_growth.png`, `scripts/plot_mc_variance.py`): the MC velocity variance is 0.0025 at rollout step 1 (exactly the injected 0.05^2), but the GAT feeds the noise back through its own velocity history and amplifies it: 0.031 at step 2, 0.117 at step 3, 0.22 at step 5, 0.35 at step 10, 0.44 median / 1.36 mean at step 20 (heavy tail). So by step 5 the MC term is as large as the floor (0.25 at sigma_kin=0.5) and over the window it is about 58% of the total variance (97% at sigma_kin=0.1). The "adaptive stiffness" exists, but it seems to reflect mostly how unstable the network's own rollout is, rather than how ambiguous the social situation is.
- **The two factors differ in units by 100x.** The stochastic factor is `err^2 / ((var + sigma_kin^2) * dt^2)`, the deterministic one `err^2 / sigma_kin^2` (`:190`). At sigma_kin=0.5 and dt=0.1 that is weight 400 vs 4 per m^2 before the MC term: the stochastic prior is up to 100x stiffer. Paper Eq. 19/20 leave this scaling open. Making the deterministic prior equally stiff does not reproduce the stochastic result (TL;DR 6): the variance term matters.
- Side note: the deterministic factor is not masked to observed steps (`:189-190`), the stochastic one is (`:183-184`).

### 5b. A new pedestrian gets an all-zero history

- **In the evaluation pipeline: no, it gets a standing copy of its own first position.** `data_processor.py:105-112`: if a pedestrian has no history before the window, its first known position is repeated H=5 times; with a short history the first entry is repeated (`:114-116`). The all-zero branch in `nn_dynamic_slam.py:62-64` is never reached through `DataProcessor` (0 of 21,036 agent-windows checked). Zeros only appear if `lm_history=None` is passed (`:56`), which none of the shipped eval scripts do.
- The effect is the same in spirit: 4.3% of agent-windows get a fully static history, and the GAT then predicts 0.011 m/s for them vs 0.90 m/s for the rest (`results/check_variance_and_history.txt`). A pedestrian that just entered is assumed to stand for the first window.
- **Bigger issue found on the way: the history is ground truth.** `data_processor.py:101-103` builds `lm_history` from the true pedestrian positions. Paper Eq. 4 says the history comes from the solver's previous MAP estimates. So the GAT prior over each window starts from perfect positions. With estimated histories, as the paper describes, the GAT rows would probably be worse; we did not test it.

## 6. Other findings

- **F1, time step.** The generator writes a record when `hold_time >= 0.1`, accumulating 0.01 in floating point (`data_generator.py:194`, `:224`). Ten additions give 0.0999..., so a record is written every 11 physics steps: the data step is 0.11 s (also in the authors' own `data/mock_data.csv`; robot displacement per record = `u_v * 0.11` exactly). Training and SLAM use dt=0.1 (`train.py:46`, `train.py:82`, `main_eval_gat_parallel.py:16`). `DataProcessor` even defaults to `dt=0.11` (`data_processor.py:6`), but that value is never used. Consequences: the odometry factor integrates 10% too little distance, the "1.0 s" forecast is really 1.1 s, and GAT velocities are 10% too high (self-consistent inside the GAT, since training used the same 0.1). The mismatch is real but it is not what limits the robot estimate: rerunning `cv_acc` with SLAM dt=0.11 changes robot RMSE only from 0.390 to 0.387 (Pred. RMSE 1.178 -> 1.179; `results/cv_acc_h10_s0_dt0.11_summary.json`).
- **F2, robot metrics do not depend on the method.** Robot RMSE is 0.390 to 0.391 for every variant except the over-stiff `gat_det_nonoise_sk005`. The pedestrian prior barely touches the robot estimate in this setup.
- **F5, the optimizer makes the robot estimate worse.** On the first 100 test episodes (3,565 windows, same noise seeds; `scripts/check_odometry_only.py`, `results/check_odometry_only.txt`): odometry dead-reckoning alone gives robot RMSE 0.103 (dt=0.1) or 0.027 (dt=0.11); the optimised `cv_acc` SLAM gives 0.386 on the same windows. The odometry factor alone is consistent with the initial guess, so the degradation comes from the optimisation. Likely cause, not tested: plain Adam at a fixed lr of 0.05 for 100 steps with no convergence check (`nn_dynamic_slam.py:124-193`). Adam's step is roughly lr regardless of the gradient size, so even a near-perfect initial guess gets moved at the 0.05 m scale per step. The paper's headline robot accuracy therefore says more about the solver than about the factors.
- **F3, the mean Pred. RMSE is a tail statistic.** In 0.5% of windows the deterministic GAT forecasts explode to more than 5 m error in about 1 s (see `figures/panel_worst_ep205_win19.png`: all pedestrians predicted to run 20 m to the left). Medians tell a different story than the means (table above).
- **F4, landmark init and solver.** Every pedestrian is initialised at its first observation for all W+1 frames (`nn_dynamic_slam.py:110-119`), and Adam with lr 0.05 for 100 steps moves each coordinate at most about 0.05 per step. A pedestrian walking 3 m in a window is near that limit, so the last frames (the ones the forecast uses) may not converge.
- `main_eval_gat_parallel.py:20` hardcodes `cuda:3`, `main_eval_gat.py:29` `cuda:2`, `train.py:41` `cuda:2`: on a single-GPU machine these fail if CUDA is visible. `CVDynamicSLAM` hardcodes `device = "cpu"` (`cv_dynamic_slam.py:23`).

## 7. Deviations from the paper setup

- Fresh data: same generator and README settings, our seeds. The authors' data and split are not published (only a one-episode `mock_data.csv`), so episode-level numbers differ.
- No retraining; shipped `gat_best.pth` used. We do not know which data it was trained on.
- Single-agent MLP row not run (out of scope).
- Seeded per-episode noise instead of unseeded.
- Single seed (0) for the observation noise; the window-level spread is in the CSVs.

## 8. Files

- `scripts/`: everything written for this run (`gen_seeded.py`, `gen_all.sh`, `merge_shards.py`, `run_eval.py`, `make_cv_acc.sh` (builds `cv_dynamic_slam_acc.py` from upstream), `run_all.sh`, `run_extra.sh`, `summarize.py`, `check_variance_and_history.py`, `check_odometry_only.py`, `plot_mc_variance.py`, `plot_error_cdf.py`, `make_window_plots.py`, `compose_panels.py`, `make_animation.py`, `make_animation_simple.py`).
- `results/`: per-window CSVs, summaries, logs, `summary_all.csv` / `summary_all.txt`.
- `figures/`: see EXPLAINER.md, section 5.
