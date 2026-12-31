# parallel eval over data_test.csv using the repo modules unchanged; variants are wrappers, see VARIANTS
import argparse, json, os, sys, time
import multiprocessing as mp
import numpy as np
import pandas as pd
import torch

REPO = os.path.expanduser("~/dynoslam/dynoslam")
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_processor import DataProcessor
from evaluate import evaluate_episode
from slam.cv_dynamic_slam import CVDynamicSLAM
from slam.nn_dynamic_slam import NeuralDynamicSLAM
from models.multi_agent_model import SimpleGATPredictor

WINDOW_SIZE, HISTORY_LEN, DT = 20, 5, 0.1  # as in main_eval_gat_parallel.py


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


VARIANTS = {
    # name: (slam kind, predictor class, sigma_kin)
    "cv_nokin": ("cv", None, None),            # CVDynamicSLAM as shipped (accel factor commented out)
    "cv_acc": ("cv_acc", None, None),          # same with the accel factor restored, sigma_acc=0.5
    "gat_stoch": ("stoch", SimpleGATPredictor, 0.5),      # main_eval_gat_parallel.py as shipped
    "gat_stoch_cleanpred": ("stoch", GATCleanDefault, 0.5),
    "gat_det": ("det", SimpleGATPredictor, 0.5),          # stochastic=False, mc_noise default (True)
    "gat_det_nonoise": ("det", GATNoNoise, 0.5),          # stochastic=False, mc_noise=False everywhere
    "gat_det_nonoise_sk005": ("det", GATNoNoise, 0.05),   # same stiffness as the stochastic floor
    "static_est": ("static", None, None),     # cv_acc SLAM, forecast = pedestrian stands still at its last estimate
}

_dp = None
_slam = None


def build(variant, dt=DT):
    kind, pred_cls, sigma_kin = VARIANTS[variant]
    if kind == "cv":
        return CVDynamicSLAM(window_size=WINDOW_SIZE, dt=dt, sigma_acc=0.5)
    if kind == "cv_acc":
        from cv_dynamic_slam_acc import CVDynamicSLAMAcc
        return CVDynamicSLAMAcc(window_size=WINDOW_SIZE, dt=dt, sigma_acc=0.5)
    if kind == "static":
        from cv_dynamic_slam_acc import CVDynamicSLAMAcc

        class StaticForecast(CVDynamicSLAMAcc):
            def forward(self, *args, prediction_horizon=10, **kwargs):
                poses, lms, preds = super().forward(*args, prediction_horizon=prediction_horizon, **kwargs)
                ids = sorted(preds)  # same order as the landmark columns
                return poses, lms, {k: lms[-1, i].repeat(prediction_horizon, 1) for i, k in enumerate(ids)}

        return StaticForecast(window_size=WINDOW_SIZE, dt=dt, sigma_acc=0.5)
    gat = pred_cls(history_len=HISTORY_LEN, dt=DT, hidden_dim=64, interaction_radius=5.0)
    gat.load_state_dict(torch.load(os.path.join(REPO, "weights/gat_best.pth"), map_location="cpu", weights_only=True))
    gat.eval()
    slam_cls = DeterministicSLAM if kind == "det" else NeuralDynamicSLAM
    return slam_cls(predictor_model=gat, window_size=WINDOW_SIZE, dt=dt, sigma_kin=sigma_kin)


def init_worker(data_csv, variant, dt):
    global _dp, _slam
    torch.set_num_threads(1)
    _dp = DataProcessor(data_csv, window_size=WINDOW_SIZE, dt=DT, history_len=HISTORY_LEN)
    _slam = build(variant, dt)


def run_episode(args):
    ep_id, seed, horizon = args
    # same seed per episode for every variant: identical odometry/observation noise
    np.random.seed(seed * 100003 + int(ep_id))
    torch.manual_seed(seed * 100003 + int(ep_id))
    res = evaluate_episode(_slam, _dp, episode_id=ep_id, num_epochs=100, plot_window_idx=None, prediction_horizon=horizon)
    return ep_id, res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True, choices=list(VARIANTS))
    p.add_argument("--data", default=os.path.join(REPO, "data/data_test.csv"))
    p.add_argument("--horizon", type=int, default=10)  # default of evaluate_episode and main_eval_gat_parallel.py
    p.add_argument("--workers", type=int, default=11)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dt", type=float, default=DT)  # SLAM dt only; the recorded data step is 0.11 s
    p.add_argument("--max_episodes", type=int, default=None)
    p.add_argument("--outdir", default=os.path.expanduser("~/dynoslam/results"))
    a = p.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    eps = pd.read_csv(a.data, usecols=["episode"])["episode"].unique().tolist()
    if a.max_episodes:
        eps = eps[: a.max_episodes]
    cols = ["robot_rmse", "landmark_rmse", "ate", "rpe_mean", "rpe_std", "sde", "time_ms", "prediction_rmse"]
    rows = []
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.workers, initializer=init_worker, initargs=(a.data, a.variant, a.dt)) as pool:
        for i, (ep_id, res) in enumerate(pool.imap_unordered(run_episode, [(e, a.seed, a.horizon) for e in eps])):
            for w in range(len(res[0])):
                rows.append([ep_id, w] + [res[k][w] for k in range(8)])
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(eps)} episodes, {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows, columns=["episode", "window"] + cols).sort_values(["episode", "window"])
    tag = f"{a.variant}_h{a.horizon}_s{a.seed}" + (f"_dt{a.dt}" if a.dt != DT else "")
    df.to_csv(os.path.join(a.outdir, f"{tag}_windows.csv"), index=False)
    summary = {c: float(np.nanmean(df[c].to_numpy(dtype=float))) for c in cols}
    summary.update(variant=a.variant, dt=a.dt, horizon=a.horizon, seed=a.seed, episodes=len(eps), windows=len(df),
                   wall_s=round(time.time() - t0, 1))
    with open(os.path.join(a.outdir, f"{tag}_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
