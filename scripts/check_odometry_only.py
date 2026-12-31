# robot RMSE of plain odometry dead-reckoning (the SLAM init, nn_dynamic_slam.py:100-107) vs the optimised SLAM result
import os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_eval import REPO, WINDOW_SIZE, DT, HISTORY_LEN
from data_processor import DataProcessor

D = os.path.expanduser("~/dynoslam")
dp = DataProcessor(os.path.join(REPO, "data/data_test.csv"), window_size=WINDOW_SIZE, dt=DT, history_len=HISTORY_LEN)
eps = dp.df["episode"].unique()[:100]
res = {0.1: [], 0.11: []}
for ep in eps:
    np.random.seed(ep)  # same noise as run_eval.py --seed 0
    for w in dp.get_episode_windows(ep):
        true = np.array(w["true_trajectory"])[:, :2]
        for dt in res:
            p = np.array(w["init_robot_pose"], dtype=float)
            est = [p[:2].copy()]
            for v, om in w["odometry"]:
                p = np.array([p[0] + v * np.cos(p[2]) * dt, p[1] + v * np.sin(p[2]) * dt, p[2] + om * dt])
                est.append(p[:2].copy())
            res[dt].append(np.sqrt(np.mean(np.sum((np.array(est) - true) ** 2, axis=1))))
slam = pd.read_csv(os.path.join(D, "results/cv_acc_h10_s0_windows.csv"))
slam = slam[slam.episode.isin(eps)]
print(f"{len(res[0.1])} windows from {len(eps)} episodes")
print(f"odometry only, dt=0.1 : robot RMSE {np.mean(res[0.1]):.3f}")
print(f"odometry only, dt=0.11: robot RMSE {np.mean(res[0.11]):.3f}")
print(f"cv_acc SLAM (optimised, dt=0.1), same windows: {slam.robot_rmse.mean():.3f}")
