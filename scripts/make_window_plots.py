# the plotting path of main_eval_gat.py (its commented evaluate_episode(..., plot_window_idx=6) calls), per variant
import os, sys
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_eval import REPO, build, WINDOW_SIZE, DT, HISTORY_LEN
from data_processor import DataProcessor
from evaluate import evaluate_episode

D = os.path.expanduser("~/dynoslam")
torch.set_num_threads(1)
dp = DataProcessor(os.path.join(REPO, "data/data_test.csv"), window_size=WINDOW_SIZE, dt=DT, history_len=HISTORY_LEN)
cv = pd.read_csv(os.path.join(D, "results/cv_nokin_h10_s0_windows.csv"))
MODE = sys.argv[1]  # worst: window where CV is worst; median: window closest to the episode median
for ep in [int(e) for e in sys.argv[2:]]:
    e = cv[cv.episode == ep]
    e = e[e.window <= e.window.max() - 10]  # full 10-step future left
    if MODE == "worst":
        win = int(e.sort_values("prediction_rmse").iloc[-1].window)
    else:
        win = int(e.iloc[(e.prediction_rmse - e.prediction_rmse.median()).abs().argsort().iloc[0]].window)
    for v in ["cv_nokin", "cv_acc", "gat_det", "gat_det_nonoise", "gat_stoch"]:
        np.random.seed(ep); torch.manual_seed(ep)  # same seeds as run_eval.py --seed 0
        evaluate_episode(build(v), dp, episode_id=ep, num_epochs=100, plot_window_idx=win, prediction_horizon=10,
                         save_prefix=os.path.join(D, f"figures/windows/{MODE}_{v}"))
