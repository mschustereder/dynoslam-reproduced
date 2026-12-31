# point 8: MC variance vs sigma_kin^2 floor, and how often the window history is a standing copy
import os, sys
import numpy as np
import pandas as pd
import torch

REPO = os.path.expanduser("~/dynoslam/dynoslam")
sys.path.insert(0, REPO)
from data_processor import DataProcessor
from models.multi_agent_model import SimpleGATPredictor

torch.set_num_threads(1)
np.random.seed(0); torch.manual_seed(0)
dp = DataProcessor(os.path.join(REPO, "data/data_test.csv"), window_size=20, dt=0.1, history_len=5)
gat = SimpleGATPredictor(history_len=5, dt=0.1, hidden_dim=64, interaction_radius=5.0)
gat.load_state_dict(torch.load(os.path.join(REPO, "weights/gat_best.pth"), map_location="cpu", weights_only=True))
gat.eval()

eps = dp.df["episode"].unique()[:60]
var_steps, n_hist, n_static, n_missing, speeds_static, speeds_moving = [], 0, 0, 0, [], []
for ep in eps:
    for w in dp.get_episode_windows(ep):
        ids = sorted({o["lm_id"] for s in w["observations"] for o in s})
        if not ids:
            continue
        h = torch.stack([w["lm_history"][i] for i in ids])  # every observed id has a history entry
        n_missing += sum(i not in w["lm_history"] for i in ids)
        static = (h - h[:, :1]).abs().amax(dim=(1, 2)) == 0
        n_hist += len(ids); n_static += int(static.sum())
        with torch.no_grad():
            s = torch.stack([gat(h, num_steps=20, mc_noise=True) for _ in range(5)])  # as nn_dynamic_slam.py:71-77
            v0 = gat(h, num_steps=1, mc_noise=False)[:, 0]
        var_steps.append(torch.var(s, dim=0).mean(dim=-1).numpy())  # [M, 20], per-axis variance
        sp = v0.norm(dim=-1).numpy()
        speeds_static += sp[static.numpy()].tolist(); speeds_moving += sp[~static.numpy()].tolist()

v = np.concatenate(var_steps)
print(f"windows from {len(eps)} episodes, agent-windows {len(v)}")
for k in [0, 4, 9, 19]:
    print(f"step {k+1:2d}: per-axis MC var mean {v[:, k].mean():.5f} median {np.median(v[:, k]):.5f} p95 {np.percentile(v[:, k], 95):.5f}")
print(f"all steps: mean {v.mean():.5f}; noise var 0.05^2={0.05**2}; floor sigma_kin^2 = 0.25 (sigma_kin=0.5 in eval), 0.01..0.25 for 0.1..0.5")
print(f"share of total variance from MC term at sigma_kin=0.5: {v.mean()/(v.mean()+0.25):.4f}; at 0.1: {v.mean()/(v.mean()+0.01):.4f}")
print(f"histories: {n_hist}, all-identical (standing copy) {n_static} ({n_static/n_hist:.3f}), missing->zero branch {n_missing}")
print(f"GAT first-step speed: standing-copy histories mean {np.mean(speeds_static):.3f} m/s, others {np.mean(speeds_moving):.3f} m/s")
