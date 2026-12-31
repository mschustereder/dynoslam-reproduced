# per-step variance of the 5 MC rollouts (nn_dynamic_slam.py:66-80) vs the injected noise and the sigma_kin^2 floor
import os, sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_eval import REPO, build, WINDOW_SIZE, DT, HISTORY_LEN
from data_processor import DataProcessor

D = os.path.expanduser("~/dynoslam")
torch.set_num_threads(1)
np.random.seed(0); torch.manual_seed(0)
dp = DataProcessor(os.path.join(REPO, "data/data_test.csv"), window_size=WINDOW_SIZE, dt=DT, history_len=HISTORY_LEN)
gat = build("gat_stoch").predictor

V5, V50 = [], []
for ep in dp.df["episode"].unique()[:30]:
    for w in dp.get_episode_windows(ep):
        ids = sorted({o["lm_id"] for s in w["observations"] for o in s})
        if not ids:
            continue
        h = torch.stack([w["lm_history"][i] for i in ids])
        with torch.no_grad():
            s5 = torch.stack([gat(h, num_steps=WINDOW_SIZE, mc_noise=True) for _ in range(5)])
            s50 = torch.stack([gat(h, num_steps=WINDOW_SIZE, mc_noise=True) for _ in range(50)])
        V5.append(torch.var(s5, dim=0).mean(-1).numpy())
        V50.append(torch.var(s50, dim=0).mean(-1).numpy())
V5, V50 = np.concatenate(V5), np.concatenate(V50)
k = np.arange(1, WINDOW_SIZE + 1)

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(k, V50.mean(0), "o-", color="purple", label="MC velocity variance, 50 rollouts (mean over agents)")
ax.plot(k, np.median(V5, 0), "s--", color="purple", alpha=0.5, label="same, 5 rollouts as in the code (median)")
ax.axhline(0.05 ** 2, color="gray", ls=":", label="injected noise 0.05$^2$ (multi_agent_model.py:110)")
ax.axhline(0.5 ** 2, color="red", ls="--", label="floor sigma_kin$^2$ = 0.5$^2$ (eval setting)")
ax.axhline(0.1 ** 2, color="red", ls=":", label="floor at sigma_kin = 0.1")
ax.set_yscale("log"); ax.set_xlabel("rollout step inside the SLAM window (x 0.1 s model time)")
ax.set_ylabel("per-axis velocity variance [(m/s)$^2$]"); ax.grid(alpha=0.3, which="both")
ax.set_title(f"GAT feeds its own noise back: variance grows ~100x in 5 steps\n({len(V50)} agent-windows, 30 test episodes)", fontsize=10)
ax.legend(fontsize=7)
fig.savefig(os.path.join(D, "figures/mc_variance_growth.png"), dpi=150, bbox_inches="tight")
for i in [0, 1, 2, 4, 9, 19]:
    print(f"step {i+1}: var50 mean {V50[:, i].mean():.4f} median {np.median(V50[:, i]):.4f}; var5 median {np.median(V5[:, i]):.4f}")
