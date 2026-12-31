# per-window forecast error, empirical CDF per variant (horizon 10): medians vs tails
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = os.path.expanduser("~/dynoslam")
RUNS = [("cv_acc", "CVM baseline", "#257de0"), ("gat_det", "deterministic GAT (mc_noise on)", "#f47230"),
        ("gat_det_nonoise", "deterministic GAT, mc_noise=False", "#00b894"), ("gat_stoch", "stochastic GAT", "#f2a600"),
        ("static_est", "stand still at last estimate", "#ee7fac")]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8))
for tag, name, c in RUNS:
    f = os.path.join(D, f"results/{tag}_h10_s0_windows.csv")
    if not os.path.exists(f):
        continue
    p = np.sort(pd.read_csv(f)["prediction_rmse"].dropna().to_numpy())
    y = np.arange(1, len(p) + 1) / len(p)
    lab = f"{name}: mean {p.mean():.2f}, median {np.median(p):.2f}"
    a1.plot(p, y, color=c, lw=2, label=lab)
    a2.plot(p, 1 - y, color=c, lw=2, label=lab)
a1.set_xlim(0, 3); a1.set_ylim(0, 1); a1.set_xlabel("forecast RMSE per window [m] (10 steps = 1.1 s)"); a1.set_ylabel("share of windows")
a1.set_title("bulk: share of windows with error <= x", fontsize=10)
a2.set_xscale("log"); a2.set_yscale("log"); a2.set_xlim(1, 60); a2.set_ylim(1e-4, 1)
a2.set_xlabel("forecast RMSE per window [m], log"); a2.set_ylabel("share of windows with error > x, log")
a2.set_title("tail: rare exploding forecasts drive the mean", fontsize=10)
for a in (a1, a2):
    a.grid(alpha=0.25, which="both", color="#999999", lw=0.5)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
a1.legend(fontsize=8, frameon=False, loc="lower right")
fig.suptitle("Pred. RMSE per SLAM window, 500 test episodes, 23,117 windows", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(D, "figures/forecast_error_cdf.png"), dpi=150)
