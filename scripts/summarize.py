# final tables from results/*_windows.csv: means (as the repo computes them) plus forecast-error tails
import glob, os
import numpy as np
import pandas as pd

D = os.path.expanduser("~/dynoslam/results")
PAPER = {"cv_nokin": ("No L_kin", [0.388, 0.485, 0.186, 0.039, 0.041, 1.338]),
         "cv_acc": ("CVM Baseline", [0.388, 0.479, 0.186, 0.04, 0.037, 1.21]),
         "gat_det": ("Deterministic GAT", [0.388, 0.477, 0.184, 0.039, 0.038, 1.355]),
         "gat_stoch": ("Stochastic GAT", [0.388, 0.477, 0.183, 0.048, 0.033, 1.21])}
COLS = ["robot_rmse", "landmark_rmse", "ate", "rpe_mean", "sde", "prediction_rmse"]
rows = []
for f in sorted(glob.glob(os.path.join(D, "*_windows.csv"))):
    tag = os.path.basename(f)[: -len("_windows.csv")]
    df = pd.read_csv(f)
    p = df["prediction_rmse"].dropna()
    r = {"run": tag, **{c: df[c].mean() for c in COLS}, "pred_median": p.median(), "pred_p90": p.quantile(0.9),
         "pred_gt5m_pct": 100 * (p > 5).mean(), "pred_mean_clip5": p.clip(upper=5).mean(), "windows": len(df)}
    rows.append(r)
t = pd.DataFrame(rows).set_index("run")
pd.set_option("display.width", 200)
print(t.round(3).to_string())
print()
print("paper vs reproduced (h10, seed 0)")
for v, (name, vals) in PAPER.items():
    tag = f"{v}_h10_s0"
    if tag in t.index:
        ours = " ".join(f"{t.loc[tag, c]:.3f}" for c in COLS)
        print(f"{name:18s} paper {' '.join(f'{x:.3f}' for x in vals)} | ours {ours}")
t.round(4).to_csv(os.path.join(D, "summary_all.csv"))
