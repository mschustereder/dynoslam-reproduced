# 2x2 panels of the per-window plots (evaluate.plot_window_results output), one per episode
import glob, os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = os.path.expanduser("~/dynoslam/figures")
TITLES = {"cv_acc": "CVM baseline (accel factor restored)", "gat_det": "deterministic GAT as the code runs it (mc_noise on)",
          "gat_det_nonoise": "deterministic GAT, mc_noise=False", "gat_stoch": "stochastic GAT (shipped default)"}
for f in sorted(glob.glob(os.path.join(D, "windows/*_gat_stoch_ep*_win*.png"))):
    mode, ep, win = re.search(r"windows/(\w+?)_gat_stoch_ep(\d+)_win(\d+)", f).groups()
    fig, axs = plt.subplots(2, 2, figsize=(14, 14))
    for ax, v in zip(axs.flat, TITLES):
        ax.imshow(plt.imread(os.path.join(D, f"windows/{mode}_{v}_ep{ep}_win{win}.png")))
        ax.set_title(TITLES[v], fontsize=12); ax.axis("off")
    fig.suptitle(f"test episode {ep}, window {win} ({mode} CV window): purple = forecast, cyan = true future, orange = SLAM estimate", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(D, f"panel_{mode}_ep{ep}_win{win}.png"), dpi=110)
    plt.close(fig)
    print(mode, ep, win)
