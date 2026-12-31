# simpler re-render of the episode GIF from the saved frames: CV vs GAT forecast only, 1 frame per second
import os, pickle, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

D = os.path.expanduser("~/dynoslam/figures/animation")
EP = int(sys.argv[1])
frames = pickle.load(open(os.path.join(D, f"frames_{EP}.pkl"), "rb"))

pts = np.concatenate([np.concatenate([f["est"], f["robot_true"], f["cv"].reshape(-1, 2), f["clean"].reshape(-1, 2)]) for f in frames])
lo, hi = np.percentile(pts, 1, axis=0) - 1.5, np.percentile(pts, 99, axis=0) + 1.5
fig, ax = plt.subplots(figsize=(7, 7.6))


def draw(f):
    ax.clear()
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect("equal")
    ax.grid(alpha=0.2); ax.set_xticklabels([]); ax.set_yticklabels([])
    ax.plot(f["robot_true"][:, 0], f["robot_true"][:, 1], color="#1f4e9c", lw=2)
    ax.plot(*f["robot_true"][-1], "s", color="#1f4e9c", ms=9)
    for j, k in enumerate(f["ids"]):
        if k in f["true_lm"][-1]:
            g = np.vstack([np.asarray(f["true_lm"][-1][k])[None], f["gt"][k]])
            ax.plot(g[:, 0], g[:, 1], color="0.55", lw=3, alpha=0.7)
            ax.plot(*g[0], "o", color="0.35", ms=6)
        ax.plot(f["cv"][j, :, 0], f["cv"][j, :, 1], color="#e08a00", lw=1.8)
        ax.plot(*f["cv"][j, 0], "o", color="#e08a00", ms=4)
        c = np.vstack([f["est"][j][None], f["clean"][j]])
        ax.plot(c[:, 0], c[:, 1], color="#7b3fa0", lw=1.8)
        ax.plot(*c[0], "o", color="#7b3fa0", ms=4)
    for lab, kw in [("robot", dict(color="#1f4e9c", marker="s", lw=2)), ("pedestrian now (true) and next 1.1 s", dict(color="0.55", marker="o", lw=3)),
                    ("constant velocity: SLAM estimate + forecast", dict(color="#e08a00", marker="o", ms=4, lw=1.8)),
                    ("GAT: SLAM estimate + forecast", dict(color="#7b3fa0", marker="o", ms=4, lw=1.8))]:
        ax.plot([], [], label=lab, **kw)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, fontsize=9, frameon=False)
    ax.set_title(f"episode {EP}, t = {f['t']:.1f} s\nforecast error: constant velocity {f['e_cv']:.2f} m, GAT {f['e_clean']:.2f} m", fontsize=11)


seq = frames + [frames[-1]] * 2
anim = FuncAnimation(fig, draw, frames=seq)
fig.subplots_adjust(left=0.03, right=0.97, top=0.9, bottom=0.12)
anim.save(os.path.join(D, f"episode_{EP}_simple.gif"), writer=PillowWriter(fps=1), dpi=80)
draw(frames[len(frames) // 2]); fig.savefig(os.path.join(D, f"episode_{EP}_simple_mid.png"), dpi=100)
print(EP, len(frames))
