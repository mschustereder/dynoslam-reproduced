# one test episode as a GIF: per sliding window, CV (with accel factor) vs stochastic GAT SLAM and their 10-step forecasts
import os, pickle, sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_eval import REPO, build, WINDOW_SIZE, DT, HISTORY_LEN
from data_processor import DataProcessor

D = os.path.expanduser("~/dynoslam")
EP, HOR, NMC = int(sys.argv[1]), 10, 20
torch.set_num_threads(1)
dp = DataProcessor(os.path.join(REPO, "data/data_test.csv"), window_size=WINDOW_SIZE, dt=DT, history_len=HISTORY_LEN)
np.random.seed(EP); torch.manual_seed(EP)
windows = dp.get_episode_windows(EP)
cv_slam, gat_slam = build("cv_acc"), build("gat_stoch")
gat = gat_slam.predictor
ep_df = dp.df[dp.df.episode == EP]
times = np.sort(ep_df.time.unique())
robot = ep_df[ep_df.agent_type == "robot"].sort_values("time")
goal = robot[["goal_x", "goal_y"]].values[0]


def rollout(hist, start, mc):
    with torch.no_grad():
        v = gat(hist, num_steps=HOR, mc_noise=mc)  # [M, HOR, 2]
    return start.unsqueeze(1) + torch.cumsum(v * DT, dim=1)


frames = []
for i, w in enumerate(windows):
    obs = [[{"lm_id": o["lm_id"], "range": torch.tensor(o["range"], dtype=torch.float32),
             "bearing": torch.tensor(o["bearing"], dtype=torch.float32)} for o in s] for s in w["observations"]]
    args = (torch.tensor(w["init_robot_pose"], dtype=torch.float32), torch.tensor(w["odometry"], dtype=torch.float32), obs)
    _, lm_cv, pred_cv = cv_slam(*args, lm_history=w["lm_history"], num_epochs=100, prediction_horizon=HOR)
    rp, lm_g, pred_g = gat_slam(*args, lm_history=w["lm_history"], num_epochs=100, prediction_horizon=HOR)
    ids = sorted({o["lm_id"] for s in w["observations"] for o in s})
    if not ids:
        continue
    hist = lm_g[-HISTORY_LEN:].transpose(0, 1)  # as nn_dynamic_slam.py:203-209 (W+1 >= H)
    mc = torch.stack([rollout(hist, lm_g[-1], True) for _ in range(NMC)]).numpy()  # [NMC, M, HOR, 2]
    clean = rollout(hist, lm_g[-1], False).numpy()
    fut_t = times[times > w["end_time"]][:HOR]
    gt = {k: ep_df[(ep_df.agent_id == k) & (ep_df.agent_type == "pedestrian") & ep_df.time.isin(fut_t)].sort_values("time")[["x", "y"]].values for k in ids}
    err = lambda P: np.sqrt(np.mean(np.concatenate([np.sum((P[j][:len(gt[k])] - gt[k]) ** 2, axis=1) for j, k in enumerate(ids) if len(gt[k])]))) if len(fut_t) else np.nan
    frames.append(dict(t=w["end_time"], ids=ids, true_lm=w["true_landmarks"], est=lm_g[-1].numpy(), robot_true=np.array(w["true_trajectory"])[:, :2],
                       robot_est=rp[:, :2].numpy(), cv=np.stack([pred_cv[k].numpy() for k in ids]), shipped=np.stack([pred_g[k].numpy() for k in ids]),
                       mc=mc, clean=clean, gt=gt, e_cv=err(np.stack([pred_cv[k].numpy() for k in ids])), e_clean=err(clean),
                       e_mean=err(mc.mean(0)), e_shipped=err(np.stack([pred_g[k].numpy() for k in ids]))))
    print(i, flush=True)

with open(os.path.join(D, f"figures/animation/frames_{EP}.pkl"), "wb") as fh:
    pickle.dump(frames, fh)

allxy = ep_df[["x", "y"]].values
lo, hi = allxy.min(0) - 1, allxy.max(0) + 1
fig, ax = plt.subplots(figsize=(8, 8))


def draw(f):
    ax.clear()
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect("equal"); ax.grid(alpha=0.3)
    full = robot[robot.time <= f["t"]][["x", "y"]].values
    ax.plot(full[:, 0], full[:, 1], "b-", lw=1, alpha=0.4)
    ax.plot(f["robot_true"][:, 0], f["robot_true"][:, 1], "b-", lw=2, label="robot, true (window)")
    ax.plot(f["robot_est"][:, 0], f["robot_est"][:, 1], "r--", lw=1.5, label="robot, SLAM estimate")
    ax.plot(*goal, "r*", ms=14, label="robot goal")
    for j, k in enumerate(f["ids"]):
        past = np.array([s[k] for s in f["true_lm"] if k in s])
        ax.plot(past[:, 0], past[:, 1], "g-", lw=1, alpha=0.5)
        for s in range(f["mc"].shape[0]):
            ax.plot(f["mc"][s, j, :, 0], f["mc"][s, j, :, 1], color="purple", lw=0.6, alpha=0.25)
        ax.plot(f["clean"][j, :, 0], f["clean"][j, :, 1], color="purple", lw=2)
        ax.plot(f["cv"][j, :, 0], f["cv"][j, :, 1], color="orange", lw=2, ls="--")
        if len(f["gt"][k]):
            ax.plot(f["gt"][k][:, 0], f["gt"][k][:, 1], color="c", lw=2, ls="-.")
        ax.plot(*f["est"][j], "go", ms=5)
    for lab, kw in [("pedestrian past (true) / SLAM estimate", dict(color="g")), ("GAT 20 MC rollouts (mc_noise=True)", dict(color="purple", alpha=0.3, lw=0.6)),
                    ("GAT clean rollout (mc_noise=False)", dict(color="purple", lw=2)), ("CV forecast", dict(color="orange", ls="--", lw=2)),
                    ("true future", dict(color="c", ls="-.", lw=2))]:
        ax.plot([], [], label=lab, **kw)
    ax.legend(loc="upper left", fontsize=7)
    ax.set_title(f"test episode {EP}, t={f["t"]:.2f}s, forecast 10 steps (1.1 s real)\nRMSE  CV {f["e_cv"]:.2f} | GAT clean {f["e_clean"]:.2f} | GAT MC mean {f["e_mean"]:.2f} | GAT as shipped (1 noisy) {f["e_shipped"]:.2f}", fontsize=9)


out = os.path.join(D, f"figures/animation/episode_{EP}")
anim = FuncAnimation(fig, draw, frames=frames, interval=250)
anim.save(out + ".gif", writer=PillowWriter(fps=4), dpi=90)
draw(frames[len(frames) // 2]); fig.savefig(out + "_mid_frame.png", dpi=150, bbox_inches="tight")
m = lambda key: np.nanmean([f[key] for f in frames])
print(f"episode {EP}: mean forecast RMSE over {len(frames)} windows: CV {m("e_cv"):.3f}, GAT clean {m("e_clean"):.3f}, GAT MC mean {m("e_mean"):.3f}, GAT shipped {m("e_shipped"):.3f}")
