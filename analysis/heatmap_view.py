"""Where does the keypoint encoder look? Draws the softmax maps p_k of a drq_kp / drq_kp_ssl run.

Two figures per run, from one evaluation episode:
  heatmaps_<run>       the K maps p_k on ONE frame, each with its keypoint mu_k (white dot). Colours are
                       scaled per map, so maps can be compared in shape, not in height.
  heatmaps_mean_<run>  mean over k of p_k on 6 frames: the network's overall focus.

Printed per map: the share of its probability on the robot's body (random expectation = the body's
share of the map area), and its spread (0 = one point, 0.82 = uniform).
A map shows where the encoder READS from, not which places the Q-value depends on.

  cd analysis && python heatmap_view.py D:/drl2_runs/drq_kp_ssl/cheetah-run/seed1 [--ckpt ckpt_0.pt] [--policy-ckpt final.pt]

Written by AI agent (see docs/PROVENANCE.md).
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import FIG_DIR, load_agent
from keypoint_view import body_mask, to_pixels

# Map cell i is centred on pixel 2i + 7 and is 2 pixels wide, so the 35 cells cover pixels 6 to 76.
EXTENT = (6, 76, 76, 6)


def overlay(ax, img, p, mu=None):
    ax.imshow(img.mean(-1), cmap="gray", vmin=0, vmax=255)
    side = int(round(p.size ** 0.5))
    ax.imshow(p.reshape(side, side), cmap="inferno", alpha=0.6, extent=EXTENT, vmin=0, interpolation="nearest")
    if mu is not None:
        ax.scatter(*mu, c="white", s=22, edgecolors="black", linewidths=0.8)
    ax.set_xlim(-0.5, 83.5)
    ax.set_ylim(83.5, -0.5)
    ax.axis("off")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--ckpt", default="final.pt")
    ap.add_argument("--policy-ckpt", help="checkpoint that acts (default: --ckpt)")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()
    run = Path(args.run_dir)
    agent, cfg, make_eval_env = load_agent(run, args.ckpt)
    actor = load_agent(run, args.policy_ckpt)[0] if args.policy_ckpt else agent
    enc, env = agent.critic.encoder, make_eval_env(args.seed)
    grid = enc.grid.numpy()
    show = list(np.linspace(5, args.steps - 1, 6).astype(int))
    obs, shots, on_body, area, spread = env.reset(), [], [], [], []
    for t in range(args.steps):
        with torch.no_grad():
            mu, p, _ = enc.keypoints(agent.preprocess(obs).unsqueeze(0))
        mu, p = mu[0, -1].numpy(), p[0, -1].numpy()                      # newest frame: (K, 2), (K, N)
        cells = body_mask(env)[7:76:2, 7:76:2].flatten()                 # body mask at the cell centres
        on_body.append(p[:, cells].sum(1))
        area.append(cells.mean())
        spread.append(np.sqrt(np.clip(p @ (grid ** 2).sum(1) - (mu ** 2).sum(1), 0, None)))
        if t in show:
            shots.append((t, obs[-3:].transpose(1, 2, 0), p, to_pixels(mu)))
        obs, *_ = env.step(actor.act(obs, sample=False))
    on_body, spread = np.mean(on_body, 0), np.mean(spread, 0)
    print(f"{cfg['method']} {cfg['task']} {run.name} {args.ckpt}: {100 * on_body.mean():.0f}% of the heat on the body, "
          f"{100 * np.mean(area):.0f}% expected at random; mean spread {spread.mean():.2f}")
    print("on body:", " ".join(f"{x:.2f}" for x in on_body))
    print("spread: ", " ".join(f"{x:.2f}" for x in spread))

    title = f"{cfg['method']}, {cfg['task']}, {run.name}, {args.ckpt}"
    stem = f"{cfg['method']}_{cfg['task']}_{run.name}" + ("" if args.ckpt == "final.pt" else f"_{Path(args.ckpt).stem}")
    t, img, p, px = shots[2]
    fig1, axes = plt.subplots(2, 8, figsize=(14, 4.2), dpi=130)
    for k, ax in enumerate(axes.flat):
        overlay(ax, img, p[k], px[k])
        ax.set_title(f"k={k}: {100 * on_body[k]:.0f}% on body", fontsize=8)
    fig1.suptitle(f"Heatmaps p_k, agent step {t} (percentages: mean over {args.steps} steps): {title}", fontsize=10)
    fig2, axes = plt.subplots(1, 6, figsize=(13, 2.6), dpi=130)
    for ax, (t, img, p, _) in zip(axes, shots):
        overlay(ax, img, p.mean(0))
        ax.set_title(f"agent step {t}", fontsize=8)
    fig2.suptitle(f"Mean of the {enc.K} heatmaps: {title}", fontsize=10)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for fig, name in ((fig1, "heatmaps"), (fig2, "heatmaps_mean")):
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(FIG_DIR / f"{name}_{stem}.{ext}")
        print("wrote", FIG_DIR / f"{name}_{stem}.png")


if __name__ == "__main__":
    main()
