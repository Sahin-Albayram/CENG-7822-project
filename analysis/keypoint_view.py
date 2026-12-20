"""Where do the keypoints sit? For a trained drq_kp / drq_kp_ssl run:
  - a figure: 6 frames of one evaluation episode with the K keypoints drawn on the 84x84 input;
  - a number: the share of keypoints on the robot's body (within 3 pixels), next to the share a
    random position would get. The body mask comes from MuJoCo's segmentation render and is used
    for this measurement only; the agent never sees it.

  python analysis/keypoint_view.py D:/drl2_runs/drq_kp/cheetah-run/seed1 [--ckpt final.pt]

Writes report/figures/keypoints_<method>_<task>_<seed>.{png,pdf}.

Written by AI agent (see docs/PROVENANCE.md).
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from common import FIG_DIR, load_agent


def to_pixels(mu):
    """Keypoint in [-1, 1] -> pixel of the 84x84 image. Conv map cell i (0..34) is centred on pixel
    2i + 7 (stride 2, then three unpadded 3x3 convs), so keypoints reach pixels 7 to 75 only."""
    return 7 + (mu + 1) / 2 * 68


def body_mask(env):
    """True where the camera sees the robot (any geom of a moving body), grown by 3 pixels."""
    seg = env.physics.render(height=84, width=84, camera_id=0, segmentation=True)
    ids, types = seg[..., 0], seg[..., 1]
    model = env.physics.model
    moving = np.array([model.body_weldid[model.geom_bodyid[g]] != 0 for g in range(model.ngeom)])
    mask = (types == 5) & (ids >= 0) & moving[np.clip(ids, 0, model.ngeom - 1)]     # 5 = mjOBJ_GEOM
    return F.max_pool2d(torch.as_tensor(mask[None, None], dtype=torch.float32), 7, 1, 3)[0, 0].numpy() > 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir")
    p.add_argument("--ckpt", default="final.pt")
    p.add_argument("--policy-ckpt", help="checkpoint that acts (default: --ckpt); use final.pt to compare "
                                         "encoders on the same frames. Prints only, no figure.")
    p.add_argument("--steps", type=int, default=100, help="agent steps to measure")
    p.add_argument("--seed", type=int, default=3)
    args = p.parse_args()
    run = Path(args.run_dir)
    agent, cfg, make_eval_env = load_agent(run, args.ckpt)
    actor = load_agent(run, args.policy_ckpt)[0] if args.policy_ckpt else agent
    enc, env = agent.critic.encoder, make_eval_env(args.seed)
    obs, shots, hits, area, kps = env.reset(), [], [], [], []
    show = set(np.linspace(5, args.steps - 1, 6).astype(int))
    for t in range(args.steps):
        with torch.no_grad():
            x = agent.preprocess(obs).unsqueeze(0)
            mu = to_pixels(enc.keypoints(x)[0][0, -1]).numpy()                # (K, 2), newest frame
        mask = body_mask(env)
        col, row = np.round(mu).astype(int).T
        hits.append(mask[row, col])
        area.append(mask[7:76, 7:76].mean())
        kps.append(mu)
        if t in show:
            shots.append((t, obs[-3:].transpose(1, 2, 0), mu))
        obs, *_ = env.step(actor.act(obs, sample=False))
    hits, kps = np.array(hits), np.array(kps)
    print(f"{cfg['method']} {cfg['task']} {run.name} {args.ckpt}: {100 * hits.mean():.0f}% of keypoints on the body, "
          f"{100 * np.mean(area):.0f}% expected at random positions; spread {enc.spread(x):.2f}; "
          f"mean movement over time {kps.std(0).mean():.1f} px")
    print("on-body share per keypoint:", " ".join(f"{h:.2f}" for h in hits.mean(0)))
    if args.policy_ckpt:
        return

    fig, axes = plt.subplots(1, 6, figsize=(13, 2.6), dpi=150)
    colours = plt.cm.tab20(np.arange(enc.K) % 20)
    for ax, (t, img, mu) in zip(axes, shots):
        ax.imshow(img)
        ax.scatter(mu[:, 0], mu[:, 1], c=colours, s=26, edgecolors="white", linewidths=0.7)
        ax.set_title(f"agent step {t}", fontsize=8)
        ax.axis("off")
    fig.suptitle(f"Keypoints: {cfg['method']}, {cfg['task']}, {run.name}, {args.ckpt}", fontsize=10)
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"keypoints_{cfg['method']}_{cfg['task']}_{run.name}" + ("" if args.ckpt == "final.pt" else f"_{Path(args.ckpt).stem}")
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"{stem}.{ext}")
    print("wrote", FIG_DIR / f"{stem}.png")


if __name__ == "__main__":
    main()
