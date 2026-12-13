"""What the agent sees, for one task:
  row 1  the 256x256 camera view a person sees, and the three 84x84 frames of the agent's stacked
         observation (oldest -> newest; the agent infers velocities from their differences)
  row 2  DrQ: the observation and four random shifts (pad 4, replicate border)
  row 3  CURL: the 100x100 render with the anchor / positive crop windows, the two 84x84 crops,
         and the fixed centre crop used when acting
(SAC-AE reconstructions are added in Phase 8.)

  python analysis/agent_view.py --task walker-walk [--steps 40]

The observation is taken after `steps` agent steps of a fixed random-action sequence, so the body
is in a non-trivial pose. Writes report/figures/agent_view_<task>.{png,pdf}.

Written by AI agent (see docs/PROVENANCE.md).
"""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from common import FIG_DIR, ROOT
from drl2.augment import _crop, center_crop, random_shift
from drl2.envs import make_env


def observe(task, size, steps, seed):
    repeat = yaml.safe_load(open(ROOT / "configs" / "tasks.yaml"))[task]["action_repeat"]
    env = make_env(task, seed, obs_type="pixels", image_size=size, frame_stack=3, action_repeat=repeat)
    rng = np.random.default_rng(seed)
    obs = env.reset()
    for _ in range(steps):
        obs, *_ = env.step(rng.uniform(-1, 1, env.action_space.shape).astype(np.float32))
    return obs, env


def hwc(x):
    return np.asarray(x).transpose(1, 2, 0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="walker-walk")
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--seed", type=int, default=3)
    args = p.parse_args()
    torch.manual_seed(args.seed)

    obs84, env84 = observe(args.task, 84, args.steps, args.seed)
    big = env84.physics.render(height=256, width=256, camera_id=0)
    obs100, _ = observe(args.task, 100, args.steps, args.seed)

    fig, axes = plt.subplots(3, 5, figsize=(11, 7), dpi=150)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    # Row 1: human view + frame stack.
    axes[0, 0].imshow(big)
    axes[0, 0].set_title("camera, 256×256", fontsize=9)
    for i in range(3):
        axes[0, i + 1].imshow(hwc(obs84[3 * i:3 * i + 3]))
        axes[0, i + 1].set_title(f"stack frame {i + 1}" + (" (newest)" if i == 2 else ""), fontsize=9)
    diff = obs84[6:9].astype(int) - obs84[0:3].astype(int)
    axes[0, 4].imshow(np.abs(diff).sum(0), cmap="magma")
    axes[0, 4].set_title("|frame 3 − frame 1| (motion)", fontsize=9)
    axes[0, 0].set_ylabel("agent input\n84×84 ×3 frames", fontsize=9)

    # Row 2: DrQ random shifts of the newest frame.
    x = torch.as_tensor(obs84[None])
    axes[1, 0].imshow(hwc(obs84[6:9]))
    axes[1, 0].set_title("original", fontsize=9)
    for j in range(1, 5):
        axes[1, j].imshow(hwc(random_shift(x, pad=4)[0, 6:9].numpy()))
        axes[1, j].set_title(f"shift {j}", fontsize=9)
    axes[1, 0].set_ylabel("DrQ\nrandom shift ±4 px", fontsize=9)

    # Row 3: CURL crops of a 100x100 render.
    x100 = torch.as_tensor(obs100[None])
    tops = torch.randint(0, 17, (2,))
    lefts = torch.randint(0, 17, (2,))
    axes[2, 0].imshow(hwc(obs100[6:9]))
    axes[2, 0].set_title("render 100×100", fontsize=9)
    for k, (col, name) in enumerate((("#56B4E9", "anchor"), ("#E69F00", "positive"))):
        axes[2, 0].add_patch(patches.Rectangle((lefts[k] - 0.5, tops[k] - 0.5), 84, 84, fill=False,
                                               edgecolor=col, lw=1.5))
        crop = _crop(x100, tops[k:k + 1], lefts[k:k + 1], 84, 84)[0, 6:9].numpy()
        axes[2, k + 1].imshow(hwc(crop))
        axes[2, k + 1].set_title(f"{name} crop (84×84)", fontsize=9, color=col)
    axes[2, 3].imshow(hwc(center_crop(x100, 84)[0, 6:9].numpy()))
    axes[2, 3].set_title("centre crop (acting)", fontsize=9)
    axes[2, 4].axis("off")
    axes[2, 4].text(0.02, 0.5, "anchor → online encoder\npositive → momentum encoder\n"
                    "other observations in the\nbatch are the negatives", fontsize=8.5, va="center")
    axes[2, 0].set_ylabel("CURL\nrandom crop 100→84", fontsize=9)

    fig.suptitle(f"What the agent sees: {args.task}", fontsize=11)
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"agent_view_{args.task}.{ext}")
    print("wrote", FIG_DIR / f"agent_view_{args.task}.png")


if __name__ == "__main__":
    main()
