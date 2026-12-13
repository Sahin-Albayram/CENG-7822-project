"""Learning progress of one method on one task: the same evaluation episode played by the
checkpoints saved at 0, 20k, 50k and 100k env steps, side by side, plus a still strip.

  python analysis/progress_montage.py --method drq --task cartpole-swingup [--seed 1]

Writes report/media/progress_<method>_<task>_seed<k>.mp4 and report/figures/progress_....{png,pdf}.

Written by AI agent (see docs/PROVENANCE.md).
"""

import argparse
from pathlib import Path

import imageio

from common import DEFAULT_RUNS, FIG_DIR, LABEL, MEDIA_DIR, load_agent, side_by_side, still_grid
from drl2.evaluate import record_episode


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--eval_seed", type=int, default=12345)
    p.add_argument("--runs", default=DEFAULT_RUNS)
    p.add_argument("--size", type=int, default=192)
    args = p.parse_args()

    d = Path(args.runs) / args.method / args.task / f"seed{args.seed}"
    ckpts = sorted(d.glob("ckpt_*.pt"), key=lambda q: int(q.stem.split("_")[1]))
    if not ckpts:
        raise SystemExit(f"no checkpoints in {d}")
    panels, labels, totals = [], [], []
    for c in ckpts:
        step = int(c.stem.split("_")[1])
        agent, cfg, make_eval_env = load_agent(d, c.name)
        frames, _, total, fps = record_episode(agent, make_eval_env(args.eval_seed), args.size)
        panels.append(frames)
        labels.append(f"{step // 1000}k steps")
        totals.append(total)
        print(f"{step:>7d}  return {total:7.1f}")

    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    name = f"progress_{args.method}_{args.task}_seed{args.seed}"
    imageio.mimsave(MEDIA_DIR / f"{name}.mp4", side_by_side(panels, labels), fps=fps, macro_block_size=1)
    n = len(panels[0])
    cols = [int(n * q) for q in (0.05, 0.25, 0.5, 0.75, 0.99)]
    still_grid([[f[min(i, len(f) - 1)] for i in cols] for f in panels],
               [f"{l}\n({t:.0f})" for l, t in zip(labels, totals)],
               [f"t = {i / fps:.1f} s" for i in cols], FIG_DIR / name,
               title=f"{LABEL.get(args.method, args.method)} on {args.task}: checkpoints during training "
                     f"(episode return in brackets)")
    print("wrote", MEDIA_DIR / f"{name}.mp4")


if __name__ == "__main__":
    main()
