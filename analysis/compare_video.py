"""Side-by-side video of all methods on one task: same training seed, same evaluation episode
(same env seed, so the same initial state), deterministic actions, 256x256 panels with the method
name on top and the running return on each panel. Plus a still grid (methods x time) for the report.

  python analysis/compare_video.py --task walker-walk [--seed 1] [--eval_seed 12345]

Writes report/media/compare_<task>_seed<k>.mp4 and report/figures/compare_<task>_seed<k>.{png,pdf}.
Runs on the CPU so it can be used while the grid trains on the GPU.

Written by AI agent (see docs/PROVENANCE.md).
"""

import argparse
from pathlib import Path

import imageio

from common import (COLOR, DEFAULT_RUNS, FIG_DIR, LABEL, MEDIA_DIR, METHODS, load_agent, side_by_side,
                    still_grid)
from drl2.evaluate import record_episode


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--seed", type=int, default=1, help="training seed of the runs to load")
    p.add_argument("--eval_seed", type=int, default=12345, help="env seed of the shown episode")
    p.add_argument("--methods", nargs="+", default=METHODS)
    p.add_argument("--runs", default=DEFAULT_RUNS)
    p.add_argument("--size", type=int, default=256)
    args = p.parse_args()

    panels, labels, colors, totals = [], [], [], []
    for m in args.methods:
        d = Path(args.runs) / m / args.task / f"seed{args.seed}"
        if not (d / "final.pt").exists():
            print(f"skip {m}: no final.pt in {d}")
            continue
        agent, cfg, make_eval_env = load_agent(d)
        frames, _, total, fps = record_episode(agent, make_eval_env(args.eval_seed), args.size)
        panels.append(frames)
        labels.append(LABEL[m])
        colors.append(COLOR[m])
        totals.append(total)
        print(f"{m:10s} return {total:7.1f}")
    if not panels:
        raise SystemExit("no finished runs for this task/seed")

    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    name = f"compare_{args.task}_seed{args.seed}"
    imageio.mimsave(MEDIA_DIR / f"{name}.mp4", side_by_side(panels, labels, colors), fps=fps, macro_block_size=1)

    n = len(panels[0])
    cols = [int(n * q) for q in (0.0, 0.1, 0.25, 0.5, 0.99)]
    still_grid([[f[min(i, len(f) - 1)] for i in cols] for f in panels],
               [f"{l}\n({t:.0f})" for l, t in zip(labels, totals)],
               [f"t = {i / fps:.1f} s" for i in cols], FIG_DIR / name,
               title=f"{args.task}, training seed {args.seed}, same evaluation episode (episode return in brackets)")
    print("wrote", MEDIA_DIR / f"{name}.mp4")


if __name__ == "__main__":
    main()
