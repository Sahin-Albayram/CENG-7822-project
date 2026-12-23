"""Learning curves: one panel per task, x = env steps, y = eval return. Line = mean over seeds,
band = 95% percentile-bootstrap CI of that mean, thin lines = single seeds. Published 100k scores
are drawn as a marker with an error bar at x = 100k.

  python analysis/plots.py [--runs D:/drl2_runs] [--methods ...]

Writes report/figures/curves_<task>.{pdf,png} and curves_all.{pdf,png}.

Written by AI agent (see docs/PROVENANCE.md).
"""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import COLOR, DEFAULT_RUNS, FIG_DIR, LABEL, METHODS, PAPER_100K, TASKS, bootstrap_ci, load_evals


def draw_task(ax, ev, task, methods, show_paper=True, show_n=True):
    for m in methods:
        sub = ev[(ev.task == task) & (ev.method == m)]
        if sub.empty:
            continue
        piv = sub.pivot_table(index="env_step", columns="seed", values="return_mean")
        x = piv.index.values / 1000
        for s in piv.columns:
            ax.plot(x, piv[s].values, color=COLOR[m], lw=0.6, alpha=0.35)
        mean = piv.mean(axis=1).values
        lo, hi = np.array([bootstrap_ci(r.dropna().values) for _, r in piv.iterrows()]).T
        ax.fill_between(x, lo, hi, color=COLOR[m], alpha=0.18, lw=0)
        ax.plot(x, mean, color=COLOR[m], lw=2, label=f"{LABEL[m]} (n={piv.shape[1]})" if show_n else LABEL[m])
        if not show_n and piv.shape[1] != 3:  # 3 seeds is the norm; label only exceptions (the labels hid markers)
            ax.text(0.98, 0.97 - 0.06 * methods.index(m), f"n={piv.shape[1]}", transform=ax.transAxes,
                    ha="right", va="top", fontsize=7, color=COLOR[m])
        if show_paper and (m, task) in PAPER_100K:
            mu, sd, _ = PAPER_100K[(m, task)]
            ax.errorbar(103 + 1.2 * methods.index(m), mu, yerr=sd, fmt="D", ms=4, color=COLOR[m],
                        capsize=2, lw=1)
    ax.set_title(task)
    ax.set_xlabel("environment steps (k)")
    ax.set_xlim(0, 110)
    ax.set_ylim(0, 1000)
    ax.grid(alpha=0.3)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default=DEFAULT_RUNS)
    p.add_argument("--methods", nargs="+", default=METHODS)
    p.add_argument("--name", default="curves", help="start of the file names")
    p.add_argument("--tasks", nargs="+", default=TASKS, help="fewer than all: single-task figures only")
    p.add_argument("--ymax", type=float, default=1000)
    args = p.parse_args()
    ev = load_evals(args.runs)
    methods = [m for m in args.methods if m in set(ev.method)]
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    for task in args.tasks:
        fig, ax = plt.subplots(figsize=(5, 3.6), dpi=150)
        draw_task(ax, ev, task, methods)
        ax.set_ylim(0, args.ymax)
        ax.set_ylabel("evaluation return")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7, loc="upper left")
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(FIG_DIR / f"{args.name}_{task}.{ext}")
        plt.close(fig)

    if len(args.tasks) < len(TASKS):
        print("wrote", FIG_DIR)
        return
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), dpi=150, sharey=True)
    for ax, task in zip(axes, TASKS):
        draw_task(ax, ev, task, methods, show_n=False)
    axes[0].set_ylabel("evaluation return")
    handles, labels = axes[0].get_legend_handles_labels()
    for ax in axes[1:]:
        h, l = ax.get_legend_handles_labels()
        handles += [a for a, b in zip(h, l) if b not in labels]
        labels += [b for b in l if b not in labels]
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=8, frameon=False)
    fig.text(0.99, 0.01, "diamonds at 100k+: published 100k mean ± std (CURL / DrQ Table 1)",
             ha="right", fontsize=7, color="#555")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{args.name}_all.{ext}")
    print("wrote", FIG_DIR)


if __name__ == "__main__":
    main()
