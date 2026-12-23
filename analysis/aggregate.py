"""Final-score tables at 100k env steps.

  python analysis/aggregate.py [--runs D:/drl2_runs] [--step 100000]

1. Per (method, task): mean ± std over seeds of the final evaluation return, next to the published
   100k score; "gap" flags differences larger than 2 published std.
2. Across tasks: IQM (interquartile mean) and mean of scores normalised by 1000 (the DMC maximum),
   with 95% stratified-bootstrap CIs (the rliable procedure, Agarwal et al. 2021, implemented here). IQM drops the top and bottom
   25% of the task x seed runs, so it is less sensitive to one outlier seed than the mean.
   Only methods with every task x seed present are included.
3. Fraction of the pixel-to-state gap closed, per task: (R_m - R_pixel_sac) / (R_state_sac - R_pixel_sac).

Writes report/figures/results_100k.md (readable) and results_100k.tex (for the report), and
report/figures/aggregate_iqm.{pdf,png}.

Written by AI agent (see docs/PROVENANCE.md).
"""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import COLOR, DEFAULT_RUNS, FIG_DIR, LABEL, METHODS, PAPER_100K, TASKS, load_evals


def final_scores(ev, step):
    """(method, task, seed) -> return at `step` (the last eval at or before it)."""
    ev = ev[ev.env_step <= step]
    last = ev.sort_values("env_step").groupby(["method", "task", "seed"]).tail(1)
    short = last[last.env_step < step]
    if len(short):
        print(f"warning: {len(short)} runs end before {step}; using their last eval")
    return last.set_index(["method", "task", "seed"]).return_mean


def per_task_table(sc, methods):
    rows = []
    for m in methods:
        for t in TASKS:
            if (m, t) not in sc.groupby(level=[0, 1]).groups:
                continue
            v = sc.loc[(m, t)].values
            paper = PAPER_100K.get((m, t))
            flag = ""
            if paper and abs(v.mean() - paper[0]) > 2 * paper[1]:
                flag = "above" if v.mean() > paper[0] else "BELOW"
            rows.append(dict(method=m, task=t, n=len(v), mean=v.mean(), std=v.std(ddof=0),
                             paper=f"{paper[0]} ± {paper[1]} ({paper[2]})" if paper else "", flag=flag))
    return rows


def gap_closed(sc, methods):
    out = {}
    for t in TASKS:
        try:
            lo, hi = sc.loc[("pixel_sac", t)].mean(), sc.loc[("state_sac", t)].mean()
        except KeyError:
            continue
        for m in methods:
            if m in ("pixel_sac", "state_sac"):
                continue
            try:
                out[(m, t)] = (sc.loc[(m, t)].mean() - lo) / (hi - lo)
            except KeyError:
                pass
    return out


def iqm(x):
    """Interquartile mean of all entries: mean of the middle 50% (scipy-free, same as rliable's
    aggregate_iqm, which uses a 25% trimmed mean)."""
    x = np.sort(np.ravel(x))
    n = len(x)
    k = int(np.floor(0.25 * n))
    return x[k:n - k].mean()


def stratified_bootstrap(scores, reps, rng):
    """scores: (num_runs, num_tasks). Each bootstrap sample resamples the runs *within each task*
    (stratified by task), as in rliable (Agarwal et al. 2021). Returns point estimates and 95%
    percentile CIs for [IQM, mean]."""
    r, t = scores.shape
    point = np.array([iqm(scores), scores.mean()])
    idx = rng.integers(0, r, (reps, r, t))
    samples = np.take_along_axis(np.broadcast_to(scores, (reps, r, t)), idx, axis=1)
    stats = np.array([[iqm(s), s.mean()] for s in samples])
    return point, np.quantile(stats, [0.025, 0.975], axis=0)


def aggregate_estimates(sc, methods, reps):
    """Methods with every task x seed present -> (point, ci) dicts (scores normalised by 1000).
    (rliable itself is not used: its `arch` dependency fails to import with our pandas version.)"""
    seeds_per = sc.groupby(level=[0, 1]).size()
    n = seeds_per.max()
    point, ci = {}, {}
    rng = np.random.default_rng(0)
    for m in methods:
        if all(seeds_per.get((m, t), 0) == n for t in TASKS):
            scores = np.stack([sc.loc[(m, t)].sort_index().values[:n] for t in TASKS], 1) / 1000
            point[m], ci[m] = stratified_bootstrap(scores, reps, rng)
    return point, ci


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default=DEFAULT_RUNS)
    p.add_argument("--methods", nargs="+", default=METHODS)
    p.add_argument("--name", default="", help="suffix of the file names, e.g. _ablation")
    p.add_argument("--tasks", nargs="+", default=TASKS, help="fewer than all: no aggregate over tasks")
    p.add_argument("--step", type=int, default=100_000)
    p.add_argument("--reps", type=int, default=5_000)
    args = p.parse_args()

    ev = load_evals(args.runs)
    sc = final_scores(ev[ev.task.isin(args.tasks)], args.step).sort_index()
    methods = [m for m in args.methods if m in sc.index.get_level_values(0)]
    rows = per_task_table(sc, methods)
    gaps = gap_closed(sc, methods)
    point, ci = aggregate_estimates(sc, methods, args.reps)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    md = [f"# Scores at {args.step // 1000}k environment steps", "",
          "| method | task | n | ours (mean ± std) | published 100k | gap > 2 std |", "|---|---|---|---|---|---|"]
    md += [f"| {LABEL[r['method']]} | {r['task']} | {r['n']} | {r['mean']:.0f} ± {r['std']:.0f} | {r['paper']} | {r['flag']} |"
           for r in rows]
    if gaps:
        md += ["", "## Fraction of the pixel-to-state gap closed", "",
               "| method | " + " | ".join(TASKS) + " |", "|---|" + "---|" * len(TASKS)]
        for m in methods:
            if any((m, t) in gaps for t in TASKS):
                md.append(f"| {LABEL[m]} | " + " | ".join(f"{gaps[(m, t)]:.2f}" if (m, t) in gaps else "–" for t in TASKS) + " |")
    if point:
        md += ["", "## Aggregate over tasks × seeds (score / 1000, 95% stratified bootstrap CI)", "",
               "| method | IQM | mean |", "|---|---|---|"]
        for m in point:
            md.append(f"| {LABEL[m]} | {point[m][0]:.3f} [{ci[m][0, 0]:.3f}, {ci[m][1, 0]:.3f}] | "
                      f"{point[m][1]:.3f} [{ci[m][0, 1]:.3f}, {ci[m][1, 1]:.3f}] |")
        missing = [LABEL[m] for m in methods if m not in point]
        if missing:
            md.append(f"\nNot aggregated (incomplete task × seed grid): {', '.join(missing)}")
    (FIG_DIR / f"results_100k{args.name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # LaTeX: methods as rows, tasks as columns, "mean ± std" (best mean per task in bold).
    best = {t: max((r["mean"], r["method"]) for r in rows if r["task"] == t and r["method"] != "state_sac")[1]
            for t in TASKS if any(r["task"] == t and r["method"] != "state_sac" for r in rows)}
    tex = [r"\begin{tabular}{l" + "c" * len(TASKS) + "}", r"\toprule",
           "Method & " + " & ".join(t.replace("-", " ") for t in TASKS) + r" \\", r"\midrule"]
    for m in methods:
        cells = []
        for t in TASKS:
            r = next((r for r in rows if r["method"] == m and r["task"] == t), None)
            if r is None:
                cells.append("--")
            else:
                c = f"{r['mean']:.0f} $\\pm$ {r['std']:.0f}"
                cells.append(f"\\textbf{{{c}}}" if best.get(t) == m else c)
        tex.append(f"{LABEL[m]} & " + " & ".join(cells) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (FIG_DIR / f"results_100k{args.name}.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    if point:
        fig, axes = plt.subplots(1, 2, figsize=(8, 0.5 + 0.45 * len(point)), dpi=150, sharey=True)
        names = list(point)
        for j, (ax, title) in enumerate(zip(axes, ("IQM", "Mean"))):
            for i, m in enumerate(names):
                lo, hi = ci[m][0, j], ci[m][1, j]
                ax.barh(i, hi - lo, left=lo, height=0.6, color=COLOR[m], alpha=0.75)
                ax.plot([point[m][j]] * 2, [i - 0.3, i + 0.3], color="black", lw=1.5)
            ax.set_title(title)
            ax.set_xlabel("normalised score (return / 1000)")
            ax.grid(axis="x", alpha=0.3)
        axes[0].set_yticks(range(len(names)), [LABEL[m] for m in names])
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(FIG_DIR / f"aggregate_iqm{args.name}.{ext}")
    print("\n".join(md))


if __name__ == "__main__":
    main()
