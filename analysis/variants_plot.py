"""Pixel SAC, DrQ and every variant of DrQ we tried, on cheetah-run (the only task all of them ran on). Our runs only.

Left: mean evaluation return over the seeds; solid = 3 seeds, dashed = 1 seed (a hint, not a result).
Right: the return of every single seed at 100k (dots) and their mean (bar).

  cd analysis && python variants_plot.py

Writes report/figures/variants_cheetah-run.{pdf,png}. Written by AI agent (see docs/PROVENANCE.md).
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import COLOR, FIG_DIR, load_evals

TASK = "cheetah-run"
NAMES = {"pixel_sac": "Pixel SAC", "drq": "DrQ", "drq_km1": "DrQ, shift only (K=M=1)", "drq_kp": "Keypoints",
         "drq_kp_ssl": "Keypoints + image-change loss", "drq_kp_inv": "Keypoints + action loss",
         "drq_kp_inv_cov": "Keypoints + action loss + spread",
         "drq_cutout": "DrQ + cutout", "drq_mlr": "DrQ + masking prediction",
         "drq_vsimba": "DrQ + V-Simba network"}
COL = {**COLOR, "drq_kp": "#6A3D9A", "drq_kp_ssl": "#E7298A", "drq_kp_inv_cov": "#8A4B00", "drq_cutout": "#7A9A01", "drq_mlr": "#2F3FB0",
       "drq_vsimba": "#111111"}

ev = load_evals()
ev = ev[ev.task == TASK]
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 5.4), dpi=160, sharey=True, gridspec_kw={"width_ratios": [2.6, 1]})
for i, (m, name) in enumerate(NAMES.items()):
    piv = ev[ev.method == m].pivot(index="env_step", columns="seed", values="return_mean")
    assert piv.index[-1] == 100_000 and not piv.isna().any().any(), m
    n, last = piv.shape[1], piv.iloc[-1]
    ax.plot(piv.index / 1000, piv.mean(axis=1), color=COL[m], lw=2.2 if n > 1 else 1.6, ls="-" if n > 1 else (0, (4, 2)),
            label=f"{name} (n={n})")
    bx.scatter([i] * n, last, s=34, color=COL[m], edgecolor="white", lw=0.8, zorder=3)
    if n > 1:
        bx.plot([i - 0.3, i + 0.3], [last.mean()] * 2, color=COL[m], lw=2.2)
    bx.text(i, last.max() + 12, f"{last.mean():.0f}", ha="center", fontsize=9, color="#333")
    print(f"{m:15s} n={n} {last.mean():.1f}")
ax.set(xlim=(0, 100), ylim=(0, 500), xlabel="environment steps (thousand)", ylabel="evaluation return", title="cheetah-run: mean over seeds")
bx.set(xlim=(-0.6, len(NAMES) - 0.4), xticks=[], xlabel="methods in legend order", title="seeds at 100k (number: mean)")
for a in (ax, bx):
    a.grid(axis="y", alpha=0.25)
    a.spines[["top", "right"]].set_visible(False)
fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=9, frameon=False, handlelength=3)
fig.tight_layout(rect=(0, 0.16, 1, 1))
for ext in ("pdf", "png"):
    fig.savefig(FIG_DIR / f"variants_{TASK}.{ext}")
