"""Figures about the DrQ variants on cheetah-run, from the raw result files. Writes report/figures/<name>.{pdf,png}:

  state_sac_cheetah    State SAC (three settings) against DrQ
  keypoints_variants   learning curves of the four keypoint versions; heatmap weight and keypoints on the robot
  augmentation_views   one observation after the shift, the cutout and the masking of drq_mlr
  variants_overview    diagram of the agent: which part each variant changes
  vsimba_network       diagram of the DrQ network and the network of drq_vsimba, with parameter counts
  vsimba_lr            the learning-rate problem of drq_vsimba
  variants_vs_drq      every variant against DrQ
  seeds_100k           every single seed at 100k steps

  python analysis/variant_figures.py [--runs D:/drl2_runs]

Written by AI agent (see docs/PROVENANCE.md).
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from matplotlib.patches import FancyBboxPatch

from common import COLOR, DEFAULT_RUNS, FIG_DIR, ROOT  # noqa: F401  (common puts the repo on sys.path)
from agent_view import hwc, observe
from drl2.augment import random_cutout, random_shift
from drl2.drq_mlr import cube_mask

BLUE, GREY, ORANGE, GREEN, INK = "#2a78d6", "#8a8a86", "#eb6834", "#009E73", "#333333"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999",
                     "xtick.color": INK, "ytick.color": INK, "axes.titlesize": 9.5, "pdf.fonttype": 42})
NAME = {"drq_km1": "DrQ, shift only (K=M=1)", "drq_kp": "Keypoints", "drq_kp_ssl": "Keypoints + image-change loss",
        "drq_kp_inv": "Keypoints + action loss", "drq_kp_inv_cov": "Keypoints + action loss + spread",
        "drq_cutout": "DrQ + cutout", "drq_mlr": "DrQ + masking prediction", "drq_vsimba": "DrQ + V-Simba network"}
LOW = "DrQ + V-Simba network, lr $10^{-4}$"


def save(fig, name):
    for e in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{name}.{e}", dpi=170, bbox_inches="tight")
    plt.close(fig)


def evals(folder):
    """Evaluation return of the finished cheetah runs below `folder`, one column per seed."""
    runs = [folder / "cheetah-run" / f"seed{s}" for s in (1, 2, 3)]
    return pd.concat([pd.read_csv(r / "eval.csv").set_index("env_step").return_mean for r in runs if (r / "final.pt").exists()], axis=1)


def band(ax, d, color, label, **kw):
    ax.fill_between(d.index / 1000, d.min(axis=1), d.max(axis=1), color=color, alpha=0.15, lw=0)
    ax.plot(d.index / 1000, d.mean(axis=1), color=color, lw=2, label=label, **kw)


def state_sac(R):
    fig, ax = plt.subplots(figsize=(5.6, 3.1))
    S = R / "_sensitivity"
    band(ax, evals(R / "drq"), COLOR["drq"], "DrQ (action repeat 4)")
    band(ax, evals(R / "state_sac"), "#555555", "State SAC, main result (action repeat 4)")
    for folder, c, label in ((S / "state_sac_norm", BLUE, "State SAC, normalised inputs"),
                             (S / "state_sac_action_repeat1", ORANGE, "State SAC, action repeat 1 (4x more updates)")):
        d = evals(folder)
        ax.plot(d.index / 1000, d.mean(axis=1), color=c, lw=1.8, ls=(0, (4, 2)), label=label)
        print(label, d.iloc[-1].round(0).tolist())
    ax.set(xlim=(0, 100), ylim=(0, 520), xlabel="environment steps (thousand)", ylabel="evaluation return")
    ax.grid(axis="y", alpha=0.3); ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    save(fig, "state_sac_cheetah")


def keypoints(R):
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.6, 3.2), gridspec_kw={"width_ratios": [1.25, 1]})
    d = evals(R / "drq")
    a.fill_between(d.index / 1000, d.min(axis=1), d.max(axis=1), color=GREY, alpha=0.22, lw=0)
    a.plot(d.index / 1000, d.mean(axis=1), color=GREY, lw=2, label="DrQ (3 seeds)")
    for m, c, ls in (("drq_kp", "#56B4E9", "-"), ("drq_kp_ssl", ORANGE, "-"), ("drq_kp_inv", BLUE, "-"), ("drq_kp_inv_cov", "#7a4fb5", (0, (4, 2)))):
        v = evals(R / m)
        a.plot(v.index / 1000, v.mean(axis=1), color=c, ls=ls, lw=1.9, label=f"{NAME[m]} ({v.shape[1]} seed{'s' * (v.shape[1] > 1)})")
    a.set(xlim=(0, 100), ylim=(0, 480), xlabel="environment steps (thousand)", ylabel="evaluation return", title="(a) Learning curves")
    a.grid(axis="y", alpha=0.3); a.legend(frameon=False, fontsize=7.2, loc="upper center", bbox_to_anchor=(0.47, -0.2), ncol=2)
    # Means over evaluation seeds 3-5 of analysis/heatmap_view.py and keypoint_view.py, seed 1 (docs/DIARY.md, 2026-12-22).
    rows = [("untrained encoder", (65, 64, 65), (78, 77, 78)), ("Keypoints", (76, 76, 76), (60, 58, 57)),
            ("+ image-change loss", (74, 75, 74), (55, 56, 54)), ("+ action loss", (73, 75, 73), (60, 78, 62))]
    for i, (_, heat, kp) in enumerate(rows):
        for off, v, c in ((-0.19, heat, ORANGE), (0.19, kp, BLUE)):
            v = sum(v) / 3
            b.barh(i + off, v, height=0.34, color=c, label=("heatmap weight" if c == ORANGE else "averaged keypoint") if i == 0 else None)
            b.text(v + 1.5, i + off, f"{v:.0f}%", va="center", fontsize=7.5, color=INK)
    b.axvline(21, color=INK, lw=1, ls=":")
    b.text(22, -0.62, "random position: 21%", fontsize=7, color=INK, va="center")
    b.set_yticks(range(4), [r[0] for r in rows]); b.tick_params(axis="y", length=0)
    b.set(xlim=(0, 100), ylim=(3.5, -0.85), xlabel="share on the robot (%)", title="(b) Where the encoder looks")
    b.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2)
    fig.tight_layout(); save(fig, "keypoints_variants")


def views():
    torch.manual_seed(5)
    x = torch.as_tensor(observe("cheetah-run", 84, 40, 3)[0])[None]
    shifted = random_shift(x)
    mask = cube_mask(1, 16, 8, 10, 0.5, 84, "cpu")[0, 0]
    imgs = [("Observation", x), ("DrQ: random shift", shifted), ("Cutout: shift + black box", random_cutout(shifted, p=1.0)),
            ("Masking: half of the cells hidden", x.masked_fill(mask, 0))]
    fig, axs = plt.subplots(1, 4, figsize=(9, 2.5))
    for ax, (t, im) in zip(axs, imgs):
        ax.imshow(hwc(im[0, -3:])); ax.set_title(t, fontsize=8.5); ax.set_xticks([]); ax.set_yticks([])
        ax.spines[:].set_visible(False)
    fig.tight_layout(); save(fig, "augmentation_views")


def params():
    """Trained parameters of both networks on cheetah-run sizes: encoder / actor without encoder / one Q-head."""
    from drl2.drq_vsimba import QHead, VSimbaEncoder, trunk
    n = lambda net: sum(p.numel() for p in net.parameters())
    e = VSimbaEncoder((9, 84, 84))
    return n(e), n(trunk(e.feature_dim, 128, 1, 12)), n(QHead(e.feature_dim, 6, 512, 2, 128))


def network():
    enc, act, q = params()
    print("V-Simba parameters: encoder", enc, "actor", act, "one Q-head", q, "sum", enc + act + 2 * q)
    fig, ax = plt.subplots(figsize=(9.4, 5.6))
    ax.set(xlim=(0, 100), ylim=(1, 62)); ax.axis("off")

    def box(x, y, w, h, text, c, fs=7.2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc=c + "22", ec=c, lw=1.1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, linespacing=1.25)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color="#666", lw=1, shrinkA=0, shrinkB=0))

    def row(y, h, cells, x=1, gap=2.2):
        for i, (w, text, c) in enumerate(cells):
            box(x, y, w, h, text, c)
            if i < len(cells) - 1:
                arrow(x + w, y + h / 2, x + w + gap, y + h / 2)
            x += w + gap
        return x - gap

    head = lambda y, t: ax.text(1, y, t, fontsize=9.5, weight="bold", color=INK, va="center")
    head(60, "DrQ")
    e1 = row(48.5, 9, [(9, "image\n9×84×84", GREY), (17, "4 × conv 3×3\nReLU\n32×35×35", BLUE), (18, "flatten 39,200\nfc → 50\nLayerNorm, tanh", BLUE)])
    ax.text(26, 46.6, "encoder: 1.99 M parameters", fontsize=7.2, color=INK, ha="center", va="center")
    box(62, 54, 37, 5, "actor: 2 hidden layers of 1024, ReLU  (1.11 M)", GREEN)
    box(62, 47.5, 37, 5, "2 × Q: 2 hidden layers of 1024, ReLU  (1.11 M each)", ORANGE)
    arrow(e1, 53, 62, 56.5); arrow(e1, 53, 62, 50)
    ax.plot([0, 100], [44, 44], color="#bbb", lw=0.8)

    head(41.5, "DrQ + V-Simba network")
    end = row(28, 11, [(9, "image\n9×84×84", GREY), (18, "LayerNorm\nconv 3×3, stride 2\nLayerNorm, maxpool\n32×21×21", BLUE),
                       (17, "conv block\n32×10×10", BLUE), (17, "conv block\n32×5×5", BLUE), (13, "flatten\n800 numbers", BLUE)])
    ax.text(86, 33.5, f"encoder: {enc / 1e6:.2f} M", fontsize=7.6, color=INK, va="center")
    ax.text(1, 21.8, "actor", fontsize=8, color=INK, weight="bold"); ax.text(1, 12.3, "2 × Q", fontsize=8, color=INK, weight="bold")
    row(19, 6, [(12, "800 features", BLUE), (18, "linear, LayerNorm\n128", GREEN), (20, "1 residual block\n128–512–128", GREEN),
                (22, "LayerNorm, linear\nmean and std of action", GREEN)], x=9)
    row(9.5, 6, [(12, "800 features\n+ action (128)", BLUE), (18, "linear, LayerNorm\n512", ORANGE), (20, "2 residual blocks\n512–2048–512", ORANGE),
                 (22, "LayerNorm, linear\none Q-value", ORANGE)], x=9)
    ax.text(89, 22, f"{act / 1e6:.2f} M", fontsize=7.6, color=INK, va="center"); ax.text(89, 12.5, f"{q / 1e6:.2f} M each", fontsize=7.6, color=INK, va="center")
    ax.text(1, 5, "residual block:  $x + W_2\\,\\mathrm{ReLU}(W_1\\,\\mathrm{LN}(x))$", fontsize=8, color=INK, va="center")
    ax.text(47, 5, "conv block:  $\\mathrm{LN}(\\mathrm{maxpool}(x + W_2\\,\\mathrm{ReLU}(W_1\\,\\mathrm{LN}(\\mathrm{conv}(x)))))$", fontsize=8, color=INK, va="center")
    save(fig, "vsimba_network")


def overview():
    V = "#7a4fb5"
    fig, ax = plt.subplots(figsize=(9.4, 5.5))
    ax.set(xlim=(0, 100), ylim=(0, 62)); ax.axis("off")

    def box(x, y, w, h, text, c, fs=7.6, ls="-"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc=c + "22", ec=c, lw=1.2, ls=ls))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, linespacing=1.3)

    def chip(x, y, w, n, text, h=4.6):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc="white", ec=V, lw=1.2))
        ax.text(x + 2.2, y + h / 2, str(n), ha="center", va="center", fontsize=7.4, color="white", weight="bold",
                bbox=dict(boxstyle="circle,pad=0.22", fc=V, ec=V))
        ax.text(x + 4.6, y + h / 2, text, va="center", fontsize=7.2, color=INK, linespacing=1.2)

    def arrow(x0, y0, x1, y1, c="#666", ls="-"):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.1, ls=ls, shrinkA=0, shrinkB=0))

    link = lambda x, y0, y1: ax.plot([x, x], [y0, y1], color=V, lw=1.1, ls=":")
    # the agent
    box(0.5, 27, 10, 11, "3 frames\n9×84×84", GREY)
    box(16, 27, 19, 11, "Augmentation\nrandom shift\n$K=M=2$ views", GREY)
    box(41, 27, 19, 11, "Encoder\n4 conv layers\nfc → 50 numbers", BLUE)
    box(74, 34, 25, 7, "Critic: 2 × Q", ORANGE); box(74, 24, 25, 7, "Actor: policy $\\pi$", GREEN)
    box(41, 8, 19, 10, "Prediction head\n(decoder)\nonly in training", GREY, ls="--")
    arrow(10.5, 32.5, 16, 32.5); arrow(35, 32.5, 41, 32.5); arrow(60, 33.5, 74, 37.5); arrow(60, 31.5, 74, 27.5); arrow(50.5, 27, 50.5, 18, ls="--")
    ax.text(66, 37.6, "critic loss\ntrains encoder", fontsize=6.6, color=INK, ha="center", va="bottom")
    ax.text(66, 27.2, "no gradient\nto encoder", fontsize=6.6, color=INK, ha="center", va="top")
    ax.text(51.5, 22.5, "additional loss trains encoder", fontsize=6.6, color=INK, va="center")
    # the variants
    link(25.5, 38, 43); chip(13, 48.6, 25, 5, "Shift only: $K=M=1$"); chip(13, 43, 25, 6, "Cutout: + black box")
    link(50.5, 38, 43); chip(41, 48.6, 29, 1, "Keypoints: 16 points"); chip(41, 43, 29, 4, "+ spread of heatmaps (with 3)")
    chip(41, 56, 58, 8, "V-Simba network: replaces encoder, critic and actor")
    link(72, 43.5, 56); ax.plot([72, 72, 74], [43.5, 39, 39], color=V, lw=1.1, ls=":"); ax.plot([72, 72, 74], [39, 29, 29], color=V, lw=1.1, ls=":")
    ax.plot([41, 39, 39, 41], [58.3, 58.3, 36, 36], color=V, lw=1.1, ls=":")
    ax.plot([60, 64], [13, 13], color=V, lw=1.1, ls=":")
    chip(64, 15.2, 35, 2, "Image-change loss: next frame − frame"); chip(64, 9.6, 35, 3, "Action loss: which action was taken")
    chip(64, 4, 35, 7, "Masking prediction: hidden features")
    link(25.5, 18.5, 27); chip(8, 12, 31, 7, "Masking prediction: hides half\nof the cells, for its loss only", h=6.5)
    ax.text(0.5, 2.5, "Solid boxes: DrQ.   Dashed box: added by variants 2, 3, 4 and 7.   Purple: our variants.", fontsize=7.2, color=INK, va="center")
    save(fig, "variants_overview")


def learning_rate(R):
    lo = R / "_sensitivity" / "drq_vsimba_lr1e-4_100k" / "drq_vsimba"
    runs = [("DrQ, lr $10^{-3}$", GREY, R / "drq"), ("V-Simba network, lr $10^{-3}$", ORANGE, R / "drq_vsimba"), ("V-Simba network, lr $10^{-4}$", BLUE, lo)]
    fig, axs = plt.subplots(1, 3, figsize=(9.2, 2.7))
    for name, c, folder in runs:
        run = folder / "cheetah-run" / "seed1"
        t, e = pd.read_csv(run / "train.csv").set_index("env_step"), pd.read_csv(run / "eval.csv").set_index("env_step")
        for ax, k in zip(axs, ("q_mean", "entropy")):
            y = t[k].loc[5000:20000]; ax.plot(y.index / 1000, y, color=c, lw=2, label=name)
        axs[2].plot(e.index / 1000, e.return_mean, color=c, lw=2)
    for ax, title in zip(axs, ("(a) mean Q-value, start of training", "(b) policy entropy, start of training", "(c) evaluation return, full run")):
        ax.set_title(title); ax.set_xlabel("environment steps (thousand)"); ax.grid(axis="y", alpha=0.3)
    [ax.set(xlim=(5, 20), xticks=(5, 10, 15, 20)) for ax in axs[:2]]; axs[2].set_xlim(0, 100)
    fig.tight_layout(rect=(0, 0.09, 1, 1)); fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    save(fig, "vsimba_lr")


def all_variants(R):
    C = {m: evals(R / m) for m in ("drq", "pixel_sac", *NAME)}
    C["low"] = evals(R / "_sensitivity" / "drq_vsimba_lr1e-4_100k" / "drq_vsimba")
    d, x = C["drq"], C["drq"].index / 1000
    fig, axs = plt.subplots(2, 4, figsize=(9.2, 4.3), sharex=True, sharey=True)
    for ax, m in zip(axs.flat, NAME):
        ax.fill_between(x, d.min(axis=1), d.max(axis=1), color=GREY, alpha=0.22, lw=0, label="DrQ, range of 3 seeds")
        ax.plot(x, d.mean(axis=1), color=GREY, lw=1.8, label="DrQ, mean")
        if C[m].shape[1] > 1:
            ax.plot(x, C[m], color=BLUE, lw=0.7, alpha=0.6)
        ax.plot(x, C[m].mean(axis=1), color=BLUE, lw=2, label="variant, mean (thin lines: seeds)")
        if m == "drq_vsimba":
            ax.plot(x, C["low"], color=ORANGE, lw=1.6, ls=(0, (4, 2)), label="V-Simba network with lr $10^{-4}$")
        t = f"{NAME[m]}\n(n={C[m].shape[1]})" if m != "drq_kp_inv_cov" else "Keypoints + action loss\n+ spread (n=1)"
        ax.set_title(t, fontsize=8.5); ax.grid(axis="y", alpha=0.3); ax.set(xlim=(0, 100), ylim=(0, 480))
    fig.supxlabel("environment steps (thousand)", fontsize=9, y=0.075); fig.supylabel("evaluation return", fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.legend(*axs[1, 3].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=8)
    save(fig, "variants_vs_drq")

    names = {**NAME, "drq": "DrQ (reference)", "pixel_sac": "Pixel SAC (no augmentation)", "low": LOW}
    rows = ["drq", *sorted([*NAME, "low"], key=lambda m: -C[m].iloc[-1].mean()), "pixel_sac"]
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    ax.axvspan(d.iloc[-1].min(), d.iloc[-1].max(), color=GREY, alpha=0.18, lw=0)
    for i, m in enumerate(rows):
        v, c = C[m].iloc[-1], GREY if m in ("drq", "pixel_sac") else BLUE
        ax.scatter(v, [i] * len(v), s=36, color=c, edgecolor="white", lw=0.8, zorder=3)
        if len(v) > 1:
            ax.plot([v.mean()] * 2, [i - 0.3, i + 0.3], color=c, lw=2.2)
        ax.text(1.02, i, f"{v.mean():.0f}" + (f" ± {v.std(ddof=0):.0f}" if len(v) > 1 else "  (1 seed)"), transform=ax.get_yaxis_transform(), va="center", color=INK)
        print(f"{m:15s}", v.round(0).astype(int).tolist(), round(v.mean()), round(v.std(ddof=0)), "mean of ten evals", round(C[m].iloc[1:].mean().mean()),
              "| 20k-40k", C[m].loc[[20000, 30000, 40000]].mean(axis=1).round(0).tolist())
    ax.set_yticks(range(len(rows)), [names[m] for m in rows])
    ax.invert_yaxis(); ax.tick_params(axis="y", length=0); ax.set(xlim=(100, 480), xlabel="return at 100k environment steps")
    ax.grid(axis="x", alpha=0.35); ax.set_axisbelow(True)
    save(fig, "seeds_100k")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default=DEFAULT_RUNS)
    R = Path(p.parse_args().runs)
    state_sac(R); keypoints(R); views(); overview(); network(); learning_rate(R); all_variants(R)
