"""Shared helpers for analysis/: run discovery, reference scores, colours, loading a trained agent.

Written by AI agent (see docs/PROVENANCE.md).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_RUNS = "D:/drl2_runs"
FIG_DIR = ROOT / "report" / "figures"
MEDIA_DIR = ROOT / "report" / "media"
TASKS = ["cartpole-swingup", "walker-walk", "cheetah-run"]
METHODS = ["state_sac", "pixel_sac", "sac_ae", "curl", "drq"]
LABEL = {"state_sac": "State SAC", "pixel_sac": "Pixel SAC", "sac_ae": "SAC-AE", "curl": "CURL", "drq": "DrQ",
         "drq_km1": "DrQ, K=M=1 (shift only)", "drq_kp_inv": "DrQ + keypoints + action prediction"}   # ablation: not in METHODS, ask for it with --methods
# Colour-blind-safe (Okabe-Ito); one fixed colour per method in every figure.
COLOR = {"state_sac": "#7f7f7f", "pixel_sac": "#E69F00", "sac_ae": "#CC79A7", "curl": "#0072B2", "drq": "#009E73",
         "drq_km1": "#56B4E9", "drq_kp_inv": "#D55E00"}

# Published 100k-step scores, mean and std over 10 seeds (STUDY_NOTES Phase 3, checked 2026-12-13).
PAPER_100K = {
    ("state_sac", "cartpole-swingup"): (835, 22, "CURL T1"), ("state_sac", "walker-walk"): (891, 82, "CURL T1"),
    ("state_sac", "cheetah-run"): (616, 18, "CURL T1"),
    ("pixel_sac", "cartpole-swingup"): (419, 40, "CURL T1"), ("pixel_sac", "walker-walk"): (42, 12, "CURL T1"),
    ("pixel_sac", "cheetah-run"): (197, 15, "CURL T1"),
    ("curl", "cartpole-swingup"): (582, 146, "CURL T1"), ("curl", "walker-walk"): (403, 24, "CURL T1"),
    ("curl", "cheetah-run"): (299, 48, "CURL T1"),
    ("drq", "cartpole-swingup"): (759, 92, "DrQ T1"), ("drq", "walker-walk"): (612, 164, "DrQ T1"),
    ("drq", "cheetah-run"): (344, 67, "DrQ T1"),
    ("sac_ae", "cartpole-swingup"): (276, 38, "DrQ T1"), ("sac_ae", "walker-walk"): (395, 58, "DrQ T1"),
    ("sac_ae", "cheetah-run"): (252, 173, "DrQ T1"),
}


def finished_runs(runs_dir=DEFAULT_RUNS):
    """Yield (method, task, seed, run_dir) for every run with a final.pt (crashed runs are ignored)."""
    for d in sorted(Path(runs_dir).glob("*/*/seed*")):
        if d.is_dir() and (d / "final.pt").exists() and d.name[4:].isdigit():
            yield d.parts[-3], d.parts[-2], int(d.name[4:]), d


def load_evals(runs_dir=DEFAULT_RUNS):
    """All eval.csv rows of finished runs as one DataFrame with method/task/seed columns."""
    frames = []
    for m, t, s, d in finished_runs(runs_dir):
        e = pd.read_csv(d / "eval.csv")
        e = e.drop_duplicates("env_step", keep="last")  # final eval repeats the last step if aligned
        frames.append(e.assign(method=m, task=t, seed=s))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def bootstrap_ci(x, n=5000, ci=0.95, rng=None):
    """Percentile bootstrap CI of the mean of x. With 3 seeds this is rough; it is a picture of
    the spread, not a test."""
    x = np.asarray(x, float)
    if len(x) < 2:
        return x.mean(), x.mean()
    rng = rng or np.random.default_rng(0)
    means = rng.choice(x, (n, len(x)), replace=True).mean(1)
    return tuple(np.quantile(means, [(1 - ci) / 2, (1 + ci) / 2]))


def load_agent(run_dir, ckpt="final.pt", device="cpu"):
    """Rebuild env + agent from a run folder's config.yaml and load a checkpoint.
    Returns (agent, cfg, make_eval_env) where make_eval_env(seed) builds a fresh eval env."""
    import torch

    from drl2.envs import make_env
    from drl2.sac import make_agent

    cfg = yaml.safe_load(open(Path(run_dir) / "config.yaml"))
    cfg.pop("_meta", None)
    cfg.setdefault("normalize_obs", False)   # option added after the first runs; they had none

    def make_eval_env(seed):
        return make_env(cfg["task"], seed, obs_type=cfg["obs_type"], image_size=cfg["render_size"],
                        frame_stack=cfg["frame_stack"], action_repeat=cfg["action_repeat"])

    env = make_eval_env(0)
    dev = torch.device(device)
    agent = make_agent(cfg, env.observation_space.shape, env.action_space.shape, dev)
    agent.load(Path(run_dir) / ckpt)
    return agent, cfg, make_eval_env


def label_strip(texts, width, height=28, colors=None):
    """A dark HWC uint8 strip with one centred label per panel (matplotlib text, no extra deps)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(texts)
    fig = plt.figure(figsize=(n * width / 100, height / 100), dpi=100)
    fig.patch.set_facecolor("#202020")
    for i, t in enumerate(texts):
        fig.text((i + 0.5) / n, 0.5, t, ha="center", va="center", fontsize=12, weight="bold",
                 color=(colors[i] if colors else "white"))
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return img


def side_by_side(panel_frames, labels, colors=None):
    """panel_frames: list (one per panel) of lists of HWC frames. Shorter panels hold their last
    frame. Returns a list of frames with a label strip on top."""
    n = max(len(f) for f in panel_frames)
    h, w = panel_frames[0][0].shape[:2]
    strip = label_strip(labels, w, colors=colors)
    strip = strip[:, : w * len(labels)] if strip.shape[1] >= w * len(labels) else \
        np.pad(strip, ((0, 0), (0, w * len(labels) - strip.shape[1]), (0, 0)))
    out = []
    for i in range(n):
        row = np.concatenate([f[min(i, len(f) - 1)] for f in panel_frames], axis=1)
        out.append(np.concatenate([strip, row], axis=0))
    return out


def still_grid(frames_per_row, row_labels, col_labels, path, title=None):
    """Save a grid of frames (rows x cols) as PNG + PDF with labels."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r, c = len(frames_per_row), len(frames_per_row[0])
    fig, axes = plt.subplots(r, c, figsize=(1.9 * c, 1.9 * r + (0.3 if title else 0)), dpi=150, squeeze=False)
    for i in range(r):
        for j in range(c):
            ax = axes[i, j]
            ax.imshow(frames_per_row[i][j])
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(row_labels[i], fontsize=9)
            if i == 0:
                ax.set_title(col_labels[j], fontsize=9)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}")
    plt.close(fig)
