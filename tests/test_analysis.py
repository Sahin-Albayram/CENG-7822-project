"""Tests for analysis/ helpers. Written by AI agent (see docs/PROVENANCE.md)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from aggregate import final_scores, iqm, stratified_bootstrap  # noqa: E402
from common import bootstrap_ci  # noqa: E402


def test_iqm_drops_quartiles():
    assert iqm([0, 1, 2, 3, 4, 5, 6, 100]) == np.mean([2, 3, 4, 5])
    assert iqm(np.ones((3, 3))) == 1


def test_stratified_bootstrap_ci_brackets_point():
    rng = np.random.default_rng(0)
    scores = rng.uniform(0, 1, (5, 3))
    point, ci = stratified_bootstrap(scores, 500, rng)
    assert point.shape == (2,) and ci.shape == (2, 2)
    assert np.all(ci[0] <= point + 1e-9) and np.all(point <= ci[1] + 1e-9)
    # constant scores: zero-width interval
    p, c = stratified_bootstrap(np.full((3, 3), 0.4), 50, rng)
    assert np.allclose(c, 0.4) and np.allclose(p, 0.4)


def test_final_scores_take_last_eval_at_or_before_step():
    ev = pd.DataFrame({"method": "drq", "task": "t", "seed": 1, "env_step": [0, 50, 100, 110],
                       "return_mean": [1.0, 2.0, 3.0, 99.0]})
    assert final_scores(ev, 100).loc[("drq", "t", 1)] == 3.0


def test_bootstrap_ci_of_identical_values():
    lo, hi = bootstrap_ci([5, 5, 5])
    assert lo == hi == 5


def test_record_episode_frames_and_return():
    """drl2.evaluate.record_episode (shared by evaluate() and compare_video.py): one frame at reset
    plus one every `every` env steps; the last running return equals the episode return."""
    import torch

    from drl2.config import load_config
    from drl2.envs import make_env
    from drl2.evaluate import record_episode
    from drl2.sac import SACAgent

    env = make_env("cartpole-swingup", 0, obs_type="state", action_repeat=8)
    cfg = load_config("state_sac", ["hidden_dim=32"])
    agent = SACAgent(env.observation_space.shape, env.action_space.shape, cfg, torch.device("cpu"))
    frames, rets, total, fps = record_episode(agent, env, video_size=64, max_fps=50)
    assert frames[0].shape == (64, 64, 3) and len(frames) == len(rets)
    assert len(frames) == 1 + 1000 // 2  # cartpole dt 0.01 s -> every 2nd env step at 50 fps
    assert abs(rets[-1] - total) < 1e-6 and fps == 50
