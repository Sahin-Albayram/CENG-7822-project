"""Tests for drl2/envs.py. Written by AI agent (see docs/PROVENANCE.md)."""

import numpy as np
import pytest

from drl2.envs import ActionRepeat, Box, make_env


class StubEnv:
    """Reward at inner step t is t; episode ends after `length` steps."""

    def __init__(self, length=10):
        self.length = length
        self.action_space = Box((1,), -1, 1, np.float32)
        self.observation_space = Box((1,), -np.inf, np.inf, np.float32)

    def reset(self):
        self.t = 0
        return np.zeros(1, np.float32)

    def step(self, action):
        self.t += 1
        return np.full(1, self.t, np.float32), float(self.t), self.t >= self.length, {"discount": 1.0}


def test_action_repeat_sums_rewards():
    env = ActionRepeat(StubEnv(length=10), k=4)
    env.reset()
    _, r, done, _ = env.step(np.zeros(1))
    assert r == 1 + 2 + 3 + 4 and not done
    _, r, done, _ = env.step(np.zeros(1))
    assert r == 5 + 6 + 7 + 8 and not done


def test_action_repeat_stops_at_episode_end():
    env = ActionRepeat(StubEnv(length=10), k=4)
    env.reset()
    env.step(np.zeros(1))
    env.step(np.zeros(1))
    _, r, done, _ = env.step(np.zeros(1))  # inner steps 9, 10, then the episode ends
    assert r == 9 + 10 and done


@pytest.mark.slow
@pytest.mark.parametrize("task,repeat", [("cartpole-swingup", 8), ("walker-walk", 2)])
def test_pixel_shapes_and_episode_length(task, repeat):
    env = make_env(task, seed=0, obs_type="pixels", image_size=84, frame_stack=3, action_repeat=repeat)
    obs = env.reset()
    assert obs.shape == (9, 84, 84) and obs.dtype == np.uint8
    assert env.observation_space.shape == (9, 84, 84)
    steps, done = 0, False
    while not done:
        obs, _, done, info = env.step(env.action_space.sample())
        steps += 1
        assert info["frame"].shape == (3, 84, 84)
        np.testing.assert_array_equal(obs[-3:], info["frame"])
    assert steps == 1000 // repeat
    assert info["discount"] == 1.0  # time limit, not a terminal state


@pytest.mark.slow
def test_state_shapes():
    env = make_env("cheetah-run", seed=0, obs_type="state", action_repeat=4)
    obs = env.reset()
    assert obs.ndim == 1 and obs.dtype == np.float32
    assert obs.shape == env.observation_space.shape
    assert env.action_space.shape == (6,)


@pytest.mark.slow
def test_frame_stack_reset_padding():
    env = make_env("cartpole-swingup", seed=0, image_size=64, frame_stack=3, action_repeat=8)
    obs = env.reset()
    np.testing.assert_array_equal(obs[0:3], obs[3:6])
    np.testing.assert_array_equal(obs[3:6], obs[6:9])


@pytest.mark.slow
@pytest.mark.parametrize("obs_type", ["state", "pixels"])
def test_same_seed_same_first_obs(obs_type):
    a = make_env("walker-walk", seed=3, obs_type=obs_type, action_repeat=2).reset()
    b = make_env("walker-walk", seed=3, obs_type=obs_type, action_repeat=2).reset()
    c = make_env("walker-walk", seed=4, obs_type=obs_type, action_repeat=2).reset()
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
