"""DeepMind Control Suite -> a small numpy env API.

    env = make_env("walker-walk", seed=1, obs_type="pixels", image_size=84, frame_stack=3, action_repeat=2)
    obs = env.reset()                          # (9, 84, 84) uint8
    obs, reward, done, info = env.step(action) # info["frame"]: newest single frame (3, 84, 84)

Wrapper order (inner to outer):  DMCEnv -> ActionRepeat -> PixelObs -> FrameStack.
PixelObs sits outside ActionRepeat so MuJoCo renders once per AGENT step, not once per env step.

Time limits are NOT terminal states
-----------------------------------
Every DMC episode lasts exactly 1000 env steps and ends only because of this time limit; the
task itself never "fails". `done` is True at the last step so the training loop knows to reset,
but the agent must treat the transition as non-terminal (not_done = 1.0) and keep bootstrapping
from Q(s', a'). Otherwise the critic learns that states seen at step 1000 have no future, which
they do: the time limit is not part of the state the agent observes. DMC signals this with
discount = 1.0 on the last step, exposed here as info["discount"].
(Pardo et al. 2018, "Time Limits in Reinforcement Learning".)

Written by AI agent (see docs/PROVENANCE.md).
"""

import os
import sys
from collections import deque

import numpy as np

# MuJoCo reads MUJOCO_GL once, at import. Native Windows only supports glfw.
if "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "glfw" if sys.platform == "win32" else "egl"


class Box:
    """Minimal stand-in for gym.spaces.Box: shape, dtype, low, high."""

    def __init__(self, shape, low, high, dtype):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.low = np.broadcast_to(np.asarray(low, dtype=dtype), self.shape)
        self.high = np.broadcast_to(np.asarray(high, dtype=dtype), self.shape)

    def sample(self, rng=np.random):
        return rng.uniform(self.low, self.high).astype(self.dtype)


class DMCEnv:
    """One DMC task. Observations are the flattened state vector (float32)."""

    def __init__(self, task, seed):
        from dm_control import suite

        domain, task_name = task.split("-", 1)
        # e.g. "cartpole-swingup" -> domain "cartpole", task "swingup".
        self._env = suite.load(domain, task_name, task_kwargs={"random": seed})
        spec = self._env.action_spec()
        assert np.allclose(spec.minimum, -1.0) and np.allclose(spec.maximum, 1.0), (
            f"{task}: expected actions in [-1, 1], got [{spec.minimum}, {spec.maximum}]"
        )
        self.action_space = Box(spec.shape, -1.0, 1.0, np.float32)
        dim = sum(int(np.prod(v.shape)) for v in self._env.observation_spec().values())
        self.observation_space = Box((dim,), -np.inf, np.inf, np.float32)

    @property
    def physics(self):
        return self._env.physics

    def control_timestep(self):
        """Seconds of simulated time per env step (one action)."""
        return self._env.control_timestep()

    @staticmethod
    def _flatten(observation):
        return np.concatenate([np.asarray(v, dtype=np.float32).ravel() for v in observation.values()])

    def reset(self):
        return self._flatten(self._env.reset().observation)

    def step(self, action):
        ts = self._env.step(action)
        # ts.discount is 1.0 at the time limit (not terminal); see module docstring.
        return self._flatten(ts.observation), float(ts.reward or 0.0), ts.last(), {"discount": ts.discount}


class ActionRepeat:
    """Repeat each action k times and SUM the rewards (PlaNet setting). One agent step = k env steps,
    so a 1000-env-step episode is 1000 / k agent steps."""

    def __init__(self, env, k):
        self.env, self.k = env, k
        self.action_space = env.action_space
        self.observation_space = env.observation_space
        self.inner_step_callback = None  # evaluate.py sets this to record every env step on video

    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset(self):
        return self.env.reset()

    def step(self, action):
        total = 0.0
        for _ in range(self.k):
            obs, reward, done, info = self.env.step(action)
            total += reward
            if self.inner_step_callback is not None:
                self.inner_step_callback(reward)
            if done:  # stop early: the episode is over
                break
        return obs, total, done, info


class PixelObs:
    """Replace the state observation with a rendered RGB frame, channels-first uint8 (3, H, W)."""

    def __init__(self, env, size, camera_id=0):
        self.env, self.size, self.camera_id = env, size, camera_id
        self.action_space = env.action_space
        self.observation_space = Box((3, size, size), 0, 255, np.uint8)

    def __getattr__(self, name):
        return getattr(self.env, name)

    def _render(self):
        frame = self.env.physics.render(height=self.size, width=self.size, camera_id=self.camera_id)
        return np.ascontiguousarray(frame.transpose(2, 0, 1))  # HWC -> CHW

    def reset(self):
        self.env.reset()
        return self._render()

    def step(self, action):
        _, reward, done, info = self.env.step(action)
        return self._render(), reward, done, info


class FrameStack:
    """Stack the last k frames along channels: (3k, H, W). On reset the stack holds k copies of
    the first frame. info["frame"] is the newest single frame, for the single-frame replay buffer."""

    def __init__(self, env, k):
        self.env, self.k = env, k
        self.frames = deque(maxlen=k)
        self.action_space = env.action_space
        c, h, w = env.observation_space.shape
        self.observation_space = Box((c * k, h, w), 0, 255, np.uint8)

    def __getattr__(self, name):
        return getattr(self.env, name)

    def _obs(self):
        return np.concatenate(list(self.frames), axis=0)

    def reset(self):
        frame = self.env.reset()
        for _ in range(self.k):
            self.frames.append(frame)
        return self._obs()  # the first single frame is obs[-3:]

    def step(self, action):
        frame, reward, done, info = self.env.step(action)
        self.frames.append(frame)
        info = dict(info, frame=frame)
        return self._obs(), reward, done, info


def make_env(task, seed, obs_type="pixels", image_size=84, frame_stack=3, action_repeat=1):
    """Build the wrapped env. For pixels, `image_size` is the RENDER size (CURL renders 100)."""
    env = ActionRepeat(DMCEnv(task, seed), action_repeat)
    if obs_type == "state":
        return env
    if obs_type != "pixels":
        raise ValueError(f"obs_type must be 'state' or 'pixels', got {obs_type!r}")
    return FrameStack(PixelObs(env, image_size), frame_stack)
