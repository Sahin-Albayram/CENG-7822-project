"""Tests for drl2/buffer.py. Written by AI agent (see docs/PROVENANCE.md).

The fake env's frame number t is filled with the value t, so every stack can be checked exactly
against what FrameStack produced while "playing".
"""

import numpy as np
import torch

from drl2.buffer import PixelReplayBuffer, ReplayBuffer
from drl2.envs import Box, FrameStack

H = W = 4


class CountingFrameEnv:
    """Single-frame pixel env: every frame is filled with a global counter (mod 256)."""

    def __init__(self, ep_len):
        self.ep_len, self.counter = ep_len, 0
        self.action_space = Box((2,), -1, 1, np.float32)
        self.observation_space = Box((3, H, W), 0, 255, np.uint8)

    def _frame(self):
        f = np.full((3, H, W), self.counter % 256, np.uint8)
        self.counter += 1
        return f

    def reset(self):
        self.t = 0
        return self._frame()

    def step(self, action):
        self.t += 1
        return self._frame(), float(self.t), self.t >= self.ep_len, {}


def play(buf, ep_lens, k=3):
    """Run episodes through FrameStack and the buffer; return the reference transitions in order."""
    env = FrameStack(CountingFrameEnv(ep_lens[0]), k)
    ref = []
    for ep_len in ep_lens:
        env.env.ep_len = ep_len
        obs = env.reset()
        buf.add_first_frame(obs[-3:])
        done = False
        while not done:
            a = np.random.uniform(-1, 1, 2).astype(np.float32)
            next_obs, r, done, info = env.step(a)
            buf.add(a, r, info["frame"], not_done=1.0)
            ref.append((obs, a, r, next_obs))
            obs = next_obs
    return ref


def check_slots(buf, ref):
    """Every valid slot in the buffer must equal the matching reference transition."""
    n = len(buf)
    newest_slot = (buf.idx - 1) % buf.capacity
    for slot in range(n):
        age = (newest_slot - slot) % buf.capacity  # 0 = most recent transition
        obs, a, r, next_obs = ref[len(ref) - 1 - age]
        if not buf._valid(np.array([slot]))[0]:
            continue
        got = buf.get([slot])
        np.testing.assert_array_equal(got["obs"][0], obs)
        np.testing.assert_array_equal(got["next_obs"][0], next_obs)
        np.testing.assert_allclose(got["action"][0], a)
        assert got["reward"][0, 0] == r


def test_stacks_match_framestack_across_episode_starts():
    buf = PixelReplayBuffer((3, H, W), (2,), capacity=100, frame_stack=3, device="cpu")
    ref = play(buf, [5, 1, 2, 7])  # includes episodes shorter than the stack
    assert len(buf) == len(ref) == 15
    check_slots(buf, ref)


def test_stacks_match_after_ring_wraps():
    # Small rings so both the transition ring and the frame ring wrap several times.
    buf = PixelReplayBuffer((3, H, W), (2,), capacity=20, frame_stack=3, device="cpu", frame_capacity=22)
    ref = play(buf, [6, 3, 9, 4, 8, 5, 7, 2, 6])
    assert buf.full
    check_slots(buf, ref)
    valid = buf._valid(np.arange(len(buf)))
    assert valid.sum() >= 15  # only the oldest few transitions lose their frames


def test_sample_returns_valid_uint8_batches():
    buf = PixelReplayBuffer((3, H, W), (2,), capacity=20, frame_stack=3, device="cpu", frame_capacity=22)
    play(buf, [6, 3, 9, 4, 8, 5, 7])
    batch = buf.sample(256)
    assert batch["obs"].shape == (256, 9, H, W) and batch["obs"].dtype == torch.uint8
    assert batch["reward"].shape == (256, 1) and batch["not_done"].shape == (256, 1)
    # next_obs's newest frame is one frame after obs's newest frame (mod 256 counter).
    diff = (batch["next_obs"][:, -1, 0, 0].int() - batch["obs"][:, -1, 0, 0].int()) % 256
    assert torch.all(diff == 1)


def test_memory_for_100k_frames():
    frames = 100_000 * 3 * 84 * 84  # bytes, uint8
    assert abs(frames / 1e9 - 2.1) < 0.05


def test_state_buffer_roundtrip():
    buf = ReplayBuffer((5,), (2,), capacity=10, device="cpu")
    for t in range(13):  # wraps
        buf.add(np.full(5, t), np.zeros(2), t, np.full(5, t + 1), 1.0)
    assert len(buf) == 10
    b = buf.sample(64)
    assert torch.all(b["next_obs"][:, 0] - b["obs"][:, 0] == 1)
    assert torch.all(b["obs"][:, 0] >= 3)  # oldest three were overwritten


def test_sequences_match_the_played_episodes():
    """Every sampled window equals `length` consecutive reference observations and actions of one episode,
    including windows at an episode start (padded) and after the ring has wrapped."""
    for capacity, eps in ((200, [9, 12, 30, 7]), (40, [12, 12, 12, 12, 12, 12])):
        buf = PixelReplayBuffer((3, H, W), (2,), capacity, 3, "cpu")
        ref = play(buf, eps)
        starts = {}                                    # action -> position in ref (actions are unique)
        ep_of = np.repeat(np.arange(len(eps)), eps)
        for i, r in enumerate(ref):
            starts[r[1].tobytes()] = i
        s = buf.sample_sequences(300, 6)
        assert s["seq_frames"].shape == (300, 8, 3, H, W) and s["seq_action"].shape == (300, 6, 2)
        seen = set()
        for frames, action in zip(s["seq_frames"].numpy(), s["seq_action"].numpy()):
            i = starts[action[0].tobytes()]
            seen.add(i)
            assert ep_of[i] == ep_of[i + 5]
            for j in range(6):
                assert (action[j] == ref[i + j][1]).all()
                assert (frames[j:j + 3].reshape(9, H, W) == ref[i + j][0]).all()
        assert any(i == 0 or ep_of[i] != ep_of[i - 1] for i in seen)     # episode starts are sampled too
