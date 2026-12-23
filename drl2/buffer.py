"""Replay buffers.

ReplayBuffer       state observations, plain preallocated arrays.
PixelReplayBuffer  pixel observations, ONE uint8 frame per time step (not stacks).

Why single frames
-----------------
With frame_stack = 3, consecutive observations share 2 of their 3 frames, and obs/next_obs share
all but one. Storing (obs, next_obs) stacks would keep each frame ~6 times. One 84x84 RGB frame is
21 KB, so 100k transitions cost ~2.1 GB as single frames versus ~12.7 GB as stack pairs, which
does not fit when several runs share 31 GB of RAM. Stacks are rebuilt when a batch is sampled.

Frame indexing
--------------
Every frame gets a global index f = 0, 1, 2, ... and lives in slot f % frame_capacity. Each frame
also records the global index of its episode's first frame. A transition stores i, the index of
the newest frame of obs; next_obs's newest frame is always i + 1. The stack for i is frames
i-k+1 .. i, where indices before the episode start are replaced by the episode's first frame,
exactly like FrameStack's reset padding. A transition can be sampled only while all the frames it
needs are still in the ring.

Written by AI agent (see docs/PROVENANCE.md).
"""

import numpy as np
import torch


class ReplayBuffer:
    """Uniform replay for state vectors."""

    def __init__(self, obs_shape, action_shape, capacity, device):
        self.capacity, self.device = capacity, device
        self.obs = np.empty((capacity, *obs_shape), dtype=np.float32)
        self.next_obs = np.empty((capacity, *obs_shape), dtype=np.float32)
        self.action = np.empty((capacity, *action_shape), dtype=np.float32)
        self.reward = np.empty((capacity, 1), dtype=np.float32)
        self.not_done = np.empty((capacity, 1), dtype=np.float32)
        self.idx, self.full = 0, False

    def __len__(self):
        return self.capacity if self.full else self.idx

    def add(self, obs, action, reward, next_obs, not_done):
        i = self.idx
        self.obs[i], self.action[i], self.reward[i] = obs, action, reward
        self.next_obs[i], self.not_done[i] = next_obs, not_done
        self.idx = (self.idx + 1) % self.capacity
        self.full = self.full or self.idx == 0

    def sample(self, batch_size):
        idx = np.random.randint(0, len(self), size=batch_size)
        t = lambda a: torch.as_tensor(a[idx], device=self.device)
        return {"obs": t(self.obs), "action": t(self.action), "reward": t(self.reward),
                "next_obs": t(self.next_obs), "not_done": t(self.not_done)}


class PixelReplayBuffer:
    """Uniform replay for stacked pixel observations, storing single frames.

    Usage, once per episode then once per step:
        buf.add_first_frame(info_frame_of_reset)            # or obs[-3:] after reset
        buf.add(action, reward, next_frame, not_done)
    """

    def __init__(self, frame_shape, action_shape, capacity, frame_stack, device, frame_capacity=None):
        self.capacity, self.k, self.device = capacity, frame_stack, device
        # Each episode of T transitions needs T + 1 frames, so keep 1% spare frames; that covers
        # episodes of >= 100 agent steps (ours: 125, 250, 500). Transitions whose frames were
        # overwritten anyway are skipped at sampling time, so this only affects effective size.
        self.frame_capacity = frame_capacity or capacity + capacity // 100 + frame_stack
        self.frames = np.empty((self.frame_capacity, *frame_shape), dtype=np.uint8)
        self.frame_ep_start = np.zeros(self.frame_capacity, dtype=np.int64)
        self.num_frames = 0          # global frame counter
        self.ep_start = None         # global index of the current episode's first frame

        self.obs_frame = np.empty(capacity, dtype=np.int64)  # newest frame of obs
        self.action = np.empty((capacity, *action_shape), dtype=np.float32)
        self.reward = np.empty((capacity, 1), dtype=np.float32)
        self.not_done = np.empty((capacity, 1), dtype=np.float32)
        self.idx, self.full = 0, False

        gb = (self.frames.nbytes + self.action.nbytes + self.reward.nbytes
              + self.not_done.nbytes + self.obs_frame.nbytes + self.frame_ep_start.nbytes) / 1e9
        print(f"[PixelReplayBuffer] {self.frame_capacity} frames of {frame_shape} uint8 + "
              f"{capacity} transitions: {gb:.2f} GB")

    def __len__(self):
        return self.capacity if self.full else self.idx

    def _write_frame(self, frame):
        slot = self.num_frames % self.frame_capacity
        self.frames[slot] = frame
        self.frame_ep_start[slot] = self.ep_start
        self.num_frames += 1

    def add_first_frame(self, frame):
        """Call after env.reset() with the first single frame (3, H, W)."""
        self.ep_start = self.num_frames
        self._write_frame(frame)

    def add(self, action, reward, next_frame, not_done):
        """Transition (obs -> next_obs): obs's newest frame is the last frame written."""
        assert self.ep_start is not None, "call add_first_frame after each reset"
        i = self.idx
        self.obs_frame[i] = self.num_frames - 1
        self.action[i], self.reward[i], self.not_done[i] = action, reward, not_done
        self._write_frame(next_frame)
        self.idx = (self.idx + 1) % self.capacity
        self.full = self.full or self.idx == 0

    def _valid(self, t_idx):
        """True where every frame transition t needs is still in the frame ring."""
        lowest_kept = self.num_frames - self.frame_capacity
        newest = self.obs_frame[t_idx]
        # Check the newest frame first: if its slot was reused, the episode start stored there
        # belongs to a different frame and must not be trusted.
        ep_start = self.frame_ep_start[newest % self.frame_capacity]
        oldest_needed = np.maximum(newest - self.k + 1, ep_start)
        return (newest >= lowest_kept) & (oldest_needed >= lowest_kept)

    def _stack(self, newest):
        """(B,) global frame indices -> (B, 3k, H, W) uint8 stacks with episode-start padding."""
        ep_start = self.frame_ep_start[newest % self.frame_capacity]
        offsets = np.arange(-self.k + 1, 1)                        # e.g. [-2, -1, 0]
        idx = np.maximum(newest[:, None] + offsets, ep_start[:, None])  # pad with first frame
        stacked = self.frames[idx % self.frame_capacity]           # (B, k, 3, H, W)
        b, k, c, h, w = stacked.shape
        return stacked.reshape(b, k * c, h, w)

    def get(self, t_idx):
        """Transitions at the given transition-slot indices, as numpy arrays (used by tests)."""
        t_idx = np.asarray(t_idx)
        newest = self.obs_frame[t_idx]
        return {"obs": self._stack(newest), "action": self.action[t_idx], "reward": self.reward[t_idx],
                "next_obs": self._stack(newest + 1), "not_done": self.not_done[t_idx]}

    def sample(self, batch_size):
        """Uniform batch of valid transitions; obs/next_obs stay uint8 (the agent divides by 255)."""
        n = len(self)
        t_idx = np.random.randint(0, n, size=batch_size)
        bad = ~self._valid(t_idx)
        while bad.any():  # rare: only the oldest few transitions after the frame ring wraps
            t_idx[bad] = np.random.randint(0, n, size=int(bad.sum()))
            bad = ~self._valid(t_idx)
        batch = self.get(t_idx)
        return {k: torch.as_tensor(v, device=self.device) for k, v in batch.items()}

    def sample_sequences(self, batch_size, length):
        """Uniform batch of `length` consecutive transitions of ONE episode (drq_mlr). Returns
        seq_frames (B, length + k - 1, 3, H, W) uint8: observation i is made of frames i .. i + k - 1 (single frames,
        so overlapping stacks are not copied k times), and seq_action (B, length, A)."""
        n = len(self)

        def draw(m):
            t = np.random.randint(0, n, size=m)
            # A new episode adds one extra frame, and overwritten slots hold much newer frames. So the frame index grows by
            # exactly length - 1 over the window only if the whole window is one episode, in order.
            end = (t + length - 1) % self.capacity
            ok = (self.full | (t + length <= n)) & self._valid(t)
            return t, ok & (self.obs_frame[end] == self.obs_frame[t] + length - 1)

        t_idx, ok = draw(batch_size)
        for _ in range(1000):
            if ok.all():
                break
            t_idx[~ok], ok[~ok] = draw(int((~ok).sum()))
        assert ok.all(), "no episode in the buffer is long enough for a sequence"
        newest = self.obs_frame[t_idx]
        ep_start = self.frame_ep_start[newest % self.frame_capacity]
        idx = np.maximum(newest[:, None] + np.arange(-self.k + 1, length), ep_start[:, None])
        action = self.action[(t_idx[:, None] + np.arange(length)) % self.capacity]
        return {"seq_frames": torch.as_tensor(self.frames[idx % self.frame_capacity], device=self.device),
                "seq_action": torch.as_tensor(action, device=self.device)}
