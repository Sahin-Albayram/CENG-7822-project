"""Deterministic evaluation (a = tanh(mu)) and optional video.

The video is rendered separately at `video_size` (default 256) from the same physics state, every
env step (not only every agent step), so it plays smoothly at real time. The agent still acts on
its own small observation. The running return is drawn in the top-left corner.

Written by AI agent (see docs/PROVENANCE.md).
"""

import numpy as np

from drl2.envs import ActionRepeat

# 3x5 pixel font for the return overlay (digits, '.', '-', 'R', ':', ' '). No PIL/OpenCV needed.
_FONT = {
    "0": "111101101101111", "1": "010110010010111", "2": "111001111100111", "3": "111001111001111",
    "4": "101101111001001", "5": "111100111001111", "6": "111100111101111", "7": "111001001001001",
    "8": "111101111101111", "9": "111101111001111", ".": "000000000000010", "-": "000000111000000",
    "R": "110101110101101", ":": "000010000010000", " ": "000000000000000",
}


def draw_text(img, text, x=4, y=4, scale=3, color=(255, 255, 255)):
    """Draw `text` on an HWC uint8 image in place, with a dark box behind it."""
    w = len(text) * 4 * scale
    img[y - 2:y + 5 * scale + 2, x - 2:x + w + 1] //= 3
    for i, ch in enumerate(text):
        bits = _FONT.get(ch, _FONT[" "])
        for r in range(5):
            for c in range(3):
                if bits[r * 3 + c] == "1":
                    x0, y0 = x + (i * 4 + c) * scale, y + r * scale
                    img[y0:y0 + scale, x0:x0 + scale] = color
    return img


def _find_action_repeat(env):
    while not isinstance(env, ActionRepeat):
        env = env.env
    return env


def record_episode(agent, env, video_size=256, max_fps=50, overlay=True):
    """One deterministic episode, rendered at video_size every `every` env steps.
    Returns (frames, running_returns, total_return, fps). frames are HWC uint8; with overlay=True
    the running return is drawn on each frame. Also used by analysis/compare_video.py."""
    agent.train(False)
    repeat_env = _find_action_repeat(env)
    dt = env.control_timestep()                          # seconds per env step
    every = max(1, int(round((1.0 / dt) / max_fps)))    # subsample to <= max_fps
    fps = 1.0 / (dt * every)
    frames, rets, running, counter = [], [], [0.0], [0]

    def snap():
        f = env.physics.render(height=video_size, width=video_size, camera_id=0).copy()
        frames.append(draw_text(f, f"R:{running[0]:.0f}") if overlay else f)
        rets.append(running[0])

    def grab(reward):
        running[0] += reward
        counter[0] += 1
        if counter[0] % every == 0:
            snap()

    repeat_env.inner_step_callback = grab
    try:
        obs, done, total = env.reset(), False, 0.0
        snap()
        while not done:
            obs, reward, done, _ = env.step(agent.act(obs, sample=False))
            total += reward
    finally:
        repeat_env.inner_step_callback = None
        agent.train(True)
    return frames, rets, total, fps


def evaluate(agent, env, episodes=10, video_path=None, video_size=256, max_fps=50):
    """Run `episodes` deterministic episodes. Returns (mean_return, list_of_returns).
    If video_path is set, the first episode is saved as an MP4."""
    returns = []
    for ep in range(episodes):
        if video_path is not None and ep == 0:
            import imageio

            frames, _, total, fps = record_episode(agent, env, video_size, max_fps)
            imageio.mimsave(video_path, frames, fps=fps, macro_block_size=1)
        else:
            agent.train(False)
            obs, done, total = env.reset(), False, 0.0
            while not done:
                obs, reward, done, _ = env.step(agent.act(obs, sample=False))
                total += reward
            agent.train(True)
        returns.append(total)
    return float(np.mean(returns)), returns
