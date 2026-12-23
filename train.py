"""Train one agent on one task with one seed.

    python train.py --method state_sac --task cartpole-swingup --seed 1 [--steps 100000] [--out_dir runs] [key=value ...]

Writes <out_dir>/<method>/<task>/seed<k>/: config.yaml, train.csv, eval.csv, final.pt,
ckpt_<step>.pt, video_<step>.mp4, done.txt (written last; the grid runner looks for final.pt).

Budget, logging and evaluation are all in ENVIRONMENT steps; one agent step = action_repeat env
steps (see docs/STUDY_NOTES.md, Phase 1).

CPU/GPU overlap: `agent.update` only queues GPU work and returns detached tensors, so the next
batch is sampled on the CPU (the slow part of a pixel batch) while the GPU is still busy.
Metrics are turned into numbers (a GPU sync) only every `log_every` env steps.

Written by AI agent (see docs/PROVENANCE.md).
"""

import argparse
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from drl2.buffer import PixelReplayBuffer, ReplayBuffer
from drl2.config import dump_config, load_config
from drl2.envs import make_env
from drl2.evaluate import evaluate
from drl2.logger import CSVLogger
from drl2.sac import make_agent
from drl2.utils import get_device, hard_exit, peak_ram_gb, set_seed


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--task", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--steps", type=int, default=None, help="env steps")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--no_hard_exit", action="store_true", help="exit normally (for tests/debugging)")
    ap.add_argument("overrides", nargs="*", help="key=value config overrides")
    return ap.parse_args()


def build_env(cfg, seed):
    return make_env(cfg["task"], seed, obs_type=cfg["obs_type"], image_size=cfg["render_size"],
                    frame_stack=cfg["frame_stack"], action_repeat=cfg["action_repeat"])


def fmt_time(s):
    return f"{int(s // 3600)}h{int(s % 3600 // 60):02d}m"


def train(cfg):
    run_dir = Path(cfg["out_dir"]) / cfg["method"] / cfg["task"] / f"seed{cfg['seed']}"
    run_dir.mkdir(parents=True, exist_ok=True)
    dump_config(cfg, run_dir / "config.yaml")
    set_seed(cfg["seed"])
    device = get_device(cfg["device"])

    env = build_env(cfg, cfg["seed"])
    eval_env = build_env(cfg, cfg["seed"] + 10_000)  # different episodes from training
    obs_shape, action_shape = env.observation_space.shape, env.action_space.shape
    pixels = cfg["obs_type"] == "pixels"
    if pixels:
        # Stores single frames at render size (CURL: 100x100, cropped by the agent).
        buffer = PixelReplayBuffer((3, cfg["render_size"], cfg["render_size"]), action_shape,
                                   cfg["replay_capacity"], cfg["frame_stack"], device)
    else:
        buffer = ReplayBuffer(obs_shape, action_shape, cfg["replay_capacity"], device)
    agent = make_agent(cfg, obs_shape, action_shape, device)

    def sample_batch():
        b = buffer.sample(cfg["batch_size"])
        if "mlr_seq_len" in cfg:  # drq_mlr: also sequences for its auxiliary loss
            b.update(buffer.sample_sequences(cfg["mlr_batch"], cfg["mlr_seq_len"]))
        return b

    repeat = cfg["action_repeat"]
    total_agent_steps = cfg["steps"] // repeat
    train_log, eval_log = CSVLogger(run_dir / "train.csv"), CSVLogger(run_dir / "eval.csv")
    ckpt_steps = set(cfg.get("checkpoint_steps") or [])
    rng = np.random.default_rng(cfg["seed"])

    def run_eval(env_step):
        final = env_step >= cfg["steps"]
        video = None
        if cfg["save_video"] == "all" or (cfg["save_video"] == "final" and final):
            video = str(run_dir / f"video_{env_step}.mp4")
        t0 = time.perf_counter()
        mean_ret, rets = evaluate(agent, eval_env, cfg["eval_episodes"], video, cfg["video_size"])
        eval_log.log({"env_step": env_step, "return_mean": mean_ret, "return_std": float(np.std(rets)),
                      "return_min": min(rets), "return_max": max(rets), "eval_s": time.perf_counter() - t0})
        print(f"[eval] env_step {env_step:>7d}  return {mean_ret:7.1f} +- {np.std(rets):5.1f}", flush=True)

    metrics = defaultdict(list)
    episode, ep_return, ep_returns = 0, 0.0, []
    done, batch = True, None
    start = last_log_time = time.perf_counter()
    last_log_step = 0

    for agent_step in range(total_agent_steps):
        env_step = agent_step * repeat  # env steps taken BEFORE this agent step

        if env_step % cfg["eval_every"] < repeat:  # crossed a multiple of eval_every (incl. 0)
            run_eval(env_step)
        for c in ckpt_steps:
            if env_step <= c < env_step + repeat:
                agent.save(run_dir / f"ckpt_{c}.pt")

        if done:
            if agent_step > 0:
                ep_returns.append(ep_return)
                episode += 1
            obs, ep_return = env.reset(), 0.0
            if pixels:
                buffer.add_first_frame(obs[-3:])

        agent.observe(obs)  # input statistics (state_sac_norm only)

        # Act: uniform random during warm-up (fills the buffer with diverse data), then pi(.|o).
        if agent_step < cfg["init_random_steps"]:
            action = rng.uniform(-1, 1, action_shape).astype(np.float32)
        else:
            action = agent.act(obs, sample=True)

        next_obs, reward, done, info = env.step(action)
        ep_return += reward
        # not_done = 1 always: DMC episodes end only by the time limit (drl2/envs.py docstring).
        if pixels:
            buffer.add(action, reward, info["frame"], not_done=1.0)
        else:
            buffer.add(obs, action, reward, next_obs, not_done=1.0)
        obs = next_obs

        # One gradient update per agent step after warm-up.
        if agent_step >= cfg["init_random_steps"]:
            if batch is None:
                batch = sample_batch()
            for k, v in agent.update(batch, agent_step).items():
                metrics[k].append(v)
            batch = sample_batch()  # prepared while the GPU runs the update

        # Train log every log_every env steps.
        env_step_after = (agent_step + 1) * repeat
        if env_step_after // cfg["log_every"] > last_log_step // cfg["log_every"]:
            now = time.perf_counter()
            fps = (env_step_after - last_log_step) / (now - last_log_time)
            eta = (cfg["steps"] - env_step_after) / max(fps, 1e-9)
            row = {"env_step": env_step_after, "episode": episode,
                   "ep_return": ep_returns[-1] if ep_returns else float("nan"),
                   "env_steps_per_s": fps, "elapsed_s": now - start, "peak_ram_gb": peak_ram_gb(),
                   "gpu_peak_gb": torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0}
            for k in agent.metric_keys:
                vals = metrics.get(k)
                row[k] = torch.stack(vals).mean().item() if vals else float("nan")
            train_log.log(row)
            metrics.clear()
            last_log_step, last_log_time = env_step_after, now
            if env_step_after % (5 * cfg["log_every"]) < repeat:
                print(f"[train] env_step {env_step_after:>7d}  ep {episode:4d}  ep_return {row['ep_return']:7.1f}  "
                      f"{fps:6.0f} env steps/s  ETA {fmt_time(eta)}", flush=True)

    # Final evaluation at the full budget, then save.
    run_eval(cfg["steps"])
    for c in ckpt_steps:
        if c == cfg["steps"]:
            agent.save(run_dir / f"ckpt_{c}.pt")
    agent.save(run_dir / "final.pt")
    train_log.close()
    eval_log.close()
    (run_dir / "done.txt").write_text(f"finished in {fmt_time(time.perf_counter() - start)}, "
                                      f"peak RAM {peak_ram_gb():.2f} GB\n")
    print(f"done: {run_dir}", flush=True)


def main():
    args = parse_args()
    named = [f"{k}={v}" for k, v in (("task", args.task), ("seed", args.seed), ("steps", args.steps),
                                     ("out_dir", args.out_dir)) if v is not None]
    cfg = load_config(args.method, args.overrides + named)  # action repeat resolved from the task
    train(cfg)
    if not args.no_hard_exit:
        hard_exit(0)  # see drl2/utils.py: avoids the ROCm-on-Windows exit hang


if __name__ == "__main__":
    main()
