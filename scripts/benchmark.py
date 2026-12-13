"""Phase 1 benchmark: how fast is one machine, and how many runs should it do at once?

Measures, per process:
  (a) env:    agent steps with pixel rendering, per task at its action repeat -> ms/agent step
  (b) sample: PixelReplayBuffer.sample(512) from a full 100k-frame buffer      -> ms/batch
  (c) update: a DrQ-sized dummy update on random tensors (encoder + twin critic, K = M = 2,
              actor step every 2nd update), batch 512 and batch 128            -> ms/update

The networks here are a throwaway stand-in of the right size, NOT the real agent (that is
drl2/networks.py, Phase 2-3). They only exist to time the GPU.

Usage (repo root, project env active):
    python scripts/benchmark.py                 # one process
    python scripts/benchmark.py --copies 2      # 2 processes at once (same for 3)
    python scripts/benchmark.py --copies 1 2 3  # all three, one after another, plus a projection

Written by AI agent (see docs/PROVENANCE.md).
"""

import argparse
import ctypes
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

TASKS = {"cartpole-swingup": 8, "walker-walk": 2, "cheetah-run": 4}
ENV_STEPS_PER_TASK = 1000  # environment steps measured per task (= 1000 / repeat agent steps)


# ----------------------------------------------------------------------------------------------
# Memory (no psutil): system-wide used RAM, sampled while the children run.
def used_ram_gb():
    if sys.platform == "win32":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        s = MEMORYSTATUSEX()
        s.dwLength = ctypes.sizeof(s)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        return (s.ullTotalPhys - s.ullAvailPhys) / 1e9
    info = dict(line.split(":", 1) for line in open("/proc/meminfo"))
    kb = lambda k: int(info[k].split()[0])
    return (kb("MemTotal") - kb("MemAvailable")) / 1e6


# ----------------------------------------------------------------------------------------------
# Worker: the actual measurements, run inside one process.
def bench_env():
    import numpy as np
    from drl2.envs import make_env

    out = {}
    for task, repeat in TASKS.items():
        env = make_env(task, seed=0, obs_type="pixels", image_size=84, frame_stack=3, action_repeat=repeat)
        env.reset()
        n = ENV_STEPS_PER_TASK // repeat
        t0 = time.perf_counter()
        for _ in range(n):
            _, _, done, _ = env.step(env.action_space.sample())
            if done:
                env.reset()
        ms = (time.perf_counter() - t0) * 1000 / n
        out[task] = {"ms_per_agent_step": ms, "ms_per_env_step": ms / repeat}
    return out


def bench_sample(device):
    import numpy as np
    from drl2.buffer import PixelReplayBuffer
    from drl2.utils import Timer

    buf = PixelReplayBuffer((3, 84, 84), (6,), capacity=100_000, frame_stack=3, device=device)
    frame = np.random.randint(0, 256, (3, 84, 84), dtype=np.uint8)
    action = np.zeros(6, np.float32)
    for t in range(100_000):  # fill completely so RAM is really committed
        if t % 250 == 0:
            buf.add_first_frame(frame)
        buf.add(action, 0.0, frame, 1.0)
    for _ in range(3):
        buf.sample(512)
    with Timer() as t:
        for _ in range(50):
            buf.sample(512)
    return {"ms_per_sample_512": t.elapsed * 1000 / 50}


def bench_update(device, batch_size, conv_grad="native", n_updates=200):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from drl2.augment import random_shift
    from drl2.fastconv import make_conv
    from drl2.utils import Timer

    # Stand-in networks with the sizes from IMPLEMENTATION_PLAN.md section 3.1.
    def encoder():
        return nn.Sequential(
            make_conv(conv_grad, 9, 32, 3, stride=2), nn.ReLU(), make_conv(conv_grad, 32, 32, 3), nn.ReLU(),
            make_conv(conv_grad, 32, 32, 3), nn.ReLU(), make_conv(conv_grad, 32, 32, 3), nn.ReLU(), nn.Flatten(),
            nn.Linear(32 * 35 * 35, 50), nn.LayerNorm(50), nn.Tanh())

    def q_head():
        return nn.Sequential(nn.Linear(50 + 6, 1024), nn.ReLU(), nn.Linear(1024, 1024), nn.ReLU(), nn.Linear(1024, 1))

    class Critic(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc, self.q1, self.q2 = encoder(), q_head(), q_head()

        def forward(self, o, a, detach=False):
            h = self.enc(o)
            h = h.detach() if detach else h
            ha = torch.cat([h, a], 1)
            return self.q1(ha), self.q2(ha)

    critic, critic_t = Critic().to(device), Critic().to(device)
    actor = nn.Sequential(nn.Linear(50, 1024), nn.ReLU(), nn.Linear(1024, 1024), nn.ReLU(), nn.Linear(1024, 12)).to(device)
    c_opt = torch.optim.Adam(critic.parameters(), lr=1e-3)
    a_opt = torch.optim.Adam(actor.parameters(), lr=1e-3)

    B, K, M = batch_size, 2, 2
    obs = torch.randint(0, 256, (B, 9, 84, 84), dtype=torch.uint8, device=device)
    nxt = torch.randint(0, 256, (B, 9, 84, 84), dtype=torch.uint8, device=device)
    act = torch.rand(B, 6, device=device) * 2 - 1
    rew = torch.rand(B, 1, device=device)

    def step(i):
        with torch.no_grad():
            ys = []
            for _ in range(K):
                o2 = random_shift(nxt).float() / 255
                a2 = torch.tanh(actor(critic.enc(o2))[:, :6])
                q1, q2 = critic_t(o2, a2)
                ys.append(rew + 0.99 * torch.min(q1, q2))
            y = torch.stack(ys).mean(0)
        loss = 0
        for _ in range(M):
            q1, q2 = critic(random_shift(obs).float() / 255, act)
            loss = loss + F.mse_loss(q1, y) + F.mse_loss(q2, y)
        c_opt.zero_grad()
        (loss / M).backward()
        c_opt.step()
        if i % 2 == 0:
            h = critic.enc(random_shift(obs).float() / 255).detach()
            a_new = torch.tanh(actor(h)[:, :6])
            q1, q2 = critic(random_shift(obs).float() / 255, a_new, detach=True)
            a_loss = -torch.min(q1, q2).mean()
            a_opt.zero_grad()
            a_loss.backward()
            a_opt.step()

    for i in range(10):  # warm-up: kernel selection, allocator
        step(i)
    with Timer() as t:
        for i in range(n_updates):
            step(i)
    out = {f"ms_per_update_b{batch_size}_{conv_grad}": t.elapsed * 1000 / n_updates}
    if torch.cuda.is_available():
        out[f"gpu_peak_gb_b{batch_size}_{conv_grad}"] = torch.cuda.max_memory_allocated() / 1e9
    return out


def worker():
    import torch
    from drl2.utils import get_device

    device = get_device()
    res = {"device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    res["env"] = bench_env()
    res.update(bench_sample(device))
    for conv_grad in ("native", "unfold"):
        res.update(bench_update(device, 512, conv_grad))
        res.update(bench_update(device, 128, conv_grad))
    print("RESULT " + json.dumps(res), flush=True)


# ----------------------------------------------------------------------------------------------
# Parent: launch N workers at once, watch RAM, summarise.
def run_copies(n):
    base_ram = used_ram_gb()
    peak = [base_ram]
    stop = threading.Event()

    def watch():
        while not stop.is_set():
            peak[0] = max(peak[0], used_ram_gb())
            time.sleep(0.5)

    threading.Thread(target=watch, daemon=True).start()
    t0 = time.perf_counter()
    procs = [subprocess.Popen([sys.executable, __file__, "--worker"], stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, cwd=REPO) for _ in range(n)]
    outputs = [p.communicate()[0] for p in procs]
    wall = time.perf_counter() - t0
    stop.set()

    results = []
    for p, out in zip(procs, outputs):
        line = next((l for l in out.splitlines() if l.startswith("RESULT ")), None)
        if p.returncode != 0 or line is None:
            print(out)
            raise SystemExit(f"worker failed (exit {p.returncode})")
        results.append(json.loads(line[len("RESULT "):]))
    return results, wall, peak[0] - base_ram


def mean(xs):
    return sum(xs) / len(xs)


def summarise(n, results, wall, ram):
    print(f"\n=== {n} process(es) at once  (wall {wall:.0f} s, extra RAM at peak {ram:.1f} GB)")
    print(f"  device: {results[0]['device']}")
    for task in TASKS:
        ms = mean([r["env"][task]["ms_per_agent_step"] for r in results])
        print(f"  env {task:18s} {ms:7.2f} ms/agent step ({ms / TASKS[task]:.2f} ms/env step)")
    for key in ("ms_per_sample_512", "ms_per_update_b512_native", "ms_per_update_b128_native",
                "ms_per_update_b512_unfold", "ms_per_update_b128_unfold"):
        print(f"  {key:22s} {mean([r[key] for r in results]):7.2f}")
    for key in ("gpu_peak_gb_b512_native", "gpu_peak_gb_b512_unfold"):
        if key in results[0]:
            print(f"  {key:22s} {max(r[key] for r in results):7.2f} GB (per process)")


def project(n, results, conv_grad):
    """Hours for the 100k grid (36 runs: 4 methods x 3 tasks x 3 seeds), if this machine ran it all
    with n processes at once. A run = (100k / repeat) agent steps, each: env step + sample + update."""
    sample = mean([r["ms_per_sample_512"] for r in results])
    upd512 = mean([r[f"ms_per_update_b512_{conv_grad}"] for r in results])
    upd128 = mean([r[f"ms_per_update_b128_{conv_grad}"] for r in results])
    total_ms = 0.0
    for task, repeat in TASKS.items():
        env_ms = mean([r["env"][task]["ms_per_agent_step"] for r in results])
        agent_steps = 100_000 // repeat
        # per seed: state_sac (cheap, count as env-only), pixel_sac (b128), drq (b512), curl (b512)
        per_seed = agent_steps * (env_ms + (env_ms + sample + upd128) + 2 * (env_ms + sample + upd512))
        total_ms += 3 * per_seed
    hours = total_ms / 1000 / 3600 / n  # n runs progress in parallel at the measured per-process speed
    eval_overhead = 1.1  # 10 eval episodes every 10k env steps, roughly +10%
    print(f"  projected 100k grid (36 runs), conv_grad={conv_grad}, this machine alone: {hours * eval_overhead:.1f} h "
          f"({hours * eval_overhead / 2:.1f} h if split evenly across two equal machines)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--copies", type=int, nargs="+", default=[1])
    args = ap.parse_args()
    if args.worker:
        worker()
        return
    for n in args.copies:
        results, wall, ram = run_copies(n)
        summarise(n, results, wall, ram)
        for conv_grad in ("native", "unfold"):
            project(n, results, conv_grad)


if __name__ == "__main__":
    main()
