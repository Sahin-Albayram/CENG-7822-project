"""Small helpers: device, seeding, soft target updates, timing.

Written by AI agent (see docs/PROVENANCE.md).
"""

import os
import random
import time

import numpy as np
import torch

# Full fp32 matmuls on both machines. TF32 is an NVIDIA-only shortcut that would make machine B's
# numbers subtly different from machine A's (IMPLEMENTATION_PLAN.md, ground rule 4).
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def get_device(name="auto"):
    """ROCm builds of torch expose the AMD GPU as 'cuda', so one code path serves both machines."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def set_seed(seed):
    """Seed Python, NumPy and torch. The env is seeded separately (make_env's `seed`)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def soft_update(net, target_net, tau):
    """Polyak averaging: theta_target <- tau * theta + (1 - tau) * theta_target.

    This is the slowly moving target network of DQN/DDPG, used by SAC for the critic target
    (SAC v2, Haarnoja et al. 2018b, sec. 4.2 / Algorithm 1).
    """
    for p, p_targ in zip(net.parameters(), target_net.parameters()):
        p_targ.data.lerp_(p.data, tau)


class Timer:
    """`with Timer() as t: ...` then `t.elapsed` (seconds). Syncs the GPU so timings are honest."""

    def __init__(self, sync_cuda=True):
        self.sync_cuda = sync_cuda and torch.cuda.is_available()

    def __enter__(self):
        if self.sync_cuda:
            torch.cuda.synchronize()
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if self.sync_cuda:
            torch.cuda.synchronize()
        self.elapsed = time.perf_counter() - self.start
        return False


def hard_exit(code=0):
    """End the process WITHOUT the normal interpreter/driver shutdown.

    On machine A some processes that used the GPU (ROCm on Windows) hang forever at exit, spinning
    one CPU core (seen 2026-12-13). Call this only after everything is saved and flushed: it skips
    Python's cleanup (atexit, finalizers) and, on Windows, DLL unload, where the hang happens.
    """
    import sys

    sys.stdout.flush()
    sys.stderr.flush()
    if sys.platform == "win32":
        import ctypes

        k32 = ctypes.windll.kernel32
        k32.TerminateProcess(k32.GetCurrentProcess(), code)
    os._exit(code)
