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
class RunningNorm:
    """Running mean / variance per observation dimension (Welford's online algorithm).

    normalize(x) = clip((x - mean) / std, -clip, clip), so every dimension has a similar scale.
    update() is called once per training observation; evaluation only reads the statistics."""

    def __init__(self, shape, device, clip=10.0):
        self.clip = clip
        self.count = torch.zeros((), dtype=torch.float64, device=device)
        self.mean = torch.zeros(shape, dtype=torch.float64, device=device)
        self.m2 = torch.zeros(shape, dtype=torch.float64, device=device)  # sum of squared deviations

    @torch.no_grad()
    def update(self, x):
        x = torch.as_tensor(x, device=self.mean.device).double()
        self.count += 1
        delta = x - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (x - self.mean)

    def normalize(self, x):
        if self.count < 2:  # no statistics yet (the evaluation at step 0)
            return x
        std = (self.m2 / self.count).sqrt().clamp_min(1e-2)  # floor: a constant dimension stays finite
        return ((x - self.mean.float()) / std.float()).clamp(-self.clip, self.clip)

    def state_dict(self):
        return {"count": self.count.cpu(), "mean": self.mean.cpu(), "m2": self.m2.cpu()}

    def load_state_dict(self, sd):
        for k in ("count", "mean", "m2"):
            getattr(self, k).copy_(sd[k])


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
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32")  # own handle: argtypes set here do not leak to other code
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
        k32.TerminateProcess(k32.GetCurrentProcess(), code)
    os._exit(code)


def peak_ram_gb():
    """Peak resident memory of this process so far, in GB (Windows: PeakWorkingSetSize)."""
    import sys

    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        k32 = ctypes.WinDLL("kernel32")  # own handle: argtypes set here do not leak to other code
        k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
        return pmc.PeakWorkingSetSize / 1e9
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # Linux: KB
