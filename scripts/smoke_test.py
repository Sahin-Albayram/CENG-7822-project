"""Phase 0 smoke test: is the GPU visible to PyTorch, and can dm_control render pixels?

Run from the repo root, inside the project env:
    python scripts/smoke_test.py

Works on both machines: AMD (ROCm build of torch) and NVIDIA (CUDA build). ROCm builds expose
the AMD GPU through the same `torch.cuda` API, so the code below has no vendor branches except
for printing which backend is in use.

Exit code 0 = all checks passed, 1 = something failed (read the FAIL lines).
Written by AI agent (see docs/PROVENANCE.md).
"""

import os
import platform
import sys
import time

# MuJoCo picks its OpenGL backend from MUJOCO_GL, and only at import time, so set it before
# importing dm_control. On native Windows only "glfw" works (needs a logged-in desktop).
if "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "glfw" if sys.platform == "win32" else "egl"

failures = []


def check(ok, msg):
    print(("  OK   " if ok else "  FAIL ") + msg)
    if not ok:
        failures.append(msg)


print("== Python")
print(f"  {sys.version.split()[0]} at {sys.executable}")
print(f"  host: {platform.node()}, OS: {platform.platform()}")
check(sys.version_info[:2] == (3, 12), "Python is 3.12 (labmaze has no wheels for 3.13+)")

print("\n== PyTorch")
try:
    import torch
except ImportError:
    check(False, "torch is installed (install the ROCm or CUDA wheel first, see requirements.txt)")
    sys.exit(1)

backend = "ROCm/HIP " + torch.version.hip if torch.version.hip else (
    "CUDA " + torch.version.cuda if torch.version.cuda else "CPU-only build")
print(f"  torch {torch.__version__}, backend: {backend}")
check(torch.version.hip is not None or torch.version.cuda is not None,
      "torch is a GPU build (not the CPU-only wheel)")
check(torch.cuda.is_available(), "torch.cuda.is_available()")

if torch.cuda.is_available():
    n = torch.cuda.device_count()
    for i in range(n):
        p = torch.cuda.get_device_properties(i)
        print(f"  device {i}: {p.name}, {p.total_memory / 2**30:.1f} GB")
    name = torch.cuda.get_device_name(0)
    # An integrated GPU as device 0 would make training silently slow.
    # Hide it with HIP_VISIBLE_DEVICES (AMD) or CUDA_VISIBLE_DEVICES (NVIDIA).
    looks_integrated = name.strip().endswith("Radeon(TM) Graphics") or "Intel" in name
    var = "HIP_VISIBLE_DEVICES" if torch.version.hip else "CUDA_VISIBLE_DEVICES"
    check(not looks_integrated,
          f"device 0 is the discrete GPU ('{name}'); if not, set {var} to its index")

    # Tiny real workload: catches drivers that report a GPU but fail on the first kernel.
    try:
        x = torch.randn(2048, 2048, device="cuda")
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(10):
            y = x @ x
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t) / 10 * 1e3
        check(torch.isfinite(y).all().item(), f"2048x2048 matmul on GPU ({ms:.2f} ms each)")
        conv = torch.nn.Conv2d(9, 32, 3, stride=2).cuda()  # encoder's first layer shape
        out = conv(torch.rand(8, 9, 84, 84, device="cuda"))
        check(tuple(out.shape) == (8, 32, 41, 41), f"conv2d on GPU, output {tuple(out.shape)}")
    except Exception as e:  # report, don't crash, so the render check still runs
        check(False, f"GPU compute ({type(e).__name__}: {e})")

print(f"\n== dm_control rendering (MUJOCO_GL={os.environ['MUJOCO_GL']})")
try:
    import numpy as np
    from dm_control import suite

    env = suite.load("cartpole", "swingup", task_kwargs={"random": 0})
    env.reset()
    frame = env.physics.render(height=84, width=84, camera_id=0)
    print(f"  frame shape {frame.shape}, dtype {frame.dtype}, "
          f"pixel range [{frame.min()}, {frame.max()}]")
    check(frame.shape == (84, 84, 3) and frame.dtype == np.uint8, "84x84 RGB uint8 frame")
    check(frame.std() > 0, "frame is not blank")

    t = time.perf_counter()
    for _ in range(100):
        env.step(np.zeros(env.action_spec().shape))
        env.physics.render(height=84, width=84, camera_id=0)
    ms = (time.perf_counter() - t) / 100 * 1e3
    print(f"  step + render: {ms:.2f} ms per env step")

    os.makedirs("runs", exist_ok=True)
    import imageio.v3 as iio
    iio.imwrite("runs/smoke_cartpole.png", frame)
    print("  saved runs/smoke_cartpole.png (open it: you should see the cart and pole)")
except Exception as e:
    check(False, f"dm_control render ({type(e).__name__}: {e})")

print("\n== Result: " + ("ALL CHECKS PASSED" if not failures else f"{len(failures)} FAILED"))
sys.exit(1 if failures else 0)
