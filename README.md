# Pixel-based SAC variants on DMControl (CENG 7822, DRL-2)

One SAC codebase; five agents differ only by config: state SAC, pixel SAC, DrQ, CURL, SAC-AE.
Tasks: cartpole-swingup, walker-walk, cheetah-run. See `docs/IMPLEMENTATION_PLAN.md`.

Code provenance (what was written by whom) is in `docs/PROVENANCE.md`.

## Setup (Windows, Python 3.12)

Python must be 3.12: dm_control's `labmaze` has no wheels for 3.13+. Use `python -m pip`, not
bare `pip`, so packages go into the env you activated.

1. Create and activate an env, then check the version:
   ```powershell
   conda create -p D:\envs\drl2 python=3.12
   conda activate D:\envs\drl2
   python --version
   ```
2. Install PyTorch for your GPU (it is not in `requirements.txt`, because the build differs):
   - **AMD (ROCm), RX 9070 XT / gfx1201:** install AMD's `rocm_sdk` wheels and then
     torch 2.9.1+rocm7.2.1 (cp312) from `repo.radeon.com/rocm/windows/rocm-rel-7.2.1/`, as on AMD's
     "PyTorch on Windows" page.
   - **NVIDIA (CUDA):** use the command pytorch.org gives for Windows + Pip + CUDA. Plain
     `pip install torch` on Windows installs a CPU-only build.
3. Install the rest and check the setup:
   ```powershell
   python -m pip install -r requirements.txt
   python scripts/smoke_test.py
   python -m pytest
   ```
   The smoke test must show the discrete GPU. If it shows an integrated GPU, set
   `HIP_VISIBLE_DEVICES` (AMD) or `CUDA_VISIBLE_DEVICES` (NVIDIA) to the discrete one.

Rendering uses `MUJOCO_GL=glfw` (set automatically on Windows), which needs a logged-in desktop.

## Benchmark

```powershell
python scripts/benchmark.py --copies 1 2 3
```
Prints env, replay-sampling and update speed with 1, 2 and 3 processes at once, RAM use, and a
projected wall time for the 100k grid. Pick the parallelism with the shortest projection that
leaves enough RAM.

## Training

Not implemented yet (Phase 2+). Planned CLI:
`python train.py --method drq --task walker-walk --seed 1 [--steps 100000] [--out_dir runs] [key=value ...]`
