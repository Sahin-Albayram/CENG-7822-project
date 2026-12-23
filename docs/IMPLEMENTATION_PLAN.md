# Implementation plan: pixel-based SAC variants on DMControl (CENG 7822, DRL-2)

This file is the spec for a coding agent. Follow it phase by phase. Each phase ends with a
**STOP** gate: run the listed checks, report the results to the user, and wait for the user's
go before starting the next phase. Never start a method until the one before it passes its gate.

Background docs (read-only context for the agent; ask the user for them if they are not in the repo):
- Project plan: https://claude.ai/artifact/U9spuwqGes4DF9KSB4QxGY
- Compute plan (hardware, ROCm, memory math): https://claude.ai/artifact/HMSY4yL9k2ujjKE7Zjcydz

---

## 0. Goal and ground rules

**Goal.** One SAC codebase in which five agents differ only by config switches, evaluated on three
DeepMind Control Suite tasks from pixels:

| Method | Observation | Encoder trained by | Extra |
| --- | --- | --- | --- |
| `state_sac` | proprioceptive state vector | no encoder | upper reference |
| `pixel_sac` | 3 stacked 84×84 RGB frames | critic loss | lower reference |
| `drq` | 3 stacked 84×84 frames | critic loss | random shift; target averaged over K, loss over M augmentations |
| `curl` | 3 stacked 100×100 frames, random-cropped to 84 | critic loss + InfoNCE | momentum key encoder, bilinear W |
| `sac_ae` | 3 stacked 84×84 frames | critic loss + reconstruction | deconv decoder, latent L2 penalty |

Tasks: `cartpole-swingup`, `walker-walk`, `cheetah-run`. Budget: 100k **environment** steps
(main grid), 500k as an extension. Seeds: 1, 2, 3.

**Ground rules for the agent.**
1. **The user must be able to learn from this code.** Every non-trivial line of RL logic gets a
   short comment that names the equation or paper section it implements (e.g.
   `# SAC v2 eq. (18): temperature loss`). Prefer plain, explicit PyTorch over clever abstractions.
   No external RL libraries (no stable-baselines, no torchrl agents). Allowed: torch, numpy,
   dm_control, mujoco, pyyaml, pandas, matplotlib, rliable, imageio, pytest.
2. **Honesty.** The course requires marking own code vs. external utilities. Keep
   `docs/PROVENANCE.md` up to date: one row per file with "written by AI agent / written by
   students / adapted from <URL>". Never copy code from the reference repos (DrQ, CURL, SAC-AE);
   reading them for hyper-parameters is fine, and say so in PROVENANCE.
3. **Do not install system software or change drivers, and do not run anything as admin.** Python
   packages inside the project env are fine once the user has created it (Phase 0).
4. Device-agnostic code: `device = torch.device("cuda" if torch.cuda.is_available() else "cpu")`.
   (ROCm PyTorch exposes the AMD GPU through `torch.cuda`; the same code runs on machine B's
   NVIDIA GPU via CUDA.) No CUDA-only or ROCm-only extras (no custom kernels, no vendor-specific
   flags). Set `torch.backends.cuda.matmul.allow_tf32 = False` and
   `torch.backends.cudnn.allow_tf32 = False` in `utils.py` so both machines use full fp32 math.
5. Store pixels as `uint8` everywhere until they reach the GPU; divide by 255 there.
6. Do not commit run outputs, checkpoints or videos. Commit code in small commits, one per step.
7. Write a `docs/STUDY_NOTES.md` entry at the end of every phase (see each phase's "Explain"
   list): short answers, in plain language, to the questions listed. The user will study these.

---

## 1. Target platforms

Two team members run the same code on two machines.

| | Machine A (Şahin) | Machine B (teammate) |
| --- | --- | --- |
| OS | Windows 11 | Windows (version TBD) |
| GPU | AMD Radeon RX 9070 XT 16 GB, ROCm (**no CUDA**) | NVIDIA (model/VRAM TBD), CUDA |
| CPU / RAM | Ryzen 7 7800X3D, 31 GB | TBD |
| PyTorch | AMD ROCm wheel for gfx1201 | CUDA wheel from pytorch.org |
| GPU selection | `HIP_VISIBLE_DEVICES` | `CUDA_VISIBLE_DEVICES` |
| `--out_dir` | `D:\drl2_runs` (C: has little free space) | default `runs/` or own choice |

Shared:
- RAM is the binding limit: replay buffers must store **single frames**, not stacks (see 4.2).
- Rendering: `MUJOCO_GL=glfw` on native Windows (needs a logged-in desktop session), both machines.
  Fallback WSL2 Ubuntu: `MUJOCO_GL=egl`, or `osmesa` if EGL fails.
- Python 3.12 (dm_control's `labmaze` has no wheels for 3.13).
- Default `--out_dir` is `runs/` in the repo (git-ignored); each machine overrides as needed.
- Results are not bit-identical across GPUs even with the same seed; every run records the
  machine (hostname, GPU name, torch build) in its `config.yaml`. Timing numbers are reported
  per machine, never mixed in one table.

---

## 2. Repository layout (create in Phase 1)

```
CENG-7822-project/
├── README.md               setup, how to reproduce every figure, provenance summary
├── requirements.txt        pinned; torch NOT listed (ROCm wheel on A, CUDA wheel on B; see README)
├── .gitignore              runs/, *.pt, *.mp4, __pycache__/, .pytest_cache/
├── configs/
│   ├── base.yaml           shared hyper-parameters, each with a source comment
│   ├── tasks.yaml          per-task action repeat
│   ├── state_sac.yaml      overrides only
│   ├── pixel_sac.yaml
│   ├── drq.yaml
│   ├── curl.yaml
│   └── sac_ae.yaml
├── drl2/
│   ├── __init__.py
│   ├── config.py           load base + method yaml + CLI overrides -> dict; dump resolved yaml
│   ├── envs.py             make_env, ActionRepeat, PixelObs, FrameStack (DMC -> numpy API)
│   ├── buffer.py           ReplayBuffer (state) and PixelReplayBuffer (single-frame uint8)
│   ├── augment.py          random_shift (DrQ), random_crop, center_crop (CURL)
│   ├── networks.py         mlp, Encoder, Actor, Critic, Decoder
│   ├── sac.py              SACAgent: act(), update(), save/load
│   ├── drq.py              DrQ update (subclass or strategy of SACAgent)
│   ├── curl.py             CURL head + update
│   ├── sac_ae.py           SAC-AE update
│   ├── evaluate.py         deterministic evaluation episodes, optional video
│   ├── logger.py           CSV logger (train.csv, eval.csv)
│   └── utils.py            set_seed, soft_update, Timer, device
├── train.py                entry point
├── scripts/
│   ├── smoke_test.py       GPU + dm_control render check
│   ├── benchmark.py        ms per update per method, ms per env step
│   └── run_grid.ps1        methods × tasks × seeds, N parallel processes
├── analysis/
│   ├── plots.py            learning curves (mean + 95% bootstrap CI band), per task
│   └── aggregate.py        IQM + CIs with rliable, "fraction of gap closed" table
├── tests/                  pytest unit tests (see each phase)
├── docs/
│   ├── IMPLEMENTATION_PLAN.md   this file
│   ├── PROVENANCE.md
│   └── STUDY_NOTES.md
└── report/                 LaTeX progress/final report (user's template), figures/
```

CLI: `python train.py --method drq --task walker-walk --seed 1 [--steps 100000] [--out_dir runs] [key=value overrides]`

Run folder: `<out_dir>/<method>/<task>/seed<k>/` containing `config.yaml` (fully resolved,
including git commit hash, torch/dm_control versions, hostname, GPU name and backend
(ROCm/CUDA)), `train.csv`, `eval.csv`,
`final.pt`, optional `video_<step>.mp4`.

---

## 3. Hyper-parameters

Values below are the commonly used DMC-100k settings. **The agent must verify each value against
the cited appendix table before Phase 3 and record the source next to it in `base.yaml`.**
If a paper disagrees with this table, the paper wins; note the change in STUDY_NOTES.

**Status (13 Dec): verified.** `configs/base.yaml` and the method yamls now cite the exact
table for every value; deviations are marked DEVIATION. Summary in STUDY_NOTES, Phase 3.

### 3.1 Shared (all methods unless overridden)

| Key | Value | Source to verify |
| --- | --- | --- |
| frame_stack | 3 | SAC-AE / CURL / DrQ |
| image_size | 84 | all |
| action_repeat | cartpole 8, walker 2, cheetah 4 | PlaNet setting used by CURL & DrQ |
| replay_capacity | 100_000 transitions | DrQ, CURL |
| init_random_steps | 1000 agent steps (uniform random actions, no updates) | DrQ |
| discount γ | 0.99 | all |
| optimizer | Adam | all |
| lr (actor, critic, encoder) | 1e-3 (CURL uses 2e-4 for cheetah) | DrQ Table, CURL Table |
| batch_size | 512 (DrQ, CURL); 128 (SAC-AE, pixel SAC as in SAC-AE paper) | papers; decide one value for pixel_sac and document it |
| critic Q-head τ | 0.01 | DrQ, CURL |
| encoder τ | 0.05 | DrQ, CURL |
| critic target update every | 2 agent steps | DrQ, CURL |
| actor update every | 2 agent steps | DrQ, CURL |
| init temperature α | 0.1 | DrQ, CURL |
| α lr / Adam β1 | 1e-4 / 0.5 | SAC-AE, CURL |
| target entropy | −|A| | SAC v2 |
| actor log-std bounds | [−10, 2] | SAC-AE, DrQ |
| hidden dim / depth | 1024, 2 hidden layers | DrQ, CURL |
| encoder | 4 conv layers, 32 filters, 3×3, stride 2 then 1,1,1; ReLU | SAC-AE |
| feature dim | 50, then LayerNorm, then tanh | SAC-AE |
| eval | every 10k env steps, 10 episodes, deterministic (tanh(mean)) | DrQ, CURL |

### 3.2 Method-specific

| Method | Key | Value |
| --- | --- | --- |
| state_sac | batch_size | 1024 (verify; SAC on DMC states commonly uses 1024 or 256) |
| state_sac | encoder | none: actor/critic MLPs take the state vector directly |
| drq | pad | 4 (replicate padding), then random 84×84 crop |
| drq | K (target augs), M (loss augs) | 2, 2 |
| curl | render size | 100×100, random 84 crop for training, center 84 crop when acting/evaluating |
| curl | W | learned bilinear matrix, feature_dim × feature_dim |
| curl | key encoder | EMA of query encoder with encoder τ 0.05 |
| curl | contrastive lr | same as encoder lr |
| sac_ae | decoder | mirror of encoder: linear → 4 deconv layers → 3·frame_stack channels |
| sac_ae | decoder lr | 1e-3 |
| sac_ae | decoder weight decay λ_θ | 1e-7 |
| sac_ae | latent L2 penalty λ_z | 1e-6 |
| sac_ae | reconstruction target | obs preprocessed to 5-bit + noise, as in SAC-AE (verify) |
| sac_ae | decoder update every | 1 step |

---

## 4. Module specifications

### 4.1 `envs.py`
- `make_env(task: str, seed: int, obs_type: "state"|"pixels", image_size: int, frame_stack: int, action_repeat: int)`.
  `task` like `"walker-walk"` → `suite.load("walker", "walk", task_kwargs={"random": seed})`.
- Exposes a small numpy API: `reset() -> obs`, `step(a) -> (obs, reward, done, info)`,
  `observation_space.shape`, `action_space.shape/low/high`.
- `ActionRepeat(k)`: repeat action k times, **sum** rewards, stop early if the episode ends.
- `PixelObs`: render `physics.render(h, w, camera_id=0)` (camera 2 for quadruped, not used here),
  return channels-first `uint8` (3, H, W).
- `FrameStack(k)`: on reset, fill the stack with k copies of the first frame. Output (3k, H, W).
- Actions are in [−1, 1] for all three tasks; assert this.
- `info["discount"]`: DMC episodes end only by time limit (1000 env steps), so the agent must
  treat them as **not terminal**: store `not_done = 1.0` for every transition. Document this.
- Also return `info["frame"]` = the newest single frame (3, H, W) for the single-frame buffer.

**Tests (`tests/test_envs.py`):** obs shapes for each obs_type; an episode is 1000/k agent steps;
reward of ActionRepeat equals the sum of k inner rewards (use a stub env); same seed → same
first observation.

### 4.2 `buffer.py`
- `ReplayBuffer` (state): preallocated float32 arrays for obs, action, reward, next_obs, not_done.
- `PixelReplayBuffer` (pixels): stores **one uint8 frame per time step**, not stacks.
  - Arrays: `frames[capacity_frames, 3, H, W] uint8`, plus per transition `action`, `reward`,
    `not_done`, and the frame index of `obs`'s newest frame.
  - Stack reconstruction at sample time: for newest-frame index i, the stack is frames
    `i-k+1 … i`, where any index before the episode's first frame is replaced by the episode's
    first frame (same as FrameStack's reset padding). `next_obs` uses i+1.
  - Ring buffer: when full, overwrite oldest; a transition is valid for sampling only if all
    frames it needs are still in the buffer and belong to the same episode.
  - `sample(batch_size) -> dict of torch tensors on device`, obs/next_obs as uint8 on device
    (convert to float in the agent).
  - CURL needs 100×100 frames in the buffer; the agent crops.
- Memory sanity: print estimated bytes at construction.

**Tests (`tests/test_buffer.py`):** using a fake env whose frame t is filled with value t, verify
that sampled obs/next_obs stacks equal what FrameStack would have produced, including across
episode starts and after the ring wraps; memory for 100k frames of 3×84×84 ≈ 2.1 GB.

### 4.3 `augment.py`
- `random_shift(x, pad=4)`: replicate-pad by 4, random crop back to original size, independent
  shift per sample. Vectorised (e.g. via `F.grid_sample` with integer shifts, or unfold/indexing);
  no Python loop over the batch.
- `random_crop(x, out=84)`: independent random crop per sample (CURL).
- `center_crop(x, out=84)`.

**Tests:** output shapes; shift of 0 returns the input; different samples get different shifts;
center crop of 100→84 takes pixels 8:92.

### 4.4 `networks.py`
- `Encoder(obs_shape, feature_dim=50)`: input uint8 → `/255.` (do the conversion in the agent,
  once) → conv stack (§3.1) → flatten → Linear → LayerNorm → tanh. Method
  `forward(obs, detach=False)`; when `detach=True`, the conv output is detached (used by the
  actor). Method `copy_conv_weights_from(other)` to tie actor and critic conv weights (SAC-AE style).
- `Actor(encoder, action_dim, hidden=1024)`: tanh-squashed Gaussian; returns `mu, pi, log_pi,
  log_std`; log-prob correction for tanh: `log_pi -= sum(log(1 - tanh(u)^2 + 1e-6))`;
  log-std squashed into [−10, 2] with tanh rescaling.
- `Critic(encoder, action_dim, hidden=1024)`: two Q heads (twin Q).
- `Decoder(feature_dim, obs_shape)` for SAC-AE.
- Orthogonal init for Linear and conv (delta-orthogonal for conv as in SAC-AE / DrQ).

**Tests:** shapes for state and pixel inputs; `log_pi` finite for extreme actions; with
`detach=True` the encoder receives no gradient from the actor loss.

### 4.5 `sac.py` — `SACAgent`
- Owns: critic (with encoder), critic_target (deep copy), actor (shares the critic's conv
  weights, uses `detach=True`), `log_alpha`, three optimizers (+ method extras).
- `act(obs, sample: bool)`: no grad; no augmentation; CURL center-crops first. `sample=True` during
  training, `False` (tanh(mu)) for eval.
- `update(batch, step)`, in this order (each line commented with its equation):
  1. obs, next_obs → float /255 on device.
  2. Critic target under `no_grad`: `a' ~ π(·|o')`,
     `y = r + γ · not_done · (min(Q1', Q2')(o', a') − α · log π(a'|o'))` using the **target** critic.
  3. Critic loss `MSE(Q1(o,a), y) + MSE(Q2(o,a), y)`; backprop into critic heads **and encoder**.
  4. Every `actor_update_freq` steps: actor loss `E[α log π(ã|o) − min(Q1,Q2)(o, ã)]` with the
     encoder output **detached**; temperature loss `−(log_alpha · (log_pi + target_entropy).detach()).mean()`.
  5. Every `critic_target_update_freq` steps: soft-update Q heads with τ_Q and encoder with τ_enc.
  6. Return a dict of scalars for logging (critic_loss, actor_loss, alpha, entropy, q_mean).
- `state_sac`: same class with an identity encoder (no conv, no LayerNorm).

### 4.6 `drq.py`
- Overrides the critic part of `update`:
  - target: compute y for K independent `random_shift` augmentations of o' and average them.
  - loss: compute the critic loss on M independent augmentations of o (same y), average.
  - actor and α use one augmented o (as in DrQ).
- Comment where this differs from pixel SAC; that difference is what the report explains.

### 4.7 `curl.py`
- `CURLHead`: `W` (feature_dim × feature_dim), `compute_logits(z_a, z_pos) = z_a W z_posᵀ`,
  subtract row max for stability.
- In `update`: anchor = random_crop(o), positive = another random_crop(o). Critic/actor use the
  anchor crop (verify in CURL Algorithm). `z_a = encoder(anchor)`, `z_pos = key_encoder(positive)`
  under no_grad (key encoder = the critic target's encoder). Labels = `arange(B)`; cross-entropy.
  Gradient updates the encoder and W, with its own optimizer.
- Log contrastive accuracy (argmax of logits == label) — should rise from ~1/B.

### 4.8 `sac_ae.py`
- Decoder on the critic encoder's latent; loss = `MSE(recon, target_obs) + λ_z · ||z||²/2`,
  decoder with weight decay λ_θ. Gradient flows into the encoder.
- Follow SAC-AE's observation preprocessing for the target (verify bit depth and noise).

### 4.9 `train.py`
Loop (agent steps): random actions for `init_random_steps`, then `act(sample=True)`; one
`update` per agent step after warm-up; env steps = agent steps × action_repeat. **All logging and
the budget are in env steps.** Evaluate at env step 0 and every 10k. Log train metrics every
1k env steps. Save `final.pt`. Seed Python, NumPy, torch and the env. Print an ETA.

### 4.10 `evaluate.py`, `logger.py`
- `evaluate(agent, env, episodes=10, video_path=None)` → mean and per-episode returns.
- Video: when `video_path` is given, record the first eval episode at `video_size` (default 256)
  from the same physics state, via a separate `physics.render` call; the agent still sees its
  84×84 (or 100×100) observation. Overlay the running return. Default: video only at the final
  eval (`save_video: final`); `all` records every eval.
- Checkpoints: save `ckpt_<env_step>.pt` at the steps in `checkpoint_steps` (default 0, 20k, 50k,
  100k) for the learning-progress montage (§4.13). ~10–20 MB each; never committed.
- CSV logger appends rows, flushes every write (runs may be killed).

### 4.11 `scripts/run_grid.ps1`
> **As built (Phase 6):** `scripts/run_grid.py` (Python instead of PowerShell: same behaviour on
> both machines, plus a GPU-memory check for stray python processes, a stall watchdog and `--status`).
> rliable is not imported (its `arch` dependency breaks with our pandas); `analysis/aggregate.py`
> implements the same IQM + stratified bootstrap.
Parameters: methods, tasks, seeds, `-Parallel N` (default 2), `-Steps`. Runs jobs N at a time
with `Start-Process` / job objects, writes each job's stdout to `<run>/stdout.log`, skips runs whose
`final.pt` exists (so the grid can be resumed).

### 4.12 `analysis/`
- `plots.py`: one figure per task, x = env steps, y = eval return; mean over seeds with 95%
  bootstrap CI band; consistent colour per method; saves PDF + PNG to `report/figures/`.
- `aggregate.py`: per (method, task) score at 100k (and 500k if present); IQM and 95% stratified
  bootstrap CIs across tasks × seeds with `rliable`; "fraction of gap closed"
  `(R_m − R_pixel_sac) / (R_state_sac − R_pixel_sac)`; writes a LaTeX table.

### 4.13 Visualisation for the presentation (`analysis/`)
1. `compare_video.py`: per task, one MP4/GIF with all methods side by side (state SAC, pixel SAC,
   DrQ, CURL, SAC-AE when available), loaded from `final.pt`, same seed and same initial state,
   256×256 panels, method name and running return on each panel.
2. `progress_montage.py`: one method on one task at the saved checkpoints (0, 20k, 50k, 100k)
   side by side (video), plus a still strip of frames for the report.
3. `agent_view.py`: figures of what the agent sees: the raw 3-frame 84×84 stack, DrQ shifted
   copies, CURL's two crops (anchor/positive), SAC-AE reconstruction next to the input. PNG/PDF to
   `report/figures/`.
Videos go to `report/media/` (git-ignored); figures to `report/figures/`.

---

## 5. Phases and gates

Dates are targets for the user's deadlines (progress report **21 Dec 2026**, final **30 Dec 2026**).

### Phase 0 — Environment (user runs; agent guides) — 13 Dec
Machine A (AMD):
1. AMD's ROCm 7.2.1 PyTorch-on-Windows install page names driver 26.2.2 as required. Try the
   installed (newer, Sep 2026) driver first; install 26.2.2 only if the smoke test fails on the GPU.
2. User creates the env: `conda create -p D:\envs\drl2 python=3.12`, activates it, and checks
   `python --version` says 3.12 before installing anything. Always use `python -m pip`, never bare
   `pip` (on this PC bare `pip` resolves to Anaconda base, Python 3.13).
3. User installs the rocm_sdk wheels and then torch 2.9.1+rocm7.2.1 (cp312) from
   repo.radeon.com/rocm/windows/rocm-rel-7.2.1/ (not plain `pip install torch`).

Machine B (NVIDIA):
1. Teammate keeps a current NVIDIA driver (any recent Game Ready / Studio driver is fine).
2. Creates a Python 3.12 env (conda or venv, any drive with ~20 GB free for runs).
3. Installs the CUDA build of PyTorch with the command pytorch.org gives for Windows + pip + CUDA
   (plain `pip install torch` on Windows may install the CPU-only build).

Both:
4. Agent writes `requirements.txt` and `scripts/smoke_test.py`; user runs `pip install -r requirements.txt`.
   README lists both torch install commands.
5. `smoke_test.py` prints torch version, backend (`torch.version.hip` vs `torch.version.cuda`),
   `torch.cuda.is_available()`, device name (must be the discrete GPU; if it is an iGPU, set
   `HIP_VISIBLE_DEVICES` on A or `CUDA_VISIBLE_DEVICES` on B), renders cartpole at 84×84, prints shape.

**STOP gate 0:** smoke test passes on each machine. If ROCm on Windows fails on A, stop and
report; the fallback is WSL2 (user decision).

### Phase 1 — Skeleton and plumbing — 13–14 Dec
Create the layout (§2), `config.py`, `utils.py`, `logger.py`, `envs.py`, `buffer.py`,
`augment.py`, their tests, `README.md` (setup section), `PROVENANCE.md`, `STUDY_NOTES.md`.
Then `scripts/benchmark.py`: (a) 1000 env steps with rendering, ms/step; (b) 200 updates of a
DrQ-sized dummy step (encoder + twin critic, batch 512, K=M=2) on random tensors, ms/update;
(c) same for batch 128. Run it alone and with 2 and 3 copies at once; report throughput and RAM.
Run the benchmark on **both** machines; each picks its own parallelism.

**STOP gate 1:** `pytest` green on both machines; benchmark numbers reported per machine;
projected wall time for the 100k grid computed from them.
**Explain (STUDY_NOTES):** why time-limit ends are not terminal; why frames are stored singly;
what action repeat does to the step count.

### Phase 2 — State SAC — 15 Dec
`networks.py` (Actor, Critic, mlp), `sac.py`, `train.py`. Test: one update step runs and changes
the parameters; actor update does not change the critic.
Run `state_sac` on cartpole-swingup, 100k env steps, seed 1.

**STOP gate 2:** eval return clearly rises (cartpole-swingup from state should reach roughly 800+;
treat < 500 at 100k as a bug to investigate). Report the curve.
**Explain:** each SAC loss and why the twin-Q minimum; why learn log α; reparameterisation and the
tanh log-prob correction.

### Phase 3 — Pixel SAC — 16 Dec
Encoder, conv weight tying, detach in the actor. Verify hyper-parameters (§3) now and fill
`base.yaml` with sources. Run `pixel_sac` on cartpole-swingup, 100k, seed 1.

**STOP gate 3:** return rises above a random policy and stays below state SAC. Report the curve,
ms/update and peak RAM.
**Explain:** why only the critic trains the encoder; what LayerNorm + tanh on the latent is for.

### Phase 4 — DrQ — 17 Dec
`augment.random_shift` already tested; implement `drq.py`. Run cartpole-swingup, 100k, seed 1.

**STOP gate 4:** DrQ ends clearly above pixel SAC on cartpole-swingup (the DrQ paper reports
roughly 750 at 100k; verify in its Table 1).
**Explain:** what averaging the target over K and the loss over M does (variance, implicit
regularisation); why augmentation is never applied in `act()`.

### Phase 5 — CURL — 18 Dec
`curl.py`, 100×100 rendering for this method, center crop in `act()`. Run cartpole-swingup, 100k, seed 1.

**STOP gate 5:** CURL clearly above pixel SAC; contrastive accuracy rises during training.
**Explain:** InfoNCE, what the positive/negative pairs are here, why a momentum key encoder.

### Phase 6 — Grid and analysis — night of 18–19 Dec
`run_grid.ps1`, `analysis/plots.py`, `analysis/aggregate.py`, and the visualisation scripts of
§4.13 (side-by-side video, progress montage, agent-view figures; SAC-AE panels added in Phase 8). Launch
4 methods (state_sac, pixel_sac, drq, curl) × 3 tasks × 3 seeds at 100k env steps with the
parallelism found in Phase 1. Split the grid **by task** across the two machines (e.g. A runs
cartpole + walker, B runs cheetah, adjusted to the benchmark numbers), so all methods for one
task run on the same hardware. Copy B's run folders into A's `out_dir` (same layout) before
analysis. Next morning: rerun failures, produce figures and the IQM table.

**STOP gate 6:** all 36 runs finished; figures in `report/figures/`; numbers compared with the
papers' 100k tables, and any large gap listed as an issue for the progress report.

### Phase 7 — Progress report (user writes; agent assists with figures/tables) — 19–21 Dec

### Phase 8 — SAC-AE — 22–23 Dec
`sac_ae.py`; cartpole-swingup gate (above pixel SAC), then add to the 100k grid (9 runs).

### Phase 9 — 500k runs — 23–25 Dec
All methods on cheetah-run (the task with most spread), 3 seeds, 500k env steps. Check RAM
before launching CURL runs in parallel.

### Phase 10 — Extension and ablations — 24–27 Dec
Learned visual attention on top of DrQ/CURL: design to be decided with the user from
`attention_literature_papers.md` before any code. Ablations: DrQ with K=M=1 (= RAD-style shift
only), augmentation type (shift vs. crop) — pick 1–2 with the user.

**Update 2026-12-20 (user's decision).** The main extension is now the keypoint encoder
Third variant `drq_kp_inv` (loss predicts the action), same task and seed, 2026-12-22: 273; keypoints no better placed.
Fourth variant `drq_kp_inv_cov` (also sees the covariance of the heatmaps), 2026-12-23: 245. The `drq_km1` ablation is done (9 runs, see DIARY).
Seeds 2 and 3 of `drq_kp_inv`, 2026-12-23: 194 and 177, so 215 +- 42 over three seeds against DrQ 351 +- 72 (see DIARY).
(`drq_kp`, `drq_kp_ssl`). First step: cheetah-run, seed 1 only. Done: 184 and 243 against DrQ 450, 280, 323 (see DIARY).
**If time allows:** also run the self-attention extension (`drq_attn`) on cartpole-swingup and
cheetah-run only (6 runs, ~5 h, a guess). Mention it whenever the remaining runs are listed.

### Phase 11 — Final report, slides, README — 28–30 Dec
README must reproduce every figure with one command each; PROVENANCE complete.

---

## 6. Pitfalls checklist (verify before each STOP gate)

- [ ] Budgets and x-axes in env steps, same action repeat for every method on a task.
- [ ] `not_done = 1` at the DMC time limit.
- [ ] Buffer stores uint8 single frames; float conversion only on the GPU.
- [ ] No augmentation in `act()`; CURL center-crops in `act()`.
- [ ] Actor and α losses use a detached encoder output.
- [ ] Target networks updated with the right τ for heads vs. encoder.
- [ ] Seeds set for Python, NumPy, torch and env; resolved config saved per run.
- [ ] Shared hyper-parameters identical across methods; differences only in method yaml files.
- [ ] Results reported with IQM + bootstrap CIs, not only mean ± std (3 seeds is few).

## 7. References (for hyper-parameter verification)
- SAC v2: https://arxiv.org/abs/1812.05905
- SAC-AE: https://arxiv.org/abs/1910.01741
- CURL: https://arxiv.org/abs/2004.04136
- DrQ: https://arxiv.org/abs/2004.13649
- RAD: https://arxiv.org/abs/2004.14990
- dm_control: https://arxiv.org/abs/2006.12983
- rliable / statistical precipice: https://arxiv.org/abs/2108.13264
