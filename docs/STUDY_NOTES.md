# Study notes

Short plain-language answers to the "Explain" questions of each phase in
`docs/IMPLEMENTATION_PLAN.md`. Written by AI agent; read these, then check them against the code.

## Phase 1: plumbing

### Why are time-limit ends not terminal?
A DMC episode always stops after 1000 env steps. Nothing in the task "fails"; the clock just runs
out. The agent does not see the clock, so a state at step 999 looks the same as the same state at
step 10. If we stored `not_done = 0` at the last step, the critic target there would be just
`r` (no `γ·Q(s', a')` term), and the critic would learn that this ordinary-looking state has no
future value. That is false and adds noise to Q for every state. So we store `not_done = 1` for
every transition and keep bootstrapping. `done` is still used, but only to tell the training loop
to call `reset()`. DMC itself says the same thing: the discount on the last step is 1.0.
(Pardo et al. 2018, "Time Limits in Reinforcement Learning". Code: `drl2/envs.py` docstring.)

### Why are frames stored one at a time?
An observation is a stack of the last 3 frames. Consecutive observations overlap: `obs` at time t
is frames (t-2, t-1, t) and `next_obs` is (t-1, t, t+1). Storing both stacks per transition
keeps every frame 6 times. A 3×84×84 frame is 21 KB, so 100k transitions would take about
12.7 GB as stack pairs versus 2.1 GB as single frames. With 2–3 runs in parallel on 31 GB of RAM
only the second fits. The cost: the buffer must rebuild each stack at sample time, and must
pad the start of an episode by repeating its first frame, just as `FrameStack` does at reset.
(Code: `drl2/buffer.py`; `tests/test_buffer.py` checks every rebuilt stack against FrameStack.)

### What does action repeat do to the step count?
With action repeat k the agent picks an action once and the environment applies it k times,
summing the k rewards. So one **agent step** = k **env steps**. An episode (1000 env steps) is
1000/k agent steps: 125 for cartpole (k=8), 500 for walker (k=2), 250 for cheetah (k=4). Papers
report results in env steps, so a "100k" budget means 100k/k agent steps and 100k/k gradient
updates: cartpole gets only 12.5k updates, walker 50k. Larger k makes each decision matter more
and the credit assignment horizon shorter, which is why PlaNet tuned k per task. All our logs and
budgets are in env steps so they compare directly with the papers.

## Phase 2: state SAC

Code: `drl2/networks.py` (Actor, Critic), `drl2/sac.py` (losses). Equation numbers refer to SAC v2
(Haarnoja et al. 2018b, arXiv:1812.05905).

### The three SAC losses
SAC maximises reward **plus entropy**: it wants high return while acting as randomly as it can
afford. α (the temperature) sets the exchange rate between the two.

1. **Critic** (`update_critic`). Q(o, a) should equal r + γ·V(o'), where the *soft* value
   V(o') = Q(o', a') − α·log π(a'|o') with a' drawn fresh from the current policy. The target y
   uses the slowly moving **target critic** and no gradient; the loss is the squared error of
   each Q head to y. The −α·log π term is the entropy bonus: being unpredictable in o' is worth
   something.
2. **Actor** (`update_actor_and_alpha`). Sample ã from π(·|o) and minimise α·log π(ã|o) − Q(o, ã):
   push the policy toward actions the critic rates highly, while the α·log π term rewards
   spreading probability (high entropy). Only actor weights are stepped.
3. **Temperature**. Minimise −log α · (log π + H_target). Its gradient is (entropy − H_target):
   if the policy is less random than the target entropy (−|A|), α goes up and exploration is
   rewarded more; if more random, α goes down. So we choose a target entropy instead of tuning α.

### Why the minimum of two Q networks?
The actor picks actions where Q is highest. If Q has random errors, the highest values are
mostly the ones that are too high, and the target y then copies those errors forward: Q drifts
upward (over-estimation). Training two independent critics and using min(Q1, Q2) in the target
and in the actor loss cuts this bias, because both would have to over-estimate the same action.
(Clipped double-Q, from TD3, Fujimoto et al. 2018.)

### Why learn log α instead of α?
α must stay positive. Optimising log α lets Adam take unconstrained steps; α = exp(log α) is
always > 0, and steps are relative (a step changes α by a factor), which suits a quantity that
can sensibly range from 1e-3 to 1.

### Reparameterisation and the tanh log-prob correction
To get a gradient of E[Q(o, a)] through a *sampled* action, write the sample as a deterministic
function of the network outputs plus independent noise: u = μ + σ·ε, ε ~ N(0, I). Now
∂u/∂μ = 1 and ∂u/∂σ = ε, so backprop flows through the sample into μ and σ (eq. 11).

DMC needs actions in [−1, 1], so we use a = tanh(u). Squashing changes the density: values of u
far from 0 are crushed together near ±1, so probability piles up there. The change-of-variables
rule gives log π(a) = log N(u; μ, σ) − Σ log(1 − tanh(u)²). Without that correction log π
is wrong, the entropy term rewards the wrong thing, and α is tuned against a false entropy.
`tests/test_sac.py::test_tanh_log_prob_matches_change_of_variables` checks our formula against
`torch.distributions`.

## Phase 3: pixel SAC

Code: `drl2/networks.py` (`Encoder`, `conv_init_`, `copy_conv_weights_from`), `drl2/sac.py` (`make_encoder`).

### Why does only the critic train the encoder?
The encoder turns pixels into a 50-number summary. Its job is to keep whatever predicts
**value**, and the critic loss is the only signal that measures value directly (a regression to
the TD target). The actor's gradient is about which action looks best *under the current
critic*; letting it also reshape the features means the actor can move the features so that its
own actions look better, a moving target that SAC-AE found destabilising (sec. 6). So the actor
and critic share the same conv weights (one set of features), but the actor's gradient is stopped
at the conv output (`detach=True`). The actor still trains its own small fc + LayerNorm head on top.

### What are LayerNorm + tanh on the latent for?
After the conv stack, one linear layer maps ~39,000 numbers down to 50. LayerNorm rescales those
50 to zero mean and unit variance per sample, so their size does not drift as the convs change;
tanh then squashes them into (−1, 1). Together they keep the critic's and actor's inputs in a
fixed, bounded range however the encoder evolves, which stops Q-values from exploding early in
training [SAC-AE B.2]. It also makes the 50-dim feature comparable across time, which CURL's
bilinear similarity and SAC-AE's latent penalty rely on.

### Hyper-parameters: what the papers actually say (checked 2026-12-13)
All values in `configs/base.yaml` now name their source table. Findings worth knowing:
- The three papers agree on nearly everything: action repeat 8/2/4, lr 1e-3, τ_Q 0.01,
  τ_enc 0.05, update frequencies 2, init α 0.1, α lr 1e-4 with β1 0.5, 1024 hidden units,
  4 conv layers × 32 filters, 50-dim feature, eval every 10k env steps over 10 episodes.
- **Batch size differs**: SAC-AE 128, DrQ and CURL 512. We use 512 for pixel SAC as well, so that
  pixel SAC vs DrQ isolates the augmentation (a deliberate deviation, noted in `pixel_sac.yaml`).
- **CURL uses lr 2e-4 on cheetah-run** only; handled by `task_overrides` in `curl.yaml`.
- **Conv init**: SAC-AE says delta-orthogonal, DrQ says orthogonal. We follow SAC-AE.
- "1000 seed observations" does not say agent or env steps; we use agent steps (8k env steps of
  random play on cartpole).
- Reference 100k scores (mean ± std over 10 seeds) for our gates:

  | | cartpole-swingup | walker-walk | cheetah-run | source |
  |---|---|---|---|---|
  | State SAC | 835 ± 22 | 891 ± 82 | 616 ± 18 | CURL Table 1 |
  | Pixel SAC | 419 ± 40 | 42 ± 12 | 197 ± 15 | CURL Table 1 |
  | CURL | 582 ± 146 | 403 ± 24 | 299 ± 48 | CURL Table 1 |
  | DrQ | 759 ± 92 | 612 ± 164 | 344 ± 67 | DrQ Table 1 |
  | SAC-AE | 276 ± 38 | 395 ± 58 | 252 ± 173 | DrQ Table 1 |

  DrQ's Table 1 reports its own SAC-state numbers (812 / 604 / 228), different from CURL's;
  reported baselines vary between papers, which is why we run our own.

## Phase 4: DrQ

Code: `drl2/drq.py` (subclass of `SACAgent`, overrides only `update`). Config: `configs/drq.yaml`.

### What DrQ changes, and nothing else
Pixel SAC is DrQ with no shift and K = M = 1; `tests/test_drq.py` checks this exactly (same
seed → identical losses and weights). So any score gap between the two is the augmentation.
- **Random shift** (pad 4, replicate border, crop back to 84): the image moves by up to ±4 pixels.
  The scene's meaning (pole angle, cart position relative to the track) does not change.
- **Target averaged over K = 2 views of o'**: each view gets its own a' ~ π and its own soft value;
  y is their mean. Averaging two noisy estimates lowers the variance of the regression target, so
  the critic chases less noise.
- **Critic loss over M = 2 views of o, same y for both**: the critic must give the same value to
  two shifted copies of one observation. This is a regulariser: it removes the easy way to overfit
  100k frames (memorising exact pixel positions) and pushes the encoder towards features that are
  stable under small translations.
- Actor and α use one shifted view (the first).

### Why augmentation never happens in `act()`
Augmentation is a training-time regulariser for the value function, not part of the policy. At
act time the agent should respond to what the camera really shows; a random shift would only add
noise to the action (and to evaluation scores). The trained critic/actor are already
shift-tolerant, so the unshifted frame is simply one of the views they were trained on.

### Implementation note
The K (or M) views are stacked along the batch dimension and passed through the networks once
(2 × 512 = 1024 rows). This gives the same result as K separate calls (LayerNorm is per sample,
there is no BatchNorm) and is faster on the GPU.

### Gate 4 result (2026-12-13, cartpole-swingup, 100k env steps, seed 1)
| run | eval return at 100k | best eval |
|---|---|---|
| DrQ (batch 512, K = M = 2) | **836 ± 5** | 842 (90k) |
| Pixel SAC, batch 512, seeds 1-3 | 218 ± 20 (mean over seeds) | 308 |
| Pixel SAC, batch 128, seed 1 | 247 ± 14 | 285 |
| DrQ paper (Table 1), 10 seeds | 759 ± 92 | |

- DrQ is above the paper's mean, and its curve is still rising at 70-90k.
- Pixel SAC plateaus at ~200-250 (the policy spins the pole) with batch 512 **and** batch 128,
  so batch size is not why we are below CURL's listed 419 ± 40. Because DrQ, which shares every
  line of code except the shift and K/M averaging, works, the pixel pipeline (rendering, frame
  stack, buffer, encoder) is fine; the pixel SAC gap is the method, not a bug. TODO before the
  report: check what DrQ's paper says about unaugmented SAC overfitting, and cite it if it fits.
- Speed: DrQ 71 env steps/s vs pixel SAC b128 147 env steps/s while running side by side.
- Plot: `runs/phase4/drq_vs_pixel_cartpole.png`; video: `runs/phase4/drq_cartpole_seed1_100k.mp4`.

## Phase 5: CURL

Code: `drl2/curl.py` (subclass of `SACAgent`). Config: `configs/curl.yaml` (render 100, crop 84).

### What CURL adds to pixel SAC
1. **Random crop 100 → 84** on every observation used in the update (the critic, the actor and
   the TD target's next observation). This is an augmentation, like DrQ's ±4 px shift, but bigger
   (up to 16 px). At act time the fixed centre window (pixels 8:92) is used, never a random one.
2. **A contrastive loss on the encoder.** Two independent crops of the same observation are an
   anchor and a positive. The anchor goes through the online encoder (the critic's), the positive
   through the momentum encoder (the target critic's, an EMA with τ 0.05, no gradient).
   Similarity is bilinear, `q^T W k`, with a learned 50×50 `W`. For a batch of B, row i of the
   B×B logits has its positive on the diagonal and B−1 negatives (the other observations), and
   the loss is cross-entropy with labels 0..B−1 (InfoNCE).

### Why a momentum key encoder?
If the keys came from the same encoder that is being trained, the targets of the matching task
would change with every gradient step, and the encoder could also make the task trivial by moving
queries and keys together. A slowly moving copy gives stable keys (MoCo's argument, adopted by
CURL). We reuse the target critic's encoder, which already is such a copy.

### Why subtract the row max from the logits?
softmax(x) = softmax(x − c) for any constant c per row, so the loss is unchanged; it only stops
exp() from overflowing when logits get large.

### What to watch in the logs
`curl_acc` (fraction of rows whose largest logit is the diagonal) starts near chance (1/512) and
should rise quickly; `curl_loss` starts near log(512) ≈ 6.2.

### Test note
A first version of the "accuracy rises" test used crops of uniform uint8 noise and failed: the
loss settled at log(B), meaning the network made all logits equal. Noise crops share no structure
that the frozen random key encoder exposes, so there was nothing to match. With smooth images
(random 4×4 images upsampled to 100×100), accuracy reaches 100% within 50 steps. The lesson is
that a contrastive task is only as learnable as the views share content.

### Gate 5 result (2026-12-13, cartpole-swingup, 100k env steps, seed 1)
| run | eval return at 100k |
|---|---|
| CURL | **780 ± 80** (580 at 80k, 610 at 90k) |
| DrQ | 836 ± 5 |
| Pixel SAC (3 seeds) | 218 ± 20 |
| CURL paper (Table 1) | 582 ± 146 |

- Contrastive accuracy over 512-way matching (chance 0.002): 0.02 at 9k → 0.37 at 19k → 0.63 at
  49k → 0.79 at 99k; loss 5.3 → 0.64. It rises steadily, as the gate requires.
- CURL sits at ~300 for 20-50k (like pixel SAC), then climbs; it was still rising at 100k, so the
  final 780 is partly a lucky last evaluation (std 80). One seed; the grid will tell.
- Speed 76 env steps/s alone (one extra encoder pass per update); peak RAM 1.64 GB.
- Plot: `runs/phase5/curl_drq_pixel_cartpole.png`; video: `runs/phase5/curl_cartpole_seed1_100k.mp4`.

## Phase 6: grid and analysis (started 2026-12-13)

Launcher `scripts/run_grid.py`, results in `D:/drl2_runs/<method>/<task>/seed<k>/`, log in
`D:/drl2_runs/grid_log.txt`. Progress: `python scripts/run_grid.py --status`.

### Two parallel runs on one GPU: a trap
The first launch ran two jobs at once. Each process held ~5 GB of VRAM (PyTorch's cache, plus the
ROCm runtime and kernel workspaces), and with the desktop's own use the 16 GB card was full: 3.5 GB
spilled into shared (system) memory and both runs dropped to ~3 env steps/s, about 6× slower than
one job alone (17.5 env steps/s on walker DrQ). Since two jobs had only given ~8% more throughput
when they fit, the grid now runs one job at a time. Lesson: on one GPU, parallel runs pay off only
when the GPU is idle part of the time and memory is plentiful; check dedicated *and* shared GPU
memory (Task Manager → Performance → GPU) before trusting a speed number.

### Time budget
Updates per run = 100k / action repeat: cartpole 12.5k, cheetah 25k, walker 50k. Walker therefore
dominates: DrQ walker ≈ 1.6 h, the whole 36-run grid ≈ 20 h on machine A. Runs are ordered seed by
seed, so a full seed-1 picture exists after ~7 h.

### Aggregate metric: IQM with stratified bootstrap (Agarwal et al. 2021, "Deep RL at the edge of
the statistical precipice")
With 3 seeds × 3 tasks = 9 runs per method, a mean is easily pulled by one lucky or failed seed.
The interquartile mean drops the lowest and highest 25% of the 9 normalised scores and averages the
rest. Its uncertainty is estimated by resampling seeds *within each task* (stratified bootstrap) and
taking the 2.5/97.5% quantiles. Scores are divided by 1000, the maximum DMC return, so tasks are
comparable. With so few seeds, intervals will be wide; that is the honest answer.

### Visualisations (report/figures, report/media)
- `curves_<task>`, `curves_all`: mean over seeds, 95% bootstrap band, thin single-seed lines,
  published 100k score as a diamond with error bar.
- `compare_<task>_seed1`: all methods playing the same evaluation episode. On cartpole, pixel SAC
  pushes the cart out of view in the first second; DrQ and CURL swing up within ~2.5 s.
- `progress_<method>_<task>_seed1`: one method's checkpoints (0/20k/50k/100k) on the same episode.
- `agent_view_<task>`: frame stack and motion difference, DrQ shifts, CURL crops.

### Is State SAC an upper bound? (literature check, 2026-12-15)
**Question.** On cheetah-run at 100k env steps, DrQ (351 ± 72) beat State SAC (242 ± 22), both at action
repeat 4. The state holds at least as much task information as the images, so why? Experiments and
numbers: `docs/DIARY.md`, entries of 2026-12-14 and 2026-12-15.

**Others have seen this.**
- PI-SAC (Lee et al. 2020, arXiv 2007.12401, App. C): pixel PI-SAC "significantly" beats State SAC on
  Cheetah Run and Finger Spin; similar on most other tasks. State SAC used the same action repeat as
  PI-SAC (4 on cheetah).
- DrQ (Kostrikov et al. 2020, Table 1): at 100k, DrQ 344 vs State SAC 228 on cheetah. The paper still
  calls State SAC an upper bound and does not explain the exception.
- RAD (Laskin et al. 2020, Table 1): the opposite, State SAC 616 vs RAD 447 on cheetah at 100k.
- CURL, DrQ and RAD all count DMControl steps as simulator steps, so step counting does not explain
  616 vs 228.

**Explanations in the literature.** None is tested as the cause of pixels beating state.
1. Information is not the same as useful features. Lee et al.: cheetah benefits from features that
   predict what happens next, not only from an exact description of the present. This is their
   interpretation. DrQ has no prediction objective, so it does not directly explain our result.
   OFENet (Ota et al. 2020, arXiv 2003.01629) supports the general idea: learned features trained to
   predict the next observation, added to the state, raised SAC's best score on Gym HalfCheetah from
   14,116 to 16,964.
2. Augmentation keeps the critic able to learn. Ma et al. 2024 (arXiv 2310.07418) find in pixel agents
   (DrQ-v2, incl. Cheetah Run) that augmentation keeps the critic's units active. No state agents.
3. Raw state scale can hurt learning. SimBa (Lee et al. 2025, arXiv 2410.09754) normalises each state
   dimension with running statistics, as `state_sac_norm` does, so that large values do not dominate.
   Their tests are on harder DMC tasks with a different network.
4. Few seeds make rankings unreliable. Agarwal et al. 2021 show overlapping uncertainty in many DMC
   comparisons. This applies to our 3 seeds too.

**Action repeat: unclear.** A PyBullet study (arXiv 2010.04304) found HalfCheetah not very sensitive to
action repeat, unlike our runs. Seen only in search results, other simulator.

**Our own result.** Normalising the state raised the cheetah mean from 242 to 335 ± 91 (seeds 319, 455,
233): undecided by the rule set before the runs. Action repeat 1 gave 444 ± 217.

**Suggested report wording.** "State contains at least as much task information as pixels, but this
does not guarantee faster learning. Pixel agents have previously outperformed State SAC on Cheetah Run
(Lee et al., 2020; Kostrikov et al., 2020). Lee et al. attribute their result to predictive
representations. In our runs, normalising the state raised the mean from 242 to 335, suggesting that
input scale also contributes, although three seeds are not conclusive."

**Limits of this check.** A targeted search, not a systematic review. Most papers were read as web
versions; values in plots were not read. Check the exact passages before citing.

### Do our 100k scores agree with the literature? (checked 2026-12-20)

Besides the original papers (table in Phase 3), there is an independent rerun: Li et al. 2022, "Does Self-supervised
Learning Really Improve Reinforcement Learning from Pixels?" (arXiv:2206.05266), Table 11: 100k env steps, 10 seeds,
the same action repeat as ours (8/2/4), batch 512. They report IQM +- std; ours is mean +- std of 3 seeds.

| method | cartpole: ours / Li | walker: ours / Li | cheetah: ours / Li |
|---|---|---|---|
| Pixel SAC (their SAC-NoAug) | 218 ± 17 / 225 ± 29 | 114 ± 25 / 100 ± 39 | 168 ± 23 / 121 ± 26 |
| SAC-AE (their SAC+AE) | 280 ± 38 / 389 ± 130 | 404 ± 81 / 403 ± 162 | 299 ± 4 / 292 ± 60 |
| CURL | 715 ± 46 / 472 ± 90 | 543 ± 136 / 443 ± 87 | 225 ± 45 / 215 ± 57 |
| DrQ | 843 ± 6 / 692 ± 223 | 462 ± 255 / 524 ± 182 | 351 ± 72 / 360 ± 68 |

- 11 of 12 are within 2 of their std; the exception is CURL on cartpole, where ours is higher.
- Our Pixel SAC on cartpole is BELOW CURL T1 (419 ± 40) but equal to this rerun (225 ± 29).
- Not identical set-ups: their SAC+AE uses augmented images (random crop), ours does not, as in the original.
- They have no State SAC. The two published cheetah values disagree: 616 ± 18 (CURL T1) and 228 ± 95 (DrQ T1); ours is 242 ± 22.
- Their main finding: no joint self-supervised method they tested beats DrQ, which only augments images.
- Agarwal et al. 2021 (arXiv:2108.13264, sec. 5): most methods' 95% CIs overlap strongly on this benchmark, so rankings
  from few seeds are weak evidence.
