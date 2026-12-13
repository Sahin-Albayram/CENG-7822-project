# Code guide: what every part does, and the RL behind it

This guide walks through the whole repository, from the RL theory down to the line that
implements it. It assumes you know basic deep learning (layers, losses, Adam, backprop) but not
the details of soft actor-critic or the pixel-based methods.

Read it in order the first time. Sections 1–3 are the theory and the shared SAC code that every
method uses; sections 4–7 are the four pixel methods and the extension; sections 8–11 are the
plumbing (environments, replay buffer, training loop, analysis). Every section names the file and
function to open next to it.

Contents
1. The problem: continuous control from pixels
2. Soft actor-critic (SAC), the shared learner — `drl2/sac.py`, `drl2/networks.py`
3. From states to pixels: the encoder and why pixel SAC is hard — `drl2/networks.py`
4. DrQ: augmentation inside the Q-learning update — `drl2/drq.py`, `drl2/augment.py`
5. CURL: a contrastive auxiliary loss — `drl2/curl.py`
6. SAC-AE: a reconstruction auxiliary loss — `drl2/sac_ae.py`
7. Our extension and ablation: self-attention encoder, DrQ K=M=1 — `drl2/networks.py`
8. Environments, action repeat and time limits — `drl2/envs.py`
9. Replay buffer — `drl2/buffer.py`
10. The training loop, evaluation, configs — `train.py`, `drl2/evaluate.py`, `drl2/config.py`
11. Engineering: speed and machine-specific fixes — `drl2/fastconv.py`, `drl2/utils.py`
12. Running experiments and analysing them — `scripts/`, `analysis/`
13. Tests — `tests/`
14. Glossary of symbols and config keys

---

## 1. The problem: continuous control from pixels

**Markov decision process.** At each step t the agent sees an observation o_t, picks an action
a_t, the environment moves to a new state and returns a reward r_t. The goal is a policy π(a|o)
that maximises the expected discounted return

    G_t = r_t + γ r_{t+1} + γ² r_{t+2} + …        γ = 0.99 (config `discount`)

γ < 1 makes rewards far in the future count less and keeps the sum finite.

**Our tasks** (DeepMind Control Suite, MuJoCo physics):

| task | what must happen | action dim | action repeat |
|---|---|---|---|
| cartpole-swingup | swing a pole up from hanging and balance it, by pushing the cart | 1 | 8 |
| walker-walk | a 2-D biped must walk forward at a target speed without falling | 6 | 2 |
| cheetah-run | a 2-D cheetah must run forward as fast as possible | 6 | 4 |

Actions are real-valued torques/forces in [−1, 1] (continuous control), and every episode lasts
1000 physics steps with a reward in [0, 1] per step, so returns are in [0, 1000].

**State vs pixels.** "State" observations are the exact joint positions and velocities (5 numbers
for cartpole, 24 for walker, 17 for cheetah). "Pixel" observations are camera images. From pixels
the agent must *also* learn to see: positions must be read off the image and velocities inferred
from several frames. That is the gap the four pixel methods try to close; state SAC is the upper
reference, pixel SAC the lower one.

**Sample efficiency.** We give every method only 100k environment steps (100 episodes). The
question of the project is how well each method uses a small amount of experience.

---

## 2. Soft actor-critic (SAC), the shared learner

All five methods are the same SAC agent; they differ only in how the image becomes a feature
vector and in one extra loss. So SAC is the most important part to understand.

Files: `drl2/sac.py` (class `SACAgent`), `drl2/networks.py` (`Actor`, `Critic`, `mlp`).

### 2.1 Maximum-entropy RL
SAC maximises reward **plus** the entropy of the policy:

    J(π) = Σ_t E[ r_t + α · H(π(·|o_t)) ],      H(π(·|o)) = −E_{a~π}[log π(a|o)]

α (the *temperature*) trades reward for randomness. Why want randomness?
- Exploration: the agent keeps trying different actions instead of collapsing early onto one.
- Robustness: if several actions are almost equally good, the policy keeps all of them.
- Stable learning: the soft objective is smoother than a hard max.

### 2.2 The soft Q-function and the critic loss
Q(o, a) is the expected soft return after taking a in o. It satisfies the soft Bellman equation:

    Q(o, a) = r + γ · E_{a'~π(·|o')}[ Q(o', a') − α log π(a'|o') ]
                       └──────── soft value V(o') ────────┘

The **critic** is a neural network trained to satisfy this equation by regression. For a batch of
stored transitions (o, a, r, o') from the replay buffer:

    target  y = r + γ · not_done · ( min(Q'_1, Q'_2)(o', a') − α log π(a'|o') ),   a' ~ π(·|o')
    loss    J_Q = (Q_1(o,a) − y)² + (Q_2(o,a) − y)²

Code: `SACAgent.critic_target_value` computes y, `SACAgent.update_critic` the loss and the Adam step.

Three details in that formula, each with a reason:

1. **Two Q-networks, take the minimum** (`torch.min(tq1, tq2)`, "clipped double-Q", from TD3).
   The actor chases the highest Q; any network error that overestimates a Q gets chased and grows.
   Taking the minimum of two independently initialised critics cancels much of that
   overestimation. Both critics are trained to the same y. (`Critic` in networks.py holds Q1, Q2.)

2. **Target network Q'** (`self.critic_target`). y is computed with a slowly moving copy of the
   critic, not the critic itself. Otherwise each update moves its own target ("chasing your
   tail") and training can diverge. The copy follows the critic by Polyak averaging,
   `θ' ← (1−τ) θ' + τ θ` (`SACAgent.update_critic_target`, `utils.soft_update`), every
   `critic_target_update_freq = 2` updates, with τ = 0.01 for the Q heads and τ = 0.05 for the
   encoder. No gradient ever flows into y (`torch.no_grad()`).

3. **not_done** is always 1 in our tasks (see §8: time limits are not terminal states).

### 2.3 The actor (policy) and the reparameterisation trick
The policy is a Gaussian squashed by tanh (`Actor.forward`):

    u ~ N(μ(o), σ(o)²),   a = tanh(u) ∈ (−1, 1)

The actor's loss pushes it towards actions with high Q and high entropy:

    J_π = E_o[ α log π(ã|o) − min(Q_1, Q_2)(o, ã) ],   ã ~ π(·|o)

(`SACAgent.update_actor_and_alpha`). The problem: ã is *sampled*, and you cannot backpropagate
through a random draw. The **reparameterisation trick** writes the sample as a deterministic
function of the network outputs plus independent noise:

    ε ~ N(0, I),   u = μ + σ ⊙ ε,   ã = tanh(u)

Now ∂ã/∂μ and ∂ã/∂σ exist, so the gradient of Q with respect to the action flows back into the
policy network. In the code: `noise = torch.randn_like(mu)`, `u = mu + noise * std`.

Only `actor_opt` steps here, so the critic's weights are not changed by the actor loss (the critic
gets gradients but they are cleared before the next critic step).

### 2.4 The log-probability, and the tanh correction
For the entropy term we need log π(ã|o). For the Gaussian u:

    log N(u; μ, σ) = Σ_i [ −ε_i²/2 − log σ_i − ½ log 2π ]

But the action is a = tanh(u), and tanh squeezes probability mass. By the change-of-variables
formula for a density, the density of a is the density of u divided by |da/du|:

    log π(a|o) = log N(u; μ, σ) − Σ_i log(1 − tanh(u_i)²)

(`log_pi - torch.log(torch.relu(1 - pi.pow(2)) + 1e-6).sum(...)`; the 1e-6 avoids log 0 when an
action saturates at ±1). Forgetting this correction is a classic bug: the entropy would be wrong
and α would be tuned to the wrong target.

**log σ bounds.** The network outputs an unbounded log σ; it is squashed with tanh into
[−10, 2] (`log_std_min/max`), so σ can neither collapse to 0 nor explode.

### 2.5 Automatic temperature α
A fixed α is hard to choose: the right amount of entropy depends on the task and changes during
training. SAC v2 instead fixes a *target entropy* H̄ = −|A| (minus the action dimension; config
`target_entropy: auto`) and learns α so the policy's entropy stays near it:

    J(α) = E[ −α (log π(ã|o) + H̄) ]

The gradient with respect to α is −(log π + H̄) = (entropy − H̄). Gradient descent therefore
*raises* α when the entropy is below the target (more randomness is rewarded) and lowers it when
above. We learn log α instead of α so α = exp(log α) stays positive without constraints
(`self.log_alpha`). In the logs, watch `alpha` rise early while `entropy` falls below −|A|.

### 2.6 Update schedule and hyper-parameters
`SACAgent.update(batch, step)` runs, per agent step after the warm-up:
1. critic update (every step),
2. actor + α update every `actor_update_freq = 2` steps,
3. target-network Polyak update every `critic_target_update_freq = 2` steps.

All values are in `configs/base.yaml`, each with the paper table it comes from. The papers agree on
almost everything; the differences and our decisions are in `docs/STUDY_NOTES.md` (Phase 3).

### 2.7 Network shapes (`networks.py`)
- `mlp(in, 1024, out)`: two hidden layers of 1024 ReLU units.
- `Actor`: encoder → mlp → [μ, log σ] (2 × action dim).
- `Critic`: encoder → concat(feature, action) → two separate mlps Q1 and Q2.
- `weight_init`: orthogonal initialisation for Linear layers, zero bias.

For state SAC the "encoder" is `IdentityEncoder`: the state vector is used as the feature.

---

## 3. From states to pixels: the encoder, and why pixel SAC is hard

### 3.1 Frame stacking (`envs.FrameStack`)
One image shows where things are, not how fast they move. Stacking the last 3 frames along the
channel axis gives a 9×84×84 input from which the network can infer velocities (the
`agent_view_*` figure shows |frame 3 − frame 1|: the moving parts light up).

### 3.2 The conv encoder (`networks.Encoder`)

    9×84×84 → conv 3×3/2 → 32×41×41 → conv 3×3 → 39 → conv 3×3 → 37 → conv 3×3 → 35   (ReLU each)
            → flatten 32·35·35 = 39 200 → Linear → 50 → LayerNorm → tanh   = feature h

- The pixels are divided by 255 on the GPU (`SACAgent.preprocess`).
- **LayerNorm + tanh** keep h bounded in (−1, 1) and normalised, however the convs change, which
  stops Q-values from exploding early in training.
- **Delta-orthogonal init** (`conv_init_`): each conv starts as an orthogonal 1×1 map (only the
  centre tap is non-zero), which keeps signal size stable through the stack at the start.

### 3.3 Who trains the encoder (the most important design rule)
Actor and critic each have an encoder, but their **conv layers are the same Parameter objects**
(`copy_conv_weights_from`), and:
- the **critic loss** trains the convs (and the critic's fc/LayerNorm);
- the **actor loss does not**: its gradient is stopped at the conv output (`detach=True`).

Why: the critic's TD loss is a regression with a target; the actor's loss is "make Q large",
which would happily change the features to make Q look large rather than to describe the image.
Letting only the critic shape the representation was found to be much more stable (SAC-AE §6).
The actor keeps its own fc + LayerNorm on top of the shared convs.

### 3.4 Why pixel SAC (no augmentation, no auxiliary loss) is weak
The encoder has ~2 M parameters and learns only from the critic's TD error, which is a noisy,
moving target, on 100k images that are very similar to one another. The convs overfit: they
memorise pixel patterns of the replay buffer instead of learning "where is the pole". Our pixel
SAC indeed stalls at ~220 on cartpole (the policy spins the pole and pushes the cart out of view,
`compare_cartpole-swingup_seed1`). The methods below are three answers to this problem:

| method | answer |
|---|---|
| DrQ | make the data harder to memorise: random shifts, and average over several shifts |
| CURL | add a second loss that needs no reward: recognise two crops of the same image |
| SAC-AE | add a second loss that needs no reward: reconstruct the image from the feature |

Each subclass of `SACAgent` overrides only `update` (and adds its loss); everything else is shared.

---

## 4. DrQ: augmentation inside the Q-learning update (`drl2/drq.py`)

Paper: Kostrikov, Yarats, Fergus 2020, "Image Augmentation Is All You Need".

### 4.1 Random shift (`augment.random_shift`)
Pad the 84×84 image by 4 pixels (repeating the border pixels) and crop a random 84×84 window: the
image moves by up to ±4 pixels. The scene's meaning is unchanged (the pole angle is the same), so
the right Q-value is unchanged too. Implementation: one vectorised gather; clamping indices to the
image border *is* replicate padding (`_crop`).

### 4.2 Two kinds of averaging
With independent shifts f_1, f_2, …:

    target: y = r + γ · (1/K) Σ_k [ min Q'(f_k(o'), a'_k) − α log π(a'_k | f_k(o')) ],  a'_k ~ π(·|f_k(o'))
    loss:   J_Q = (1/M) Σ_m Σ_i ( Q_i(f_m(o), a) − y )²

- **K views of o' in the target** (K = 2): two noisy estimates of the soft value averaged → a
  lower-variance regression target.
- **M views of o in the loss** (M = 2), all regressed to the **same** y: the critic must give the
  same value to two shifted copies of one observation. This is a regulariser — exact pixel
  positions stop being useful for memorisation, so the encoder learns translation-tolerant features.
- The actor and α use one shifted view.

Code (`DrQAgent.update`): the K views are concatenated along the batch dimension and passed
through the networks once (`views`), then reshaped `(K, B, 1).mean(0)`. That is exact (LayerNorm
works per sample) and faster than K small calls.

### 4.3 Augmentation never happens in `act()`
Augmentation is a training-time regulariser for the value function, not part of the policy. When
acting, the agent sees the real image (`SACAgent.act` does not augment).

### 4.4 How to read the results
Pixel SAC is exactly DrQ with no shift and K = M = 1 (`tests/test_drq.py` checks this to the last
bit). So the gap between the two curves is caused by augmentation alone — nothing else differs,
including the batch size (512 for both, a deliberate choice, `configs/pixel_sac.yaml`).

---

## 5. CURL: a contrastive auxiliary loss (`drl2/curl.py`)

Paper: Laskin, Srinivas, Abbeel 2020, "CURL: Contrastive Unsupervised Representations for RL".

### 5.1 Crops
CURL renders at 100×100 (`configs/curl.yaml: render_size 100`) and randomly crops 84×84 windows
(up to 16 px of shift: a bigger augmentation than DrQ's). The crops of o are used for the critic,
the actor and the TD target. When acting, the fixed centre crop is used (`CURLAgent.act_obs`).

### 5.2 The contrastive (InfoNCE) loss
For each observation o_i in a batch of B:
- anchor = random crop of o_i → **online encoder** (the critic's) → query q_i (with gradient);
- positive = another random crop of o_i → **momentum encoder** (the target critic's) → key k_i
  (no gradient);
- the keys of the other B−1 observations in the batch are the **negatives** for q_i.

Similarity is bilinear: `logits_ij = q_iᵀ W k_j` with a learned 50×50 matrix W (`CURLHead`). The
loss is cross-entropy where the correct "class" of row i is column i:

    L = −(1/B) Σ_i log [ exp(q_iᵀ W k_i) / Σ_j exp(q_iᵀ W k_j) ]

Row i asks "which of the B keys comes from the same image as my anchor?". To answer, the encoder
must keep what identifies an observation (positions of bodies) and may discard what the crop
changes (absolute pixel position). It uses no reward, so it gives the encoder a dense training
signal from every image, which is what pixel SAC lacks.

- **Subtracting the row max** from the logits changes no softmax probability but prevents
  overflow in exp().
- **Why a momentum key encoder**: if keys came from the same encoder being trained, the targets of
  the matching task would move with every step and the network could cheat by moving queries and
  keys together. The slowly averaged target encoder (τ = 0.05) gives stable keys (the MoCo idea).
- `curl_acc` in the logs = fraction of rows whose largest logit is the correct one; chance is
  1/512. On cartpole it rose 0.02 → 0.79 over training.
- The InfoNCE loss trains the critic's encoder and W with its own Adam (`curl_opt`), every step.
  The encoder therefore gets gradients from two losses (TD and contrastive).

---

## 6. SAC-AE: a reconstruction auxiliary loss (`drl2/sac_ae.py`)

Paper: Yarats et al. 2019, "Improving Sample Efficiency in Model-Free RL from Images".

A **decoder** g mirrors the encoder (fc 50 → 32·35·35, three 3×3 transposed convs, one stride-2
transposed conv back to 9×84×84). With z = f(o) the critic encoder's feature:

    L_AE = || g(z) − target(o) ||²  +  λ_z · ||z||²/2     (+ decoder weight decay λ_θ)

- **Reconstruction** forces z to contain enough information to redraw the image — again a dense,
  reward-free signal for the encoder.
- **Latent penalty λ_z ||z||²** (a "regularised autoencoder"): a deterministic autoencoder could
  spread its codes out arbitrarily; the penalty keeps the latent space compact and smooth. SAC-AE
  chose this over a VAE, whose sampling noise made SAC unstable.
- **5-bit target** (`ae_target`): the target image is reduced to 32 levels per channel plus
  uniform noise inside each level, then centred to [−0.5, 0.5]. Lower bit depth makes the
  reconstruction ignore invisible fine detail (as in Glow).
- L_AE updates the critic's encoder (separate Adam, `encoder_opt`) and the decoder (Adam with
  weight decay). The actor still never trains the encoder.
- SAC-AE uses batch 128 as published (`configs/sac_ae.yaml`).

---

## 7. Our extension and ablation

### 7.1 Self-attention encoder (`networks.AttnEncoder`, `configs/drq_attn.yaml`)
Chosen by Şahin (2026-12-13) for Phase 10. It is DrQ with one transformer block inserted between
the convs and the fc layer:

    conv map 32×35×35
      → patch embedding (3×3 conv, stride 3) → 64×11×11 = 121 tokens of size 64
      → + learned positional embedding        (attention alone does not know where a token is)
      → x + MultiHeadSelfAttention(LayerNorm(x))     4 heads
      → x + MLP(LayerNorm(x))                        64 → 128 → 64
      → flatten 121·64 → fc → LayerNorm → tanh       (as before)

**Self-attention in one paragraph.** Each token i produces a query q_i, a key k_i and a value v_i
(linear maps). Its output is a weighted average of all values, Σ_j w_ij v_j, with weights
w_ij = softmax_j(q_i · k_j / √d). So every location can pull information from every other
location, with weights that depend on the image content. A conv only mixes a 3×3 neighbourhood;
the fc layer mixes everything but with fixed weights. Attention lets, for example, the token of
the pole tip look up the cart's token directly.

Rules kept from §3.3: the whole trunk (convs, patch embedding, positions, attention block) is tied
between actor and critic and trained only by the critic. `keep_attn = True` stores the attention
weights (`last_attn`, averaged over heads) for the attention-map figures.

### 7.2 Ablation: DrQ with K = M = 1 (`configs/drq_km1.yaml`)
Random shift, but no averaging over views (this is RAD's setting). Comparing three runs:
- pixel SAC → DrQ K=M=1: the effect of the **shift** itself;
- DrQ K=M=1 → DrQ K=M=2: the effect of the **averaging**.

---

## 8. Environments, action repeat and time limits (`drl2/envs.py`)

Wrapper chain (inner → outer): `DMCEnv → ActionRepeat → PixelObs → FrameStack`.

- **DMCEnv** wraps `dm_control.suite`; state observations are the flattened state dict.
- **ActionRepeat**: each agent action is applied k times and the rewards are summed (k = 8 / 2 / 4
  for cartpole / walker / cheetah, the standard PlaNet setting). Fewer decisions per episode make
  credit assignment easier and training faster. Budgets and logs count **environment** steps, so
  100k env steps = 12.5k agent steps on cartpole but 50k on walker — that is why walker runs take
  four times longer.
- **PixelObs** renders an RGB frame after each agent step (once per agent step, not per env step).
- **FrameStack** keeps the last 3 frames; `info["frame"]` is the newest single frame for the buffer.

**Time limits are not terminal states.** Every episode stops after 1000 env steps because of a
clock, not because the task failed. If the agent treated the last step as terminal (not_done = 0),
the critic would learn that states seen near step 1000 have no future value, but the agent cannot
see the clock, so those states look identical to others. We store not_done = 1 always and keep
bootstrapping (Pardo et al. 2018). DMC signals this with discount = 1 at the last step.

---

## 9. Replay buffer (`drl2/buffer.py`)

SAC is **off-policy**: it learns from any past transition, not only from the current policy's. So
every transition goes into a replay buffer (capacity 100k = the whole budget), and each update
samples a uniform random batch. Random sampling breaks the strong correlation between consecutive
steps, which would otherwise make gradient steps very biased.

`PixelReplayBuffer` stores **one frame per time step**, not (obs, next_obs) stacks. Consecutive
stacks share frames, so storing stacks would keep each frame about 6 times (~12.7 GB instead of
~2.1 GB). Stacks are rebuilt at sampling time (`_stack`), with the episode's first frame repeated
at the start of an episode exactly like `FrameStack.reset`. Each frame has a global index; a
transition is only sampled while all its frames are still in the ring (`_valid`). Pixels stay
uint8 until the GPU (4× less memory traffic).

---

## 10. The training loop, evaluation, configs

### 10.1 `train.py`
Per agent step:
1. Every 10k env steps: **evaluate** (10 episodes, deterministic actions a = tanh(μ), separate env
   with a different seed) and write `eval.csv`; save checkpoints at 0/20k/50k/100k.
2. Act: uniformly random for the first 1000 agent steps (**warm-up**: fills the buffer with diverse
   data before learning starts), then a ~ π(·|o).
3. Store the transition (not_done = 1).
4. After warm-up: one gradient update (`agent.update`) on a sampled batch. The next batch is
   sampled on the CPU while the GPU is still running the update (overlap).
5. Every 1000 env steps: write averaged losses, α, entropy, speed and memory to `train.csv`.

At the end: final evaluation with a 256×256 video, `final.pt`, `done.txt`, then `hard_exit` (§11).

### 10.2 `drl2/evaluate.py`
`evaluate` runs deterministic episodes; `record_episode` renders one episode at 256×256 every 2nd
env step (≤ 50 fps) from the same physics state while the agent still sees its 84×84 input, and
draws the running return on the frame with a tiny built-in bitmap font.

### 10.3 Configs (`drl2/config.py`, `configs/`)
`load_config(method, overrides)` layers: `base.yaml` ← `<method>.yaml` ← command-line `key=value`
← per-task overrides (e.g. CURL's lr 2e-4 on cheetah); the action repeat comes from `tasks.yaml`.
An unknown key is an error, so a typo cannot silently do nothing. The resolved config plus git
commit, library versions and GPU are saved as `config.yaml` in every run folder.

---

## 11. Engineering: speed and machine-specific fixes

- **`drl2/fastconv.py`**: on our AMD GPU (ROCm on Windows), the library kernel for the conv
  *weight* gradient was ~50× slower than the forward pass. A conv is a matrix product over image
  patches, so the weight gradient can be computed as `unfold` (cut into patches) + batched matrix
  multiply + sum over the batch, which uses fast GEMM kernels. Same maths, same numbers (tested);
  DrQ updates went from 172 to 102 ms. Config `conv_grad: unfold | native`.
- **`utils.hard_exit`**: some GPU processes hang forever at exit on ROCm/Windows while holding
  GPU memory; train.py ends with an OS-level `TerminateProcess` after all files are flushed.
- **`utils.soft_update`**: the Polyak update in one fused `lerp_` per tensor.
- **One run at a time**: two runs on the 16 GB GPU spilled into system memory and ran ~6× slower
  (STUDY_NOTES Phase 6). TF32 is disabled so results are comparable across GPUs.

---

## 12. Running experiments and analysing them

- `python train.py --method drq --task walker-walk --seed 1` — one run.
- `scripts/run_grid.py` — the methods × tasks × seeds grid, one job at a time, resumable (skips
  runs with `final.pt`), refuses to start if a stray Python process holds GPU memory, kills runs
  that stop logging. `--status` prints a table. `scripts/run_phase8_10.ps1` queues the Phase 8/10
  runs behind it.
- `analysis/plots.py` — learning curves: mean over seeds, 95% bootstrap band, single seeds as thin
  lines, published 100k scores as diamonds.
- `analysis/aggregate.py` — the 100k table, flags > 2 std from the papers, "fraction of the
  pixel→state gap closed" `(R_m − R_pixelSAC)/(R_stateSAC − R_pixelSAC)`, and the **IQM**:
  the mean of the middle 50% of all task × seed scores (/1000), with a **stratified bootstrap**
  CI (resample seeds within each task). IQM is robust to one outlier seed; with 3 seeds the
  intervals are honestly wide (Agarwal et al. 2021).
- `analysis/compare_video.py`, `progress_montage.py`, `agent_view.py` — videos and figures.

---

## 13. Tests (`tests/`)
Run `python -m pytest -q -m "not slow"` (~1–2 min). Highlights worth reading as documentation:
- `test_buffer.py`: frame-stack reconstruction, episode padding, ring wrap-around.
- `test_sac.py`: actor loss never changes the critic; convs are tied and trained only by the critic.
- `test_drq.py`: DrQ with no shift and K = M = 1 equals pixel SAC exactly.
- `test_curl.py`: InfoNCE accuracy rises on a fixed batch; the key encoder gets no gradient.
- `test_sac_ae_attn.py`: 5-bit target, reconstruction improves, attention rows sum to 1, the
  attention trunk is tied and not trained by the actor.
- `test_fastconv.py`: the unfold weight gradient equals PyTorch's.

---

## 14. Glossary

| symbol / key | meaning |
|---|---|
| o, o' | observation now / next (9×84×84 uint8 for pixels) |
| a, ã | stored action / freshly sampled action |
| r, γ (`discount`) | reward / discount 0.99 |
| Q_1, Q_2 / Q' | twin critics / their target copies |
| y | TD target |
| π(a\|o), μ, σ | policy, its mean and std before tanh |
| α (`init_temperature` 0.1, `alpha_lr` 1e-4) | entropy temperature |
| H̄ (`target_entropy`) | target entropy, −action dim |
| τ (`critic_tau` 0.01, `encoder_tau` 0.05) | Polyak rates of the target networks |
| K, M (`drq_K`, `drq_M`) | DrQ views in the target / in the loss |
| W | CURL's bilinear similarity matrix |
| λ_z, λ_θ | SAC-AE latent penalty / decoder weight decay |
| `action_repeat` | env steps per agent step |
| `init_random_steps` | warm-up agent steps with random actions (1000) |
| `batch_size` | 512 (128 for SAC-AE) |
| env step vs agent step | physics step vs decision; budgets are in env steps |
| IQM | interquartile mean of normalised scores |
