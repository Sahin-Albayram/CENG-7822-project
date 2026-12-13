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
