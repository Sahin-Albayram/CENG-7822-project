"""How much does a trained critic's value change when the same image is shifted a little? No training, CPU.

States: 2 fresh episodes each of the seed-1 final policies of Pixel SAC, DrQ with one shift, and DrQ (sampled actions), 100 frames
per episode, so every model of a task sees the same 600 states, actions and shifts. Each state gets 8 random shifts of up to 4 px (as in DrQ).
  sensitivity = RMS change of Q under a shift / std of Q over the states     (0 = shift ignored; 1 = a shift moves Q as
                much as going to a different state). Q = min(Q1, Q2). The division makes models with different Q scales comparable.
  "own" = the same on the frames of the model's own method only (Pixel SAC rarely saw DrQ's good states).
  policy = the same ratio for the mean action.

Rule, written before the first run: the prediction "Pixel SAC changes the most" holds on a task if all three Pixel SAC seeds are above
all seeds of both shift-trained methods (drq_km1, drq). SAC-AE is a control: no shifts in training, but better scores than Pixel SAC.
Limit: the shift-trained critics were trained to ignore shifts, so a low value is expected; it shows that they learned it and that
Pixel SAC did not get it by itself. It is not a measure of overfitting to the replay buffer (the buffers were not saved).

  cd analysis && python shift_check.py cheetah-run

Written by AI agent (see docs/PROVENANCE.md).
"""

import sys
from pathlib import Path

import numpy as np
import torch

from common import DEFAULT_RUNS, load_agent
from drl2.augment import random_shift

SOURCES = ["pixel_sac", "drq_km1", "drq"]
METHODS = ["pixel_sac", "sac_ae", "drq_km1", "drq", "drq_kp_inv"]
EPISODES, FRAMES, SHIFTS = 2, 100, 8


def collect(task):
    obs_l, act_l, src = [], [], []
    for k, m in enumerate(SOURCES):
        agent, _, make_eval_env = load_agent(Path(DEFAULT_RUNS) / m / task / "seed1", "final.pt")
        torch.manual_seed(k)
        for e in range(EPISODES):
            env = make_eval_env(200 + e)
            o, done, ep = env.reset(), False, []
            while not done:
                a = agent.act(o, sample=True)
                ep.append((np.array(o), a))
                o, _, done, *_ = env.step(a)
            for i in np.linspace(0, len(ep) - 1, FRAMES).astype(int):
                obs_l.append(ep[i][0])
                act_l.append(ep[i][1])
                src.append(k)
    return torch.as_tensor(np.stack(obs_l)), torch.as_tensor(np.stack(act_l)).float(), np.array(src)


@torch.no_grad()
def outputs(agent, x, a):
    q = [torch.min(*agent.critic(b, c)) for b, c in zip(x.split(200), a.split(200))]
    mu = [agent.actor(b, compute_pi=False)[0] for b in x.split(200)]
    return torch.cat(q), torch.cat(mu)


def ratio(base, moved, keep):
    """base (N, d), moved (S, N, d) -> RMS shift change / std over states, pooled over d."""
    b, m = base[keep], moved[:, keep]
    return ((m - b).pow(2).mean() / b.var(0).mean()).sqrt().item()


def main(task):
    obs, act, src = collect(task)
    x = obs.float() / 255.0
    torch.manual_seed(0)
    views = [random_shift(x) for _ in range(SHIFTS)]
    print(f"{task}: {len(x)} states x {SHIFTS} shifts")
    for m in METHODS:
        res = []
        for run in sorted((Path(DEFAULT_RUNS) / m / task).glob("seed[0-9]")):
            agent, _, _ = load_agent(run, "final.pt")
            q0, p0 = outputs(agent, x, act)
            qs, ps = map(torch.stack, zip(*[outputs(agent, v, act) for v in views]))
            own = src == SOURCES.index(m) if m in SOURCES else np.ones(len(src), bool)
            al = np.ones(len(src), bool)
            res.append((ratio(q0, qs, al), ratio(q0, qs, own), ratio(p0, ps, al), q0.std().item(), (qs - q0).pow(2).mean().sqrt().item()))
        if res:
            r = np.array(res).T
            print(f"{m:11s}" + " | ".join(f"{n} {v.mean():.2f} [{' '.join(f'{y:.2f}' for y in v)}]"
                                          for n, v in zip(("Q", "Q own", "policy", "std Q", "RMS dQ"), r)), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
