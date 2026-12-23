"""Did the encoder learn to cope with hidden image parts? Final models on cheetah-run, no training, CPU (about 1 min).

The 600 common states of shift_check.py (from Pixel SAC, drq_km1 and DrQ seed-1 policies). In each, half of a 10 x 10 grid of cells is set to
black (the mask of drq_mlr, single images, no help from other time steps), 4 random masks per state.
  feature error = mean ||f(masked) - f(full)||^2 / variance of f(full) over the states
                  0 = same features as from the full image; 1 = as bad as always answering the mean feature
  Q error       = RMS change of min(Q1, Q2) / std of Q over the states (as in shift_check.py)
drq_mlr was trained on such masks and DrQ was not, so a lower error is expected; it shows the extra loss reached the encoder, not that it helps.

  cd analysis && python mask_check.py

Written by AI agent (see docs/PROVENANCE.md).
"""

from pathlib import Path

import torch

from common import DEFAULT_RUNS, load_agent
from drl2.drq_mlr import cube_mask
from shift_check import collect

TASK, MASKS = "cheetah-run", 4


@torch.no_grad()
def outputs(agent, x, a):
    f = torch.cat([agent.critic.encoder(b) for b in x.split(200)])
    fa = torch.cat([f, a], -1)
    return f, torch.min(agent.critic.Q1(fa), agent.critic.Q2(fa))


obs, act, _ = collect(TASK)
x = obs.float() / 255.0
torch.manual_seed(0)
masked = [x.masked_fill(cube_mask(len(x), 1, 1, 10, 0.5, 84, x.device)[:, 0], 0) for _ in range(MASKS)]
for m in ("drq", "drq_cutout", "drq_mlr"):
    for run in sorted((Path(DEFAULT_RUNS) / m / TASK).glob("seed[0-9]")):
        agent, _, _ = load_agent(run, "final.pt")
        f0, q0 = outputs(agent, x, act)
        fs, qs = map(torch.stack, zip(*[outputs(agent, v, act) for v in masked]))
        fe = (fs - f0).pow(2).mean() / f0.var(0).mean()
        qe = (qs - q0).pow(2).mean().sqrt() / q0.std()
        print(f"{m:11s} {run.name}  feature error {fe:.2f}   Q error {qe:.2f}   (feature variance {f0.var(0).mean():.3f})", flush=True)
