"""Does the action predictor of a drq_kp_inv run use the motion caused by the action, or guess the policy?

Fresh episodes with the final policy (sampled actions, as in training). L_ssl (1.0 = mean action) is computed
  real    with the true next frame,
  frozen  with the next frame's keypoints replaced by the current ones (motion after the action = 0).
frozen > real is necessary, but g never saw frozen inputs in training, so part of the rise can come from the
unusual input. Hence a second test: new small MLPs trained on the same keypoints WITH and WITHOUT the motion after
the action, scored on episodes they did not see. Without = how far guessing the policy gets.

  cd analysis && python inverse_check.py D:/drl2_runs/drq_kp_inv/cheetah-run/seed1

Written by AI agent (see docs/PROVENANCE.md).
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common import load_agent
from drl2.networks import mlp


def probe(x, a, ep, n_test, steps=1500):
    """Held-out loss of a fresh MLP x -> a, relative to always predicting the training mean."""
    train = ep < ep.max() + 1 - n_test
    mean, std = x[train].mean(0), x[train].std(0).clamp_min(1e-4)
    x = (x - mean) / std
    torch.manual_seed(0)
    g = mlp(x.shape[1], 256, a.shape[1], depth=1)
    opt = torch.optim.AdamW(g.parameters(), lr=1e-3, weight_decay=1e-2)
    xt, at = x[train], a[train]
    for _ in range(steps):
        i = torch.randint(len(xt), (256,))
        loss = F.mse_loss(g(xt[i]), at[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return (F.mse_loss(g(x[~train]), a[~train]) / F.mse_loss(at.mean(0).expand_as(a[~train]), a[~train])).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--test-episodes", type=int, default=3)
    args = ap.parse_args()
    agent, _, make_eval_env = load_agent(Path(args.run_dir), "final.pt")
    enc = agent.critic.encoder
    torch.manual_seed(0)
    mus, acts, ep = [], [], []
    for e in range(args.episodes):
        env = make_eval_env(3 + e)
        obs, done = env.reset(), False
        while not done:
            a = agent.act(obs, sample=True)
            nxt, _, done, *_ = env.step(a)
            with torch.no_grad():
                x = agent.preprocess(np.concatenate([obs, nxt[-3:]])).unsqueeze(0)
                mus.append(enc.keypoints(x)[0][0])
            acts.append(torch.as_tensor(a, dtype=torch.float32))
            ep.append(e)
            obs = nxt
    mu, a, ep = torch.stack(mus), torch.stack(acts), torch.tensor(ep)
    frozen = mu.clone()
    frozen[:, 3] = mu[:, 2]
    with torch.no_grad():
        real, froz = agent.inverse_loss(mu, a).item(), agent.inverse_loss(frozen, a).item()
    print(f"{len(a)} steps. trained g: real {real:.2f}, frozen next frame {froz:.2f}")
    d = (mu[:, 1:] - mu[:, :-1]) * enc.delta_scale
    past = torch.cat([mu[:, 2].flatten(1), d[:, :2].flatten(1)], 1)
    full = torch.cat([past, d[:, 2].flatten(1)], 1)
    print(f"new MLPs, unseen episodes: with motion after the action {probe(full, a, ep, args.test_episodes):.2f}, "
          f"without {probe(past, a, ep, args.test_episodes):.2f}")


if __name__ == "__main__":
    main()
