"""Would the spread of the heatmaps (and their peak height) help the keypoint encoder? No RL training.

For each trained encoder, small MLPs read the robot's true joint angles (6) and velocities (9) from:
  pos    mu of the newest frame + motions (2 frame differences): 6K numbers
  pos+cov        + var_x, var_y, cov_xy of each softmax map, newest + 2 differences
  pos+cov+peak   + log of the largest value of each map, newest + 2 differences
and the same three with phi, the local features the critic already gets (h, h+cov, h+cov+peak).
Same frames for every encoder: sampled actions of the three final policies (drq_kp, drq_kp_ssl, drq_kp_inv).
Score = held-out MSE / variance (0 perfect, 1 = predicting the mean), episodes never shared between train,
early-stopping and test; 4 folds.

Rule, written before the first run: a GPU run is worth it if, WITH phi (what the critic really sees), cov or cov+peak
lowers the joint-angle or the velocity error by at least 10% on average over the three trained encoders, and
the error falls for each of the three. A gain only without phi means phi already carries the information.
Limit: this measures what can be read out, not whether the RL agent would use it.

  cd analysis && python spread_check.py collect <run_dir> <out.npz> [--first-seed 100]
  cd analysis && python spread_check.py probe <run_dir> <a.npz> <b.npz> <c.npz> [--ckpt final.pt]

Written by AI agent (see docs/PROVENANCE.md).
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common import load_agent
from drl2.networks import mlp

EPISODES, FOLDS = 8, 4


def collect(args):
    agent, _, make_eval_env = load_agent(Path(args.run_dir), "final.pt")
    torch.manual_seed(args.first_seed)
    obs_l, y, ep = [], [], []
    for e in range(EPISODES):
        env = make_eval_env(args.first_seed + e)
        obs, done = env.reset(), False
        while not done:
            obs, _, done, *_ = env.step(agent.act(obs, sample=True))
            obs_l.append(obs)
            y.append(np.concatenate([env.physics.data.qpos[3:9], env.physics.data.qvel[:9]]))
            ep.append(e)
    np.savez(args.files[0], obs=np.stack(obs_l), y=np.array(y, np.float32), ep=np.array(ep))
    print(f"{args.run_dir}: {len(y)} frames")


def newest_and_diffs(x):
    """(B, 3, K, c) -> newest frame and the two frame differences, flat."""
    return torch.cat([x[:, 2].flatten(1), (x[:, 1:] - x[:, :-1]).flatten(1)], 1)


@torch.no_grad()
def features(enc, obs):
    h, cov, peak = [], [], []
    for o in torch.as_tensor(obs).split(128):
        mu, p, f = enc.keypoints(o.float() / 255.0)
        gx, gy = enc.grid.unbind(-1)
        mx, my = mu.unbind(-1)
        cov.append(newest_and_diffs(torch.stack([p @ gx**2 - mx**2, p @ gy**2 - my**2, p @ (gx * gy) - mx * my], -1)))
        peak.append(newest_and_diffs(p.amax(-1, keepdim=True).clamp_min(1e-8).log()))
        h.append(enc.vector(mu, p, f))
    h, cov, peak = map(torch.cat, (h, cov, peak))
    pos = h[:, : 6 * enc.K]
    return {"pos": pos, "pos+cov": torch.cat([pos, cov], 1), "pos+cov+peak": torch.cat([pos, cov, peak], 1),
            "h": h, "h+cov": torch.cat([h, cov], 1), "h+cov+peak": torch.cat([h, cov, peak], 1)}


def probe(x, y, train, val, test, seed, steps=1200):
    m, s = x[train].mean(0), x[train].std(0).clamp_min(1e-4)
    x = ((x - m) / s).clamp(-10, 10)
    y = (y - y[train].mean(0)) / y[train].std(0)
    torch.manual_seed(seed)
    g = mlp(x.shape[1], 256, y.shape[1], depth=1)
    opt = torch.optim.AdamW(g.parameters(), lr=1e-3, weight_decay=1e-2)
    xt, yt, best = x[train], y[train], (np.inf, None)
    for t in range(1, steps + 1):
        i = torch.randint(len(xt), (256,))
        loss = F.mse_loss(g(xt[i]), yt[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if t % 100 == 0:
            with torch.no_grad():
                v = F.mse_loss(g(x[val]), y[val]).item()
                if v < best[0]:
                    best = v, (g(x[test]) - y[test]).pow(2).mean(0) / y[test].var(0)
    return best[1][:6].mean().item(), best[1][6:].mean().item()


def run_probe(args):
    agent, cfg, _ = load_agent(Path(args.run_dir), args.ckpt)
    data = [np.load(f) for f in args.files]
    obs, y = np.concatenate([d["obs"] for d in data]), torch.as_tensor(np.concatenate([d["y"] for d in data]))
    fold = torch.as_tensor(np.concatenate([d["ep"] for d in data]) % FOLDS)   # 2 episodes of each policy per fold
    if args.ckpt != "final.pt":
        print("(untrained)", end=" ")
    feats = features(agent.critic.encoder, obs)
    print(f"{cfg['method']} {args.ckpt}, {len(y)} frames; mean over {FOLDS} folds [each fold]")
    for name, x in feats.items():
        if args.sets and name not in args.sets:
            continue
        r = np.array([probe(x, y, (fold != k) & (fold != (k + 1) % FOLDS), fold == (k + 1) % FOLDS, fold == k, k)
                      for k in range(FOLDS)]).T
        print(f"{name:13s} {x.shape[1]:4d} | angles {r[0].mean():.3f} [{' '.join(f'{v:.3f}' for v in r[0])}]"
              f" | velocities {r[1].mean():.3f} [{' '.join(f'{v:.3f}' for v in r[1])}]", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["collect", "probe"])
    ap.add_argument("run_dir")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--ckpt", default="final.pt")
    ap.add_argument("--sets", nargs="+", help="only these inputs, e.g. pos h")
    ap.add_argument("--first-seed", type=int, default=100)
    args = ap.parse_args()
    collect(args) if args.mode == "collect" else run_probe(args)
