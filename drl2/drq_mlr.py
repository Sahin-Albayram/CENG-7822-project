"""DrQ + masking prediction: the auxiliary loss of MLR (Yu et al. 2022, "Mask-based Latent Reconstruction for
Reinforcement Learning", arXiv:2201.12096) added to DrQ. Method name: drq_mlr.

The DrQ losses (drl2/drq.py) are unchanged. After each DrQ update, a second loss trains the critic's encoder on short
sequences of K consecutive observations from the replay buffer:

  1. Mask (sec. 3.2 i): half of the image cells are set to 0 (black). The image is a 10 x 10 grid of cells; a cell stays
     hidden for k = 8 time steps in a row ("cube"), so the answer cannot simply be copied from the previous frame.
  2. Encode (ii): masked o_t  -> online encoder f (the critic's, with gradient) -> s~_t
                  full   o_t  -> target encoder f' (the target critic's, slow copy, no gradient) -> s'_t
  3. Decode (iii, eq. 2-4): a small transformer phi reads the sequence [s~_t, a_t, s~_t+1, a_t+1, ...] with
     sine/cosine time positions and outputs s^_t for every time step.
  4. Compare (iv, eq. 5):  L_mlr = 1 - (1/K) sum_i cos( q(g(s^_t+i)), g'(s'_t+i) )
     g, q: small MLPs; g' = slow copy of g, no gradient. 0 = perfect.

To do well, the encoder must fill in hidden body parts from the visible ones, from the other time steps and the actions.
Decoder, g and q are used in training only; acting uses the plain encoder on the full image.

Collapse check: a network that gives the same features for every image would also reach a low loss. `mlr_base` is the loss
of the best constant answer (the mean target direction of the batch); L_mlr must be clearly below it, and mlr_base must
stay well above 0.

As in the paper / its published code (github.com/microsoft/Mask-based-Latent-Reconstruction, DMControl part, read not
copied): K 16, k 8, 50% masked (exact), 128 sequences, 2 layers, 1 head, mask before augmentation, own Adam for f, phi, g
and q at half the encoder's lr, warm-up over 6000 updates then 1/sqrt decay, gradient norm clipped to 10.
Different here: DrQ's random shift instead of random crop + random intensity (so that the loss is the only change to
DrQ); 84 px images, so a cell is 8-9 px; our encoder ends in tanh; f' and g' use encoder_tau every 2nd update.

Written by AI agent (see docs/PROVENANCE.md).
"""

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from drl2.augment import random_shift
from drl2.drq import DrQAgent
from drl2.networks import mlp
from drl2.utils import soft_update


def cube_mask(b, seq_len, depth, grid, ratio, size, device):
    """(B, K, 1, size, size) bool, True = hidden. Exactly ratio * grid^2 cells are hidden per block of `depth` time steps;
    blocks and sequences are drawn independently."""
    assert seq_len % depth == 0, "mlr_seq_len must be a multiple of mlr_cube_depth"
    n = grid * grid
    rank = torch.rand(b, seq_len // depth, n, device=device).argsort(-1).argsort(-1)     # a random order of the cells
    cells = (rank < round(ratio * n)).view(b, seq_len // depth, grid, grid)
    pix = torch.arange(size, device=device) * grid // size                               # pixel -> its cell
    return cells[:, :, pix][:, :, :, pix].repeat_interleave(depth, dim=1).unsqueeze(2)


class Block(nn.Module):
    """Pre-LayerNorm transformer layer, one head (MLR eq. 3-4)."""

    def __init__(self, d):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x):
        q, k, v = self.qkv(self.ln1(x)).chunk(3, dim=-1)
        att = (q @ k.transpose(1, 2) / math.sqrt(q.shape[-1])).softmax(-1)               # every token sees every token
        x = x + self.out(att @ v)
        return x + self.mlp(self.ln2(x))


def time_positions(seq_len, d):
    """Sine/cosine table (K, d), MLR eq. 12-13."""
    pos = torch.arange(seq_len).float()[:, None]
    freq = 10000 ** (-torch.arange(0, d, 2).float() / d)
    return torch.stack([torch.sin(pos * freq), torch.cos(pos * freq)], dim=-1).flatten(1)[:, :d]


class MLRHead(nn.Module):
    """Decoder phi, projection g and prediction q (the parts that are thrown away after training)."""

    def __init__(self, d, action_dim, seq_len, layers, hidden):
        super().__init__()
        self.act_emb = nn.Linear(action_dim, d)
        self.blocks = nn.Sequential(*[Block(d) for _ in range(layers)])
        self.g, self.q = mlp(d, hidden, d, depth=1), mlp(d, hidden, d, depth=1)
        self.register_buffer("pos", time_positions(seq_len, d))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, s, action):
        """s (B, K, d) features of the masked images, action (B, K, A) -> predictions (B, K, d)."""
        x = torch.stack([s + self.pos, self.act_emb(action) + self.pos], dim=2).flatten(1, 2)   # s0, a0, s1, a1, ... (eq. 2)
        return self.q(self.g(self.blocks(x)[:, ::2]))                                           # state tokens only


class DrQMLRAgent(DrQAgent):
    metric_keys = DrQAgent.metric_keys + ("mlr_loss", "mlr_base")

    def __init__(self, obs_shape, action_shape, cfg, device):
        super().__init__(obs_shape, action_shape, cfg, device)
        self.seq_len, self.depth = cfg["mlr_seq_len"], cfg["mlr_cube_depth"]
        self.grid, self.ratio, self.k = cfg["mlr_grid"], cfg["mlr_mask_ratio"], cfg["frame_stack"]
        self.chunks = cfg["mlr_chunks"]
        self.mlr = MLRHead(cfg["feature_dim"], action_shape[0], self.seq_len, cfg["mlr_layers"], cfg["mlr_hidden"]).to(device)
        self.g_target = copy.deepcopy(self.mlr.g).requires_grad_(False)
        # Like CURL: the encoder is stepped by two optimisers, critic_opt (TD loss) and this one (L_mlr).
        self.mlr_params = list(self.critic.encoder.parameters()) + list(self.mlr.parameters())
        self.mlr_opt = torch.optim.Adam(self.mlr_params, lr=cfg["mlr_lr"])
        w = cfg["mlr_warmup"]
        self.mlr_sched = torch.optim.lr_scheduler.LambdaLR(
            self.mlr_opt, lambda x: 5e-4 + (1 - 5e-4) * x / w if x < w else math.sqrt(w / x))

    def stacks(self, frames):
        """(B, K + k - 1, 3, H, W) single frames -> (B, K, 3k, H, W) observations, as the frame stack builds them."""
        idx = (torch.arange(self.seq_len)[:, None] + torch.arange(self.k)).to(frames.device)
        return frames[:, idx].flatten(2, 3)

    def mlr_loss(self, frames, action):
        obs = self.stacks(frames)                                                        # (B, K, 9, H, W) uint8
        b, K = obs.shape[:2]
        hidden = cube_mask(b, K, self.depth, self.grid, self.ratio, obs.shape[-1], obs.device)
        view = lambda x: self.preprocess(random_shift(x.flatten(0, 1), self.pad))        # every image its own shift
        s = self.critic.encoder(view(obs.masked_fill(hidden, 0))).view(b, K, -1)
        pred = F.normalize(self.mlr(s, action), dim=-1)
        with torch.no_grad():
            target = F.normalize(self.g_target(self.critic_target.encoder(view(obs))), dim=-1).view(b, K, -1)
            base = 1 - target.flatten(0, 1).mean(0).norm()                               # loss of the best constant answer
        return 1 - (pred * target).sum(-1).mean(), base                                  # eq. 5

    def update_mlr(self, frames, action):
        """One step on L_mlr. The sequences go through in `mlr_chunks` equal parts whose gradients add up: the same
        gradient as in one go, with less GPU memory (tests/test_drq_mlr.py)."""
        self.mlr_opt.zero_grad(set_to_none=True)
        logs = []
        for f, a in zip(frames.chunk(self.chunks), action.chunk(self.chunks)):
            loss, base = self.mlr_loss(f, a)
            (loss * len(f) / len(frames)).backward()
            logs.append(torch.stack([loss.detach(), base]))
        loss, base = torch.stack(logs).mean(0)
        nn.utils.clip_grad_norm_(self.mlr_params, 10.0)
        self.mlr_opt.step()
        self.mlr_sched.step()
        return {"mlr_loss": loss, "mlr_base": base}

    def update_critic_target(self):
        super().update_critic_target()                                                   # includes f' (encoder_tau)
        soft_update(self.mlr.g, self.g_target, self.encoder_tau)

    def update(self, batch, step):
        metrics = super().update(batch, step)                                            # DrQ, unchanged
        metrics.update(self.update_mlr(batch["seq_frames"], batch["seq_action"]))
        return metrics

    def state_dict(self):
        return {**super().state_dict(), "mlr": self.mlr.state_dict(), "g_target": self.g_target.state_dict()}

    def load_state_dict(self, sd):
        super().load_state_dict(sd)
        self.mlr.load_state_dict(sd["mlr"])
        self.g_target.load_state_dict(sd["g_target"])
