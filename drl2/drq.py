"""DrQ: SAC with image augmentation in the update (Kostrikov, Yarats & Fergus 2020, arXiv:2004.13649).

DrQ changes only the critic's data, not the networks or the losses' form. With f = random_shift
(pad 4, sec. 3.1) and independent draws f_1..f_K, f_1..f_M:

  target (sec. 3.3, eq. for y_i, "K augmentations"):
      y = r + gamma * not_done * (1/K) sum_k [ min_j Q'_j(f_k(o'), a'_k) - alpha log pi(a'_k | f_k(o')) ],
      a'_k ~ pi(.|f_k(o'))                       -> averaging lowers the variance of the target.
  critic loss (sec. 3.3, "M augmentations"):
      J_Q = (1/M) sum_m sum_i MSE(Q_i(f_m(o), a), y)   -> the same y for every view: the critic is
                                                         pushed to give one value to all shifts of o
                                                         (an implicit invariance regulariser).
  actor and alpha: SAC losses on one augmented view f_1(o) (Algorithm 1 uses the first view).

Difference from pixel SAC (drl2/sac.py): pixel SAC is the special case "no shift, K = M = 1".
Nothing else differs (same encoder, same hyper-parameters, same batch 512), so any gap between
the two in the results is due to augmentation alone.

Note on M: the paper averages over M; summing (as some implementations do) only rescales the
loss by M, which Adam's per-parameter normalisation almost entirely cancels.

Implementation: the K (and M) views are concatenated along the batch dimension and pushed through
the networks in one call. This is exact (no BatchNorm; LayerNorm is per sample) and much faster on
the GPU than K separate small calls.

Variant drq_cutout (configs/drq_cutout.yaml): f = random_cutout(random_shift(.)), everything else as in DrQ.

Augmentation happens only in update(); act() inherits SACAgent.act, which never augments.

Written by AI agent (see docs/PROVENANCE.md).
"""

import torch
import torch.nn.functional as F

from drl2.augment import random_cutout, random_shift
from drl2.sac import SACAgent


class DrQAgent(SACAgent):
    def __init__(self, obs_shape, action_shape, cfg, device):
        super().__init__(obs_shape, action_shape, cfg, device)
        self.pad, self.K, self.M = cfg["pad"], cfg["drq_K"], cfg["drq_M"]
        self.cutout_p = cfg.get("cutout_p", 0.0)   # 0 = plain DrQ (draws no extra random numbers)

    def views(self, obs_u8, n):
        """n independent random shifts of a uint8 batch, stacked: (n*B, C, H, W) float in [0, 1].
        Shifting uint8 before the /255 moves 4x fewer bytes than shifting floats."""
        return self.preprocess(torch.cat([random_cutout(random_shift(obs_u8, self.pad), self.cutout_p)
                                          for _ in range(n)]))

    def update(self, batch, step):
        obs_u8, next_u8 = batch["obs"], batch["next_obs"]
        action, reward, not_done = batch["action"], batch["reward"], batch["not_done"]
        B = action.shape[0]

        # Target y averaged over K views of o' (each view gets its own a'_k sample).
        next_views = self.views(next_u8, self.K)
        y = self.critic_target_value(next_views, reward.repeat(self.K, 1), not_done.repeat(self.K, 1))
        y = y.view(self.K, B, 1).mean(0)                                   # (1/K) sum_k

        # Critic loss on M views of o, all against the same y. MSE over the stacked M*B rows equals
        # the average over m of the per-view MSEs.
        obs_views = self.views(obs_u8, self.M)
        metrics = self.update_critic(obs_views, action.repeat(self.M, 1), y.repeat(self.M, 1))

        if step % self.actor_update_freq == 0:
            metrics.update(self.update_actor_and_alpha(obs_views[:B]))     # first view f_1(o)
        if step % self.critic_target_update_freq == 0:
            self.update_critic_target()
        return metrics
