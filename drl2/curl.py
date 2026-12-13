"""CURL: SAC plus a contrastive (InfoNCE) loss on the encoder (Laskin, Srinivas & Abbeel 2020,
arXiv:2004.04136).

Observations are rendered at 100x100 and stored at that size. In the update:
  anchor   q-view = random_crop(o, 84)    -> also the input of the critic and actor losses (sec. 4.4)
  positive k-view = random_crop(o, 84)    (an independent crop of the SAME observation)
  next obs        = random_crop(o', 84)   for the TD target
At act time the 84x84 centre crop is used (act_obs), so the policy sees a fixed window.

Contrastive loss (sec. 4.2-4.3, eq. 1-2), batch of B observations:
  q_i = f_q(anchor_i)               online (query) encoder = the critic's encoder, gets gradients
  k_j = f_k(positive_j)             key encoder = the target critic's encoder (momentum / EMA copy,
                                    tau = encoder_tau = 0.05), no gradient
  logits_ij = q_i^T W k_j           bilinear similarity, W is a learned 50x50 matrix
  L = cross_entropy(logits, labels = [0..B-1])
Row i asks: "which of the B keys comes from the same observation as anchor i?" The other B-1 keys
in the batch are the negatives. Minimising L pulls q_i towards its own k_i and away from the rest,
so the encoder must keep what identifies an observation and may drop what the crop changes.

Gradients of L reach the critic's encoder (convs + fc + LayerNorm) and W, through their own Adam
optimiser (curl_lr). The critic's optimiser also steps the encoder (on the TD loss), as in CURL:
the encoder is trained by both losses, the actor still never trains it.

Difference from pixel SAC: (1) 100 -> 84 random crop on the RL inputs (an augmentation, like DrQ's
shift but larger: up to 16 px), (2) the extra contrastive loss. No target / loss averaging as in DrQ.

Written by AI agent (see docs/PROVENANCE.md).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from drl2.augment import center_crop, random_crop
from drl2.sac import SACAgent


class CURLHead(nn.Module):
    """Bilinear similarity logits_ij = z_a_i^T W z_pos_j (CURL eq. 2)."""

    def __init__(self, feature_dim):
        super().__init__()
        # The paper does not state W's initialisation; uniform [0, 1) is a simple non-degenerate start.
        self.W = nn.Parameter(torch.rand(feature_dim, feature_dim))

    def compute_logits(self, z_a, z_pos):
        logits = z_a @ self.W @ z_pos.T                     # (B, B)
        # Subtracting each row's max changes no softmax probability but avoids exp() overflow.
        return logits - logits.max(dim=1, keepdim=True).values.detach()


class CURLAgent(SACAgent):
    metric_keys = SACAgent.metric_keys + ("curl_loss", "curl_acc")

    def __init__(self, obs_shape, action_shape, cfg, device):
        super().__init__(obs_shape, action_shape, cfg, device)
        self.image_size = cfg["image_size"]
        self.curl = CURLHead(cfg["feature_dim"]).to(device)
        # Online encoder + W. (Two Adam optimisers touch the encoder: critic_opt and this one.)
        self.curl_opt = torch.optim.Adam(list(self.critic.encoder.parameters()) + list(self.curl.parameters()),
                                         lr=cfg["curl_lr"])

    def act_obs(self, obs):
        return center_crop(obs, self.image_size)            # deterministic 84 window, no augmentation

    def crop(self, obs_u8):
        return self.preprocess(random_crop(obs_u8, self.image_size))

    def update_curl(self, anchor, positive):
        z_a = self.critic.encoder(anchor)                   # query, with gradient
        with torch.no_grad():
            z_pos = self.critic_target.encoder(positive)    # key, momentum encoder
        logits = self.curl.compute_logits(z_a, z_pos)
        labels = torch.arange(logits.shape[0], device=logits.device)  # positive pairs on the diagonal
        loss = F.cross_entropy(logits, labels)
        self.curl_opt.zero_grad(set_to_none=True)
        loss.backward()
        self.curl_opt.step()
        acc = (logits.argmax(1) == labels).float().mean()  # chance level 1/B
        return {"curl_loss": loss.detach(), "curl_acc": acc.detach()}

    def update(self, batch, step):
        obs_u8 = batch["obs"]
        anchor, positive = self.crop(obs_u8), self.crop(obs_u8)
        next_obs = self.crop(batch["next_obs"])
        action, reward, not_done = batch["action"], batch["reward"], batch["not_done"]

        target_q = self.critic_target_value(next_obs, reward, not_done)
        metrics = self.update_critic(anchor, action, target_q)
        if step % self.actor_update_freq == 0:
            metrics.update(self.update_actor_and_alpha(anchor))
        if step % self.critic_target_update_freq == 0:
            self.update_critic_target()
        metrics.update(self.update_curl(anchor, positive))  # every step (CURL App. A)
        return metrics

    def state_dict(self):
        return {**super().state_dict(), "curl": self.curl.state_dict()}

    def load_state_dict(self, sd):
        super().load_state_dict(sd)
        self.curl.load_state_dict(sd["curl"])
