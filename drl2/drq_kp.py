"""DrQ with the keypoint encoder, optionally plus a self-supervised loss (Phase 10 extension).

  drq_kp       the DrQ losses unchanged; only the encoder differs (drl2/networks.py KeypointEncoder).
  drq_kp_ssl   adds to the critic loss a prediction of what changes in the next frame:

      L_encoder = L_critic + lambda * L_ssl
      L_ssl = mean( (g(h_t, a_t) - D / rms(D))^2 ),    D = change of the image from frame t to t+1

h_t is the keypoint vector (positions, motion, features) before the fc layer. A static background
gives D = 0, so only moving parts have to be predicted, and g needs to know where they are.

Choices:
- D is greyscale at 42x42 (2x2 average): enough to see limbs, and cheap. g is a small MLP on h_t
  and a_t. Finn et al. 2016 also decode keypoints to a small greyscale image.
- Dividing by rms(D) makes "predict no change" score 1.0, so the number is readable (below 1 =
  learned something) and lambda does not depend on how much the images move.
- Frames t and t+1 get the SAME random shift. With independent shifts D would mostly show the shift.

  drq_kp_inv   the same with another L_ssl: which action was taken? (inverse dynamics)

      L_ssl = mean( (g(m_t) - a_t)^2 ) / var(a),
      m_t = [mu^t, s d^(t-1), s d^t, s d^(t+1)]    keypoint positions and motions only

An action is a torque, i.e. it changes the motion of the limbs: m_t holds the position, the motion
before the action and the motion after it. Something the robot does not control says nothing about
a_t, so following the background does not lower this loss (the argument of Pathak et al. 2017,
arXiv:1705.05363); L_ssl of drq_kp_ssl does reward it. phi is left out on purpose: the action must be
readable from WHERE the keypoints are. 1.0 = always predicting the batch's mean action.
Weak point: a_t was chosen from o_t, so g can guess part of it without looking at d^(t+1).

  drq_kp_inv_cov   drq_kp_inv, and the critic and actor also get the covariance of each heatmap
      (KeypointEncoder use_cov). The action prediction is unchanged: positions and motions only.

The actor does not train the encoder (as in DrQ). No extra environment steps: the loss uses the
replay batch that the critic already uses.

Written by AI agent (see docs/PROVENANCE.md).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from drl2.drq import DrQAgent
from drl2.networks import mlp, weight_init


def change_target(frame, next_frame):
    """Greyscale 2x2-averaged image change, (B, 3, 84, 84) floats in [0, 1] -> (B, 42*42)."""
    return F.avg_pool2d((next_frame - frame).mean(1, keepdim=True), 2).flatten(1)


class DrQKeypointAgent(DrQAgent):
    metric_keys = DrQAgent.metric_keys + ("kp_spread", "kp_temp", "ssl_loss")

    def __init__(self, obs_shape, action_shape, cfg, device):
        super().__init__(obs_shape, action_shape, cfg, device)
        self.ssl_lambda = cfg["ssl_lambda"]
        self.inverse = cfg.get("ssl_target", "image") == "action"     # drq_kp_inv
        self.predictor = None
        if self.ssl_lambda > 0:
            enc = self.critic.encoder
            n_in, n_out = ((8 * enc.K, action_shape[0]) if self.inverse
                           else (enc.fc.in_features + action_shape[0], 42 * 42))
            self.predictor = mlp(n_in, cfg["ssl_hidden"], n_out, depth=1).to(device)
            self.predictor.apply(weight_init)
            nn.init.zeros_(self.predictor[-1].weight)  # starts at 0 ("no change"), loss ~1.0 (random: ~300)
            self.predictor_opt = torch.optim.Adam(self.predictor.parameters(), lr=cfg["lr"])

    def ssl_loss(self, h, action, frame, next_frame):
        target = change_target(frame, next_frame)
        pred = self.predictor(torch.cat([h, action], dim=-1))
        # g predicts D / rms(D), i.e. numbers of size ~1. Predicting D itself (~0.01) made Adam's first
        # steps overshoot, and g then stayed at "no change" for good.
        return F.mse_loss(pred, target / target.pow(2).mean().sqrt().clamp_min(1e-4))

    def inverse_loss(self, mu, action):
        """mu (B, 4, K, 2): keypoints of the 3 frames of o_t and of the next frame."""
        d = (mu[:, 1:] - mu[:, :-1]) * self.critic.encoder.delta_scale
        pred = self.predictor(torch.cat([mu[:, 2].flatten(1), d.flatten(1)], dim=-1))
        return F.mse_loss(pred, action) / action.var(0, unbiased=False).mean().clamp_min(1e-4)

    def update_critic_views(self, views, action, target_q):
        """(1/M) sum_m [ L_critic(view m) + lambda * L_ssl(view m) ], one backward pass per view.

        DrQAgent pushes all M views through the encoder at once. Here each view is 3 single frames,
        and M x 512 x 3 images overflow a 16 GB card, so the views go one by one and their gradients
        add up in .grad: the same gradient, half the memory (tests/test_drq_kp.py)."""
        enc = self.critic.encoder
        self.critic_opt.zero_grad(set_to_none=True)
        if self.predictor is not None:
            self.predictor_opt.zero_grad(set_to_none=True)
        logs = []
        for view in views.chunk(self.M):                      # (B, 12, H, W): obs stack + next frame
            obs, next_frame = view[:, :-3], view[:, -3:]
            if self.inverse:  # all 4 frames in one pass; h uses the first 3 only (no look into the future)
                mu, p, f = enc.keypoints(view)
                h = enc.vector(mu[:, :3], p[:, :3], f[:, :3])
            else:
                h = enc.forward_conv(obs)
            za = torch.cat([enc.head(h), action], dim=-1)
            q1, q2 = self.critic.Q1(za), self.critic.Q2(za)
            critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
            loss, log = critic_loss, {"critic_loss": critic_loss.detach(), "q_mean": q1.detach().mean()}
            if self.predictor is not None:
                ssl = self.inverse_loss(mu, action) if self.inverse else self.ssl_loss(h, action, obs[:, -3:], next_frame)
                loss, log["ssl_loss"] = critic_loss + self.ssl_lambda * ssl, ssl.detach()
            (loss / self.M).backward()
            logs.append(log)
        self.critic_opt.step()
        if self.predictor is not None:
            self.predictor_opt.step()
        return {k: torch.stack([l[k] for l in logs]).mean() for k in logs[0]}

    def update(self, batch, step):
        # Same steps and same losses as DrQAgent.update; only the critic step differs (above).
        action, B = batch["action"], batch["action"].shape[0]
        y = self.critic_target_value(self.views(batch["next_obs"], self.K), batch["reward"].repeat(self.K, 1),
                                     batch["not_done"].repeat(self.K, 1)).view(self.K, B, 1).mean(0)
        # Shift [obs, next frame] together (12 channels).
        views = self.views(torch.cat([batch["obs"], batch["next_obs"][:, -3:]], dim=1), self.M)
        metrics = self.update_critic_views(views, action, y)
        if step % self.actor_update_freq == 0:
            metrics.update(self.update_actor_and_alpha(views[:B, :-3]))
        if step % self.critic_target_update_freq == 0:
            self.update_critic_target()
        if step % 50 == 0:  # diagnostics on a few images
            enc = self.critic.encoder
            metrics["kp_spread"] = enc.spread(self.preprocess(batch["obs"][:64]))
            metrics["kp_temp"] = enc.log_temp.detach().exp().mean()
        return metrics

    def state_dict(self):
        sd = super().state_dict()
        if self.predictor is not None:
            sd["predictor"] = self.predictor.state_dict()
        return sd

    def load_state_dict(self, sd):
        super().load_state_dict(sd)
        if self.predictor is not None:
            self.predictor.load_state_dict(sd["predictor"])
