"""SACAgent: soft actor-critic with automatic temperature (SAC v2, Haarnoja et al. 2018b).

The same class serves state SAC (identity encoder) and pixel SAC (conv encoder, Phase 3).
DrQ, CURL and SAC-AE subclass it and change only the parts their papers change.

Losses (SAC v2 numbering, arXiv:1812.05905):
  critic       J_Q  = E[(Q_i(o,a) - y)^2],  y = r + gamma * not_done * (min_j Q'_j(o',a') - alpha log pi(a'|o'))
                                                              a' ~ pi(.|o')                      (eq. 5-7, twin Q)
  actor        J_pi = E[alpha log pi(a~|o) - min_j Q_j(o, a~)],  a~ ~ pi(.|o) reparameterised     (eq. 10-12)
  temperature  J(alpha) = E[-alpha (log pi(a~|o) + H_target)]                                     (eq. 17-18)

Written by AI agent (see docs/PROVENANCE.md).
"""

import copy
import math

import numpy as np
import torch
import torch.nn.functional as F

from drl2.networks import Actor, AttnEncoder, Critic, Encoder, IdentityEncoder, KeypointEncoder
from drl2.utils import RunningNorm, soft_update


def make_encoder(cfg, obs_shape):
    if cfg["obs_type"] == "state":
        return IdentityEncoder(obs_shape)
    # The encoder sees image_size x image_size (CURL renders 100 and crops to 84 first).
    shape = (obs_shape[0], cfg["image_size"], cfg["image_size"])
    args = (shape, cfg["feature_dim"], cfg["num_conv_layers"], cfg["num_filters"], cfg["conv_grad"], cfg["conv_init"])
    if cfg.get("encoder_type", "conv") == "attn":   # Phase 10 extension (configs/drq_attn.yaml)
        return AttnEncoder(*args, attn_dim=cfg["attn_dim"], attn_heads=cfg["attn_heads"], patch=cfg["attn_patch"])
    if cfg.get("encoder_type", "conv") == "keypoint":   # configs/drq_kp.yaml, drq_kp_ssl.yaml, drq_kp_inv.yaml
        return KeypointEncoder(*args, num_keypoints=cfg["kp_num"], init_temp=cfg["kp_init_temp"],
                               delta_scale=cfg["kp_delta_scale"], use_cov=cfg.get("kp_cov", False))
    return Encoder(*args)


class SACAgent:
    # Metrics train.py averages into train.csv. Subclasses append their own (CURL: curl_loss, ...).
    metric_keys = ("critic_loss", "actor_loss", "alpha_loss", "alpha", "entropy", "q_mean")

    def __init__(self, obs_shape, action_shape, cfg, device):
        self.cfg, self.device = cfg, device
        self.discount = cfg["discount"]
        self.critic_tau, self.encoder_tau = cfg["critic_tau"], cfg["encoder_tau"]
        self.actor_update_freq = cfg["actor_update_freq"]
        self.critic_target_update_freq = cfg["critic_target_update_freq"]
        action_dim = action_shape[0]
        # State only, off by default (state_sac_norm.yaml): one set of statistics for all networks.
        self.obs_norm = None
        if cfg["normalize_obs"]:
            assert cfg["obs_type"] == "state", "normalize_obs is for state observations"
            self.obs_norm = RunningNorm(obs_shape, device)

        self.critic = self.build_critic(obs_shape, action_dim).to(device)
        # Target critic: a slowly moving copy used only to build the TD target y (stabilises learning).
        self.critic_target = copy.deepcopy(self.critic)
        self.critic_target.requires_grad_(False)

        self.actor = self.build_actor(obs_shape, action_dim).to(device)
        # Pixel methods: the actor uses the critic's conv weights (tied, SAC-AE sec. 6) but does
        # not train them (detach_encoder=True in the actor loss). No-op for state SAC.
        self.actor.encoder.copy_conv_weights_from(self.critic.encoder)

        # Learn log(alpha) rather than alpha: keeps alpha > 0 without constraints.
        self.log_alpha = torch.tensor(math.log(cfg["init_temperature"]), device=device, requires_grad=True)
        # Target entropy H_target = -|A| (SAC v2 sec. 5 heuristic).
        te = cfg["target_entropy"]
        self.target_entropy = -float(action_dim) if te == "auto" else float(te)

        # The actor's parameter list includes the tied conv weights, but they never receive actor
        # gradients (detached), so actor_opt never changes them; only critic_opt does.
        self.actor_opt = self.build_optimizer(self.actor.parameters())
        self.critic_opt = self.build_optimizer(self.critic.parameters())
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=cfg["alpha_lr"], betas=(cfg["alpha_beta1"], 0.999))
        self.train()

    # Hooks: drq_vsimba replaces the networks and the optimiser.
    def build_critic(self, obs_shape, action_dim):
        return Critic(make_encoder(self.cfg, obs_shape), action_dim, self.cfg["hidden_dim"])

    def build_actor(self, obs_shape, action_dim):
        return Actor(make_encoder(self.cfg, obs_shape), action_dim, self.cfg["hidden_dim"],
                     self.cfg["log_std_min"], self.cfg["log_std_max"])

    def build_optimizer(self, params):
        return torch.optim.Adam(params, lr=self.cfg["lr"])

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def train(self, training=True):
        self.actor.train(training)
        self.critic.train(training)

    # ------------------------------------------------------------------------------------------
    def preprocess(self, obs):
        """uint8 pixels -> float in [0, 1] (on the GPU, once per batch); state stays as is,
        unless normalize_obs is on. The buffer keeps raw states, so old samples use the newest statistics."""
        obs = torch.as_tensor(obs, device=self.device)
        obs = obs.float() / 255.0 if obs.dtype == torch.uint8 else obs.float()
        return obs if self.obs_norm is None else self.obs_norm.normalize(obs)

    def observe(self, obs):
        """Called by train.py once per training observation: updates the normalisation statistics."""
        if self.obs_norm is not None:
            self.obs_norm.update(obs)

    def act_obs(self, obs):
        """Hook for subclasses: transform a single observation before acting (CURL center-crops)."""
        return obs

    @torch.no_grad()
    def act(self, obs, sample):
        """One action for one observation. No augmentation here, ever (only the update augments).
        sample=True: a ~ pi(.|o) for exploration. sample=False: a = tanh(mu), deterministic eval."""
        o = self.act_obs(self.preprocess(obs).unsqueeze(0))
        mu, pi, _, _ = self.actor(o, compute_pi=sample)
        a = pi if sample else mu
        return a[0].cpu().numpy()

    # ------------------------------------------------------------------------------------------
    def critic_target_value(self, next_obs, reward, not_done):
        """TD target y (SAC v2 eq. 5-7 with clipped double-Q). No gradient flows through y."""
        with torch.no_grad():
            _, next_a, next_log_pi, _ = self.actor(next_obs)          # a' ~ pi(.|o'), fresh sample
            tq1, tq2 = self.critic_target(next_obs, next_a)           # target critic, not the online one
            # Soft value V(o') = min(Q'1, Q'2) - alpha * log pi(a'|o'). The min counters the
            # over-estimation that a max-seeking actor causes in a single Q (TD3, Fujimoto 2018).
            target_v = torch.min(tq1, tq2) - self.alpha.detach() * next_log_pi
            # not_done is 1 at the DMC time limit: keep bootstrapping (see drl2/envs.py docstring).
            return reward + not_done * self.discount * target_v

    def update_critic(self, obs, action, target_q):
        """Critic loss J_Q (SAC v2 eq. 5): MSE of both heads to the same target. Trains the encoder."""
        q1, q2 = self.critic(obs, action)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_opt.step()
        return {"critic_loss": critic_loss.detach(), "q_mean": q1.detach().mean()}

    def update_actor_and_alpha(self, obs):
        """Actor loss J_pi (SAC v2 eq. 12) and temperature loss J(alpha) (eq. 18)."""
        # detach_encoder=True: the actor's gradient must not reach the conv encoder (only the
        # critic trains it). The critic call also detaches its encoder for the same reason.
        _, pi, log_pi, log_std = self.actor(obs, detach_encoder=True)
        q1, q2 = self.critic(obs, pi, detach_encoder=True)
        actor_q = torch.min(q1, q2)
        # Maximise Q - alpha*log pi  <=>  minimise alpha*log pi - Q. Gradient reaches mu and std via
        # the reparameterised sample pi; the critic's own weights also get gradients here, but only
        # actor_opt steps, and critic_opt.zero_grad clears them before the next critic update.
        actor_loss = (self.alpha.detach() * log_pi - actor_q).mean()
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_opt.step()

        # Temperature (SAC v2 eq. 18, written in log alpha as in the reference code):
        # gradient wrt log alpha is -(log pi + H_target) = entropy - H_target, so gradient descent
        # raises alpha when the entropy (-log pi) is below the target and lowers it when above.
        # log_pi is detached: this loss only moves alpha.
        alpha_loss = -(self.log_alpha * (log_pi + self.target_entropy).detach()).mean()
        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_opt.step()
        return {"actor_loss": actor_loss.detach(), "alpha_loss": alpha_loss.detach(),
                "alpha": self.alpha.detach(), "entropy": -log_pi.detach().mean()}

    def update_critic_target(self):
        """Polyak-average the target critic: heads with critic_tau, encoder with encoder_tau
        (the encoder moves faster; values from base.yaml, sources verified in Phase 3)."""
        soft_update(self.critic.Q1, self.critic_target.Q1, self.critic_tau)
        soft_update(self.critic.Q2, self.critic_target.Q2, self.critic_tau)
        soft_update(self.critic.encoder, self.critic_target.encoder, self.encoder_tau)

    def update(self, batch, step):
        """One gradient step on a batch. Returns detached tensors (no GPU sync; the caller calls
        .item() only when logging, so the CPU can prepare the next batch while the GPU works)."""
        obs = self.preprocess(batch["obs"])
        next_obs = self.preprocess(batch["next_obs"])
        action, reward, not_done = batch["action"], batch["reward"], batch["not_done"]

        target_q = self.critic_target_value(next_obs, reward, not_done)
        metrics = self.update_critic(obs, action, target_q)
        if step % self.actor_update_freq == 0:
            metrics.update(self.update_actor_and_alpha(obs))
        if step % self.critic_target_update_freq == 0:
            self.update_critic_target()
        return metrics

    # ------------------------------------------------------------------------------------------
    def state_dict(self):
        sd = {"actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
              "critic_target": self.critic_target.state_dict(), "log_alpha": self.log_alpha.detach().cpu()}
        if self.obs_norm is not None:  # the policy is useless without its input statistics
            sd["obs_norm"] = self.obs_norm.state_dict()
        return sd

    def load_state_dict(self, sd):
        self.actor.load_state_dict(sd["actor"])
        self.critic.load_state_dict(sd["critic"])
        self.critic_target.load_state_dict(sd["critic_target"])
        with torch.no_grad():
            self.log_alpha.copy_(sd["log_alpha"])
        if self.obs_norm is not None:
            self.obs_norm.load_state_dict(sd["obs_norm"])

    def save(self, path):
        torch.save(self.state_dict(), path)

    def load(self, path):
        self.load_state_dict(torch.load(path, map_location=self.device))


def make_agent(cfg, obs_shape, action_shape, device):
    """Pick the agent class for cfg['method']. More methods are added phase by phase."""
    if cfg["method"] in ("state_sac", "state_sac_norm", "pixel_sac"):
        return SACAgent(obs_shape, action_shape, cfg, device)
    if cfg["method"] in ("drq", "drq_km1", "drq_attn", "drq_cutout"):
        from drl2.drq import DrQAgent  # local import: drq.py imports this module
        return DrQAgent(obs_shape, action_shape, cfg, device)
    if cfg["method"] in ("drq_kp", "drq_kp_ssl", "drq_kp_inv", "drq_kp_inv_cov"):
        from drl2.drq_kp import DrQKeypointAgent
        return DrQKeypointAgent(obs_shape, action_shape, cfg, device)
    if cfg["method"] == "drq_mlr":
        from drl2.drq_mlr import DrQMLRAgent
        return DrQMLRAgent(obs_shape, action_shape, cfg, device)
    if cfg["method"] == "drq_vsimba":
        from drl2.drq_vsimba import DrQVSimbaAgent
        return DrQVSimbaAgent(obs_shape, action_shape, cfg, device)
    if cfg["method"] == "curl":
        from drl2.curl import CURLAgent
        return CURLAgent(obs_shape, action_shape, cfg, device)
    if cfg["method"] == "sac_ae":
        from drl2.sac_ae import SACAEAgent
        return SACAEAgent(obs_shape, action_shape, cfg, device)
    raise NotImplementedError(f"method {cfg['method']!r} not implemented yet")
