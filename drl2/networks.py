"""Networks: MLP, encoders, actor (tanh-squashed Gaussian policy), twin-Q critic.

Encoder (pixels): 4 conv layers (3x3, 32 filters, stride 2 then 1, ReLU) -> Linear -> LayerNorm
-> tanh, 50-dim feature [SAC-AE B.2, DrQ B.2, CURL T3]. IdentityEncoder (state): no-op.

Notation (SAC v2 = Haarnoja et al. 2018b, arXiv:1812.05905):
  o observation, h = encoder(o) feature, a action, pi(a|o) policy, Q(o, a) soft Q-function.

Written by AI agent (see docs/PROVENANCE.md).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from drl2.fastconv import make_conv


def weight_init(m):
    """Orthogonal init for Linear layers, zero bias (as in SAC-AE / DrQ code bases)."""
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight.data)
        if m.bias is not None:
            m.bias.data.fill_(0.0)


def mlp(in_dim, hidden_dim, out_dim, depth=2):
    """`depth` hidden layers of `hidden_dim` units with ReLU, then a linear output layer."""
    layers, d = [], in_dim
    for _ in range(depth):
        layers += [nn.Linear(d, hidden_dim), nn.ReLU(inplace=True)]
        d = hidden_dim
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


def conv_init_(conv, kind="delta_orthogonal"):
    """Delta-orthogonal init [SAC-AE B.4; Xiao et al. 2018]: all kernel taps zero except the centre,
    which is an orthogonal matrix (scaled for ReLU). At init each conv then acts like an orthogonal
    1x1 map, which keeps signal magnitudes stable through the stack. 'orthogonal' = DrQ B.2."""
    if kind == "orthogonal":
        nn.init.orthogonal_(conv.weight.data)
    elif kind == "delta_orthogonal":
        conv.weight.data.fill_(0.0)
        mid = conv.weight.size(2) // 2
        nn.init.orthogonal_(conv.weight.data[:, :, mid, mid], gain=nn.init.calculate_gain("relu"))
    else:
        raise ValueError(f"unknown conv_init {kind!r}")
    conv.bias.data.fill_(0.0)


class Encoder(nn.Module):
    """Pixel encoder. Input: float images in [0, 1], shape (B, 3*frame_stack, H, W); the agent
    divides by 255 once, on the GPU. Output: (B, feature_dim) in (-1, 1)."""

    def __init__(self, obs_shape, feature_dim=50, num_layers=4, num_filters=32,
                 conv_grad="native", conv_init="delta_orthogonal"):
        super().__init__()
        c = obs_shape[0]
        self.feature_dim = feature_dim
        # First conv halves the resolution (stride 2), the rest keep it (stride 1, no padding).
        self.convs = nn.ModuleList(
            [make_conv(conv_grad, c, num_filters, 3, stride=2)]
            + [make_conv(conv_grad, num_filters, num_filters, 3, stride=1) for _ in range(num_layers - 1)])
        with torch.no_grad():  # flattened conv output size, e.g. 32 * 35 * 35 for 84x84 input
            n_flat = self.forward_conv(torch.zeros(1, *obs_shape)).shape[1]
        self.fc = nn.Linear(n_flat, feature_dim)
        self.ln = nn.LayerNorm(feature_dim)
        for conv in self.convs:
            conv_init_(conv, conv_init)
        weight_init(self.fc)

    def forward_conv(self, obs):
        h = obs
        for conv in self.convs:
            h = F.relu(conv(h))
        return h.flatten(1)

    def forward(self, obs, detach=False):
        h = self.forward_conv(obs)
        if detach:
            # Stop gradients at the conv output: the actor still trains its own fc + LayerNorm,
            # but not the shared conv layers [SAC-AE B.2, DrQ B.2].
            h = h.detach()
        # LayerNorm then tanh: bounded, normalised 50-dim feature [SAC-AE B.2].
        return torch.tanh(self.ln(self.fc(h)))

    def copy_conv_weights_from(self, source):
        """Tie conv weights: make this encoder use the SAME Parameter objects as `source`, so any
        update to the critic's convs is seen by the actor at once [SAC-AE B.2, DrQ B.2]."""
        for mine, theirs in zip(self.convs, source.convs):
            mine.weight = theirs.weight
            mine.bias = theirs.bias


class IdentityEncoder(nn.Module):
    """State SAC: the 'feature' is the state vector itself. No parameters.
    Same interface as the pixel Encoder so SACAgent does not care which one it has."""

    def __init__(self, obs_shape):
        super().__init__()
        assert len(obs_shape) == 1, f"state obs must be a vector, got shape {obs_shape}"
        self.feature_dim = obs_shape[0]

    def forward(self, obs, detach=False):
        return obs

    def copy_conv_weights_from(self, other):
        pass  # nothing to tie


class Actor(nn.Module):
    """Tanh-squashed diagonal Gaussian policy.

    u ~ N(mu(h), std(h)^2), a = tanh(u), so actions lie in (-1, 1) as DMC needs.
    """

    def __init__(self, encoder, action_dim, hidden_dim, log_std_min, log_std_max):
        super().__init__()
        self.encoder = encoder
        self.log_std_min, self.log_std_max = log_std_min, log_std_max
        self.trunk = mlp(encoder.feature_dim, hidden_dim, 2 * action_dim)  # outputs [mu, log_std]
        self.trunk.apply(weight_init)  # the encoder initialises itself

    def forward(self, obs, compute_pi=True, detach_encoder=False):
        """Returns (mu, pi, log_pi, log_std); mu and pi are already tanh-squashed.

        detach_encoder=True: the actor loss must not train the encoder (only the critic does);
        SAC-AE sec. 6 / DrQ follow this.
        """
        h = self.encoder(obs, detach=detach_encoder)
        mu, log_std = self.trunk(h).chunk(2, dim=-1)

        # Squash log_std smoothly into [log_std_min, log_std_max] (SAC-AE / DrQ code):
        # tanh -> (-1, 1) -> rescale. Avoids std collapsing to 0 or exploding.
        log_std = torch.tanh(log_std)
        log_std = self.log_std_min + 0.5 * (self.log_std_max - self.log_std_min) * (log_std + 1)

        if compute_pi:
            std = log_std.exp()
            noise = torch.randn_like(mu)
            # Reparameterisation trick (SAC v2 eq. 11): u = mu + std * eps, eps ~ N(0, I).
            # The sample is a differentiable function of the network outputs, so the actor loss
            # can be backpropagated through the sampled action into mu and std.
            u = mu + noise * std
            # log N(u; mu, std) per dimension = -eps^2/2 - log std - log(2 pi)/2, summed over dims.
            log_pi = (-0.5 * noise.pow(2) - log_std).sum(-1, keepdim=True) - 0.5 * math.log(2 * math.pi) * u.size(-1)
        else:
            u, log_pi = None, None

        mu = torch.tanh(mu)
        if compute_pi:
            pi = torch.tanh(u)
            # Change of variables for a = tanh(u) (SAC v1 appendix C, eq. 21):
            # log pi(a|o) = log N(u) - sum_i log(1 - tanh(u_i)^2).  1e-6 keeps log away from 0.
            log_pi = log_pi - torch.log(torch.relu(1 - pi.pow(2)) + 1e-6).sum(-1, keepdim=True)
        else:
            pi = None
        return mu, pi, log_pi, log_std


class Critic(nn.Module):
    """Twin soft Q-functions Q1, Q2 on a shared encoder (SAC v2 sec. 5, clipped double-Q from TD3)."""

    def __init__(self, encoder, action_dim, hidden_dim):
        super().__init__()
        self.encoder = encoder
        self.Q1 = mlp(encoder.feature_dim + action_dim, hidden_dim, 1)
        self.Q2 = mlp(encoder.feature_dim + action_dim, hidden_dim, 1)
        self.Q1.apply(weight_init)
        self.Q2.apply(weight_init)

    def forward(self, obs, action, detach_encoder=False):
        h = self.encoder(obs, detach=detach_encoder)
        ha = torch.cat([h, action], dim=-1)
        return self.Q1(ha), self.Q2(ha)
