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
        self.build_trunk_extra(obs_shape, num_filters, conv_grad)  # hook: AttnEncoder adds attention
        with torch.no_grad():  # flattened conv output size, e.g. 32 * 35 * 35 for 84x84 input
            n_flat = self.forward_conv(torch.zeros(1, *obs_shape)).shape[1]
        self.fc = nn.Linear(n_flat, feature_dim)
        self.ln = nn.LayerNorm(feature_dim)
        for conv in self.convs:
            conv_init_(conv, conv_init)
        weight_init(self.fc)

    def build_trunk_extra(self, obs_shape, num_filters, conv_grad):
        """Subclass hook, called before the fc size is measured. The plain encoder adds nothing."""

    def conv_features(self, obs):
        """Conv stack output as a (B, C, H, W) map."""
        h = obs
        for conv in self.convs:
            h = F.relu(conv(h))
        return h

    def forward_conv(self, obs):
        """Everything before the fc layer, flattened. This is the shared part between actor and
        critic, and where the actor's gradient is stopped."""
        return self.conv_features(obs).flatten(1)

    def forward(self, obs, detach=False):
        h = self.forward_conv(obs)
        if detach:
            # Stop gradients at the conv output: the actor still trains its own fc + LayerNorm,
            # but not the shared conv layers [SAC-AE B.2, DrQ B.2].
            h = h.detach()
        return self.head(h)

    def head(self, h):
        """fc, LayerNorm, then tanh: bounded, normalised 50-dim feature [SAC-AE B.2]."""
        return torch.tanh(self.ln(self.fc(h)))

    def copy_conv_weights_from(self, source):
        """Tie conv weights: make this encoder use the SAME Parameter objects as `source`, so any
        update to the critic's convs is seen by the actor at once [SAC-AE B.2, DrQ B.2]."""
        for mine, theirs in zip(self.convs, source.convs):
            mine.weight = theirs.weight
            mine.bias = theirs.bias


class AttnEncoder(Encoder):
    """Encoder with one transformer-style self-attention block between the conv stack and the fc
    layer (Phase 10 extension; relational / self-attention over conv features as in Zambaldi et al.
    2019, "Deep reinforcement learning with relational inductive biases", and Vaswani et al. 2017).

    conv stack (B, 32, 35, 35)
      -> patch embedding: 3x3 conv, stride 3 -> (B, d, 11, 11) = 121 tokens of size d (default 64)
      -> + learned positional embedding (attention itself is permutation-invariant, so without it
           the block would not know where a token is)
      -> x = x + MHSA(LN(x))            every token attends to every other token (4 heads)
      -> x = x + MLP(LN(x))             per-token 2-layer MLP (d -> 2d -> d)
      -> flatten (121*d) -> fc -> LayerNorm -> tanh (unchanged)

    Why it might help: a conv only sees a local neighbourhood; the fc layer sees everything but has
    to learn every spatial relation from scratch with ~400k weights per feature. Self-attention
    lets e.g. the pole tip token look up the cart token directly, with weights that depend on the
    image content, and the attention map shows where the encoder looks.

    The whole trunk (convs, patch embedding, positional embedding, attention block) is shared
    between actor and critic and trained only by the critic, like the convs of the plain encoder.
    """

    def __init__(self, obs_shape, feature_dim=50, num_layers=4, num_filters=32, conv_grad="native",
                 conv_init="delta_orthogonal", attn_dim=64, attn_heads=4, patch=3):
        self.attn_dim, self.attn_heads, self.patch = attn_dim, attn_heads, patch
        self.keep_attn = False      # set True to store the last attention weights (visualisation)
        self.last_attn = None
        super().__init__(obs_shape, feature_dim, num_layers, num_filters, conv_grad, conv_init)
        nn.init.orthogonal_(self.patch_embed.weight.data)
        self.patch_embed.bias.data.fill_(0.0)
        self.mlp.apply(weight_init)

    def build_trunk_extra(self, obs_shape, num_filters, conv_grad):
        d = self.attn_dim
        with torch.no_grad():
            side = self.conv_features(torch.zeros(1, *obs_shape)).shape[-1]
        self.grid = (side - self.patch) // self.patch + 1                  # 35 -> 11
        self.patch_embed = make_conv(conv_grad, num_filters, d, self.patch, stride=self.patch)
        self.pos = nn.Parameter(torch.randn(1, self.grid * self.grid, d) * 0.02)
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, self.attn_heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(inplace=True), nn.Linear(2 * d, d))

    def forward_conv(self, obs):
        x = self.patch_embed(self.conv_features(obs))                       # (B, d, g, g)
        x = x.flatten(2).transpose(1, 2) + self.pos                         # (B, g*g, d) tokens
        q = self.ln1(x)
        a, w = self.attn(q, q, q, need_weights=self.keep_attn, average_attn_weights=True)
        if self.keep_attn:
            self.last_attn = w.detach()                                     # (B, g*g, g*g), head-mean
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x.flatten(1)

    def copy_conv_weights_from(self, source):
        """Tie the whole pre-fc trunk to `source` (same module / Parameter objects)."""
        super().copy_conv_weights_from(source)
        self.patch_embed = source.patch_embed
        self.pos = source.pos
        self.ln1, self.ln2, self.attn, self.mlp = source.ln1, source.ln2, source.attn, source.mlp


class KeypointEncoder(Encoder):
    """Encoder that reduces each frame to K keypoints: where, how it moved, what it looks like
    (Phase 10 extension, the students' idea). Spatial softmax as in Finn et al. 2016 ("Deep spatial
    autoencoders for visuomotor learning"); position differences between frames as motion input.

    Each of the 3 stacked frames I^tau goes through the SAME conv stack (3 input channels, not 9):
      F^tau = convs(I^tau)                                   (C, 35, 35)
      A_k   = sum_c W_kc F_c                                 K heatmaps (a 1x1 conv)
      A_k   <- (A_k - mean) / std                            over the positions of each heatmap
      p_k(i,j) = exp(A_k(i,j) / T_k) / sum exp(A_k / T_k)    softmax over the 35x35 positions
      mu_k  = sum_ij p_k(i,j) (x_j, y_i)                     expected position, x and y in [-1, 1]
      d_k^tau = mu_k^tau - mu_k^(tau-1)                      motion between frames
      phi_k = sum_ij p_k(i,j) F^t(i,j)                       features at the keypoint, newest frame
    h = [mu^t, s * d^t, s * d^(t-1), phi^t]  (6K + KC numbers) -> fc -> LayerNorm -> tanh (50-dim).

    mu is a smooth function of the conv weights (d mu / d A(i) = p(i) (x(i) - mu) / T), so the
    critic loss can move the keypoints by ordinary backprop; a hard argmax could not.
    s (delta_scale) only brings d, a few hundredths per step, to the size of the other inputs.
    T_k is learned (as log T_k). The trunk is tied between actor and critic, trained by the critic.

    use_cov (configs/drq_kp_inv_cov.yaml) also gives the spread of each heatmap, its covariance
      c_k = [var_x, var_y, cov_xy],   e.g. var_x = sum_ij p_k(i,j) (x_j - mu_kx)^2
    as c^t, s * (c^t - c^(t-1)), s * (c^(t-1) - c^(t-2)) at the end of h (9K more numbers). One peak in
    the middle and two peaks around it have the same mu but not the same c. An input, not a penalty.
    Adopted from Monkey-Net (Siarohin et al. 2019, eq. 1) and B-KinD (Sun et al. 2022, sec. 3.3).
    """

    def __init__(self, obs_shape, feature_dim=50, num_layers=4, num_filters=32, conv_grad="native",
                 conv_init="delta_orthogonal", num_keypoints=16, init_temp=0.3, delta_scale=10.0,
                 use_cov=False):
        self.K, self.init_temp, self.delta_scale = num_keypoints, init_temp, delta_scale
        self.use_cov = use_cov
        self.n_frames = obs_shape[0] // 3
        assert self.n_frames == 3 and obs_shape[0] == 9, "needs 3 stacked RGB frames"
        self.num_filters = num_filters
        super().__init__(obs_shape, feature_dim, num_layers, num_filters, conv_grad, conv_init)

    def build_trunk_extra(self, obs_shape, num_filters, conv_grad):
        # The convs see one RGB frame, so replace the 9-channel first conv of the base class.
        self.convs[0] = make_conv(conv_grad, 3, num_filters, 3, stride=2)
        with torch.no_grad():
            h, w = self.conv_features(torch.zeros(1, 3, *obs_shape[1:])).shape[-2:]
        self.heat = nn.Parameter(nn.init.orthogonal_(torch.empty(self.K, num_filters)))     # W_kc
        self.log_temp = nn.Parameter(torch.full((self.K, 1), math.log(self.init_temp)))     # log T_k
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
        self.register_buffer("grid", torch.stack([xs.flatten(), ys.flatten()], -1), persistent=False)  # (N, 2)

    def keypoints(self, obs):
        """obs (B, 3n, H, W), n frames -> mu (B, n, K, 2) oldest frame first, p (B, n, K, N), F (B, n, N, C).
        n = 3 for an observation; drq_kp_inv passes 4 (observation + next frame)."""
        b, n = obs.shape[0], obs.shape[1] // 3
        f = self.conv_features(obs.reshape(b * n, 3, *obs.shape[2:]))
        f = f.flatten(2).transpose(1, 2)                                        # (3B, N, C)
        # bmm, not f @ heat.t(): torch turns the latter into ONE product with 3B*N > 10^6 rows, and on
        # machine A (ROCm 7.2.1) that leaves part of the output unwritten, i.e. garbage or NaN
        # (DIARY 2026-12-20; test_gpu_output_is_fully_written).
        a = torch.bmm(f, self.heat.t().expand(f.shape[0], -1, -1)).transpose(1, 2)   # (3B, K, N)
        # Standardise each heatmap: raw values differ by only ~0.01 at init, so the softmax would be
        # almost uniform and every keypoint would sit at the image centre.
        a = (a - a.mean(-1, keepdim=True)) / (a.var(-1, keepdim=True) + 1e-8).sqrt()
        p = torch.softmax(a / self.log_temp.exp(), dim=-1)
        mu = p @ self.grid                                                      # (3B, K, 2)
        split = lambda x: x.reshape(b, n, *x.shape[1:])
        return split(mu), split(p), split(f)

    def forward_conv(self, obs):
        return self.vector(*self.keypoints(obs))

    def vector(self, mu, p, f):
        """h of one observation from the keypoints() output of its 3 frames."""
        d = (mu[:, 1:] - mu[:, :-1]) * self.delta_scale                         # d^(t-1), d^t
        phi = p[:, -1] @ f[:, -1]                                               # (B, K, C)
        h = [mu[:, -1].flatten(1), d.flatten(1), phi.flatten(1)]
        if self.use_cov:
            c = self.covariance(mu, p)
            h += [c[:, -1].flatten(1), ((c[:, 1:] - c[:, :-1]) * self.delta_scale).flatten(1)]
        return torch.cat(h, dim=1)

    def covariance(self, mu, p):
        """(B, n, K, 3): var_x, var_y, cov_xy of each softmax map, as E[x^2] - E[x]^2 etc."""
        gx, gy = self.grid.unbind(-1)
        second = p @ torch.stack([gx * gx, gy * gy, gx * gy], -1)               # (B, n, K, 3)
        mx, my = mu.unbind(-1)
        return second - torch.stack([mx * mx, my * my, mx * my], -1)

    @torch.no_grad()
    def spread(self, obs):
        """Mean standard deviation of p_k around mu_k (image half-width = 1). Diagnostic: about 0.82
        means a uniform map (the 'keypoint' looks at nothing), near 0 a sharp point."""
        mu, p, _ = self.keypoints(obs)
        var = p[:, -1] @ self.grid.pow(2).sum(-1, keepdim=True) - mu[:, -1].pow(2).sum(-1, keepdim=True)
        return var.clamp_min(0).sqrt().mean()

    def copy_conv_weights_from(self, source):
        """Tie the whole pre-fc trunk to `source` (same Parameter objects)."""
        super().copy_conv_weights_from(source)
        self.heat, self.log_temp = source.heat, source.log_temp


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
