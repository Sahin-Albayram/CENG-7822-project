"""DrQ with the network of V-Simba (Kim et al., RLJ 2026, arXiv:2608.07870), and nothing else of it.

Question: does the network matter? Shift, K = M = 2, critic loss, learning rate, batch size and target networks
are DrQ's (configs/drq.yaml). Changed: the layers (paper sec. 4.3, fig. 3) and weight decay, which the paper pairs
with LayerNorm: LayerNorm makes a layer blind to the size of the weights before it, so growing weights only shrink
their gradient (eq. 3-4). NOT taken over: 101-value critic, reward scaling, 3-step targets, single-Q targets,
lr 1e-4, batch 256, bilinear shift, no target encoder.

Encoder (shared by actor and critic, trained by the critic loss only):
  x = o/255 - 0.5                          9 x 84 x 84
  LN - conv 3x3 stride 2 - LN - maxpool   32 x 21 x 21
  2 blocks: x + MLP(LN(conv 3x3 (x))) - maxpool - LN     32 x 10 x 10, 32 x 5 x 5     (MLP = two 1x1 convs, 32-128-32)
  flatten                                  800 numbers (plain encoder: 39,200, then a 1.96 M fc layer)
Actor:  linear + LN (128) - 1 block z + MLP(LN(z)) - LN - linear            (MLP 128-512-128)
Critic: action - [a, 3]/|[a, 3]| - linear + LN (128); with the 800 features - linear + LN (512) - 2 blocks
        (MLP 512-2048-512) - LN - linear -> one Q-value. Two such heads.
LN of an image normalises the channels of each pixel on its own. All weights orthogonal, gain 1.
Details the paper leaves open (padding, LN axis, init, action input) follow the authors' public code; not copied.

Written by AI agent (see docs/PROVENANCE.md).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from drl2.drq import DrQAgent
from drl2.fastconv import make_conv
from drl2.networks import Actor, Critic, weight_init


def layer_norm(d):
    return nn.LayerNorm(d, eps=1e-6)


class PixelNorm(nn.LayerNorm):
    """LayerNorm over the channels of each pixel of a (B, C, H, W) image. Same maths as nn.LayerNorm on the last axis
    of (B, H, W, C), written out: machine A needs 76 ms for that on 1024 images with 9 channels, this takes 7 ms."""

    def __init__(self, c):
        super().__init__(c, eps=1e-6)

    def forward(self, x):
        var, mean = torch.var_mean(x, dim=1, unbiased=False, keepdim=True)
        return (x - mean) * (var + self.eps).rsqrt() * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)


class PixelLinear(nn.Linear):
    """The same linear layer on every pixel (a 1x1 conv) of (B, C, N). As batched matmul: the pair of layers in a block
    takes 9 ms on machine A, against 40 ms for nn.Linear and 45 ms for nn.Conv2d."""

    def forward(self, x):
        return torch.bmm(self.weight.expand(x.shape[0], -1, -1), x) + self.bias.view(1, -1, 1)


class ResidualMLP(nn.Module):
    """x + W2 relu(W1 LN(x)), 4x wider inside."""

    def __init__(self, d):
        super().__init__()
        self.ln = layer_norm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.ReLU(inplace=True), nn.Linear(4 * d, d))

    def forward(self, x):
        return x + self.mlp(self.ln(x))


class ConvBlock(nn.Module):
    """x + W2 relu(W1 LN(conv(x))), then maxpool and LN. (B, C, H, W) -> (B, C, H//2, W//2)."""

    def __init__(self, c, conv_grad):
        super().__init__()
        self.conv = make_conv(conv_grad, c, c, 3, stride=1, padding=1)
        self.ln, self.ln_out = PixelNorm(c), PixelNorm(c)
        self.mlp = nn.Sequential(PixelLinear(c, 4 * c), nn.ReLU(inplace=True), PixelLinear(4 * c, c))

    def forward(self, x):
        h = self.mlp(self.ln(self.conv(x)).flatten(2)).view_as(x)
        return self.ln_out(F.max_pool2d(x + h, 2))


class VSimbaEncoder(nn.Module):
    """float images in [0, 1], (B, 9, 84, 84) -> (B, 800)."""

    def __init__(self, obs_shape, channels=32, blocks=2, conv_grad="native"):
        super().__init__()
        self.ln_in, self.ln_stem = PixelNorm(obs_shape[0]), PixelNorm(channels)
        self.stem = make_conv(conv_grad, obs_shape[0], channels, 3, stride=2, padding=1)
        self.blocks = nn.Sequential(*[ConvBlock(channels, conv_grad) for _ in range(blocks)])
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.orthogonal_(m.weight)
                nn.init.zeros_(m.bias)
        with torch.no_grad():
            self.feature_dim = self.forward(torch.zeros(1, *obs_shape)).shape[1]

    def forward(self, obs, detach=False):
        x = self.ln_stem(self.stem(self.ln_in(obs - 0.5)))
        h = self.blocks(F.max_pool2d(x, 2)).flatten(1)
        return h.detach() if detach else h

    def copy_conv_weights_from(self, source):
        """Tie the whole encoder: the same modules, so the same Parameter objects."""
        self.ln_in, self.ln_stem, self.stem, self.blocks = source.ln_in, source.ln_stem, source.stem, source.blocks


def trunk(d_in, d, blocks, d_out):
    net = nn.Sequential(nn.Linear(d_in, d), layer_norm(d), *[ResidualMLP(d) for _ in range(blocks)],
                        layer_norm(d), nn.Linear(d, d_out))
    return net.apply(weight_init)


class QHead(nn.Module):
    """Q(h, a) from the concatenation [h, a] that Critic.forward builds."""

    def __init__(self, feature_dim, action_dim, d, blocks, d_action):
        super().__init__()
        self.action_dim = action_dim
        self.embed_action = nn.Sequential(nn.Linear(action_dim + 1, d_action), layer_norm(d_action)).apply(weight_init)
        self.trunk = trunk(feature_dim + d_action, d, blocks, 1)

    def forward(self, ha):
        h, a = ha[:, :-self.action_dim], ha[:, -self.action_dim:]
        a = F.normalize(torch.cat([a, torch.full_like(a[:, :1], 3.0)], dim=-1), dim=-1)  # the constant keeps the size of a
        return self.trunk(torch.cat([h, self.embed_action(a)], dim=-1))


class DrQVSimbaAgent(DrQAgent):
    """Only the networks and the optimiser differ from DrQAgent; update() is inherited."""

    def _encoder(self, obs_shape):
        c = self.cfg
        return VSimbaEncoder(obs_shape, c["vs_channels"], c["vs_encoder_blocks"], c["conv_grad"])

    def build_critic(self, obs_shape, action_dim):
        c, critic = self.cfg, Critic.__new__(Critic)
        nn.Module.__init__(critic)                    # keep Critic.forward, replace its layers
        critic.encoder = self._encoder(obs_shape)
        head = lambda: QHead(critic.encoder.feature_dim, action_dim, c["vs_critic_dim"], c["vs_critic_blocks"], c["vs_action_dim"])
        critic.Q1, critic.Q2 = head(), head()
        return critic

    def build_actor(self, obs_shape, action_dim):
        c, actor = self.cfg, Actor.__new__(Actor)
        nn.Module.__init__(actor)                     # keep Actor.forward (tanh-Gaussian), replace its layers
        actor.encoder = self._encoder(obs_shape)
        actor.log_std_min, actor.log_std_max = c["log_std_min"], c["log_std_max"]
        actor.trunk = trunk(actor.encoder.feature_dim, c["vs_actor_dim"], c["vs_actor_blocks"], 2 * action_dim)
        return actor

    def build_optimizer(self, params):
        """AdamW: every step also shrinks each weight by lr * weight_decay, separate from the gradient."""
        return torch.optim.AdamW(params, lr=self.cfg["lr"], weight_decay=self.cfg["weight_decay"])
