"""SAC-AE: SAC plus a deterministic autoencoder on the critic's encoder (Yarats et al. 2019,
arXiv:1910.01741).

The critic's encoder f maps an observation o to z = f(o) (50-dim, LayerNorm + tanh). A decoder g
maps z back to an image. Besides the SAC losses, every update also minimises (sec. 6, eq. 6):

    L_AE = || g(f(o)) - target(o) ||^2  +  lambda_z * ||z||^2 / 2          (+ lambda_theta ||theta_g||^2)
           reconstruction                 latent penalty (RAE, Ghosh 2019)   decoder weight decay (Adam)

Why it helps: the TD loss alone is a weak, noisy training signal for a conv encoder (the reason
pixel SAC stalls). Reconstruction gives the encoder a dense, stable signal: z must contain enough
information to redraw the whole image, so it learns positions and shapes from every sample.
Why the latent penalty: a deterministic autoencoder can make z arbitrarily large and spread out;
penalising ||z||^2 keeps the latent space compact and smooth (regularised AE, as an alternative to
the noise of a VAE, which SAC-AE found unstable with SAC; sec. 5).

Gradient routing (sec. 6): L_AE updates the decoder and the critic's encoder (convs + fc + LN).
The actor still never trains the encoder; it shares the conv weights.

Reconstruction target (App. B.6): the observation reduced to 5 bits per channel, as in Glow
(Kingma & Dhariwal 2018): x5 = floor(x8 / 8), target = x5 / 32 + U(0, 1/32) - 0.5 (in [-0.5, 0.5]).
The uniform "dequantisation" noise follows Glow; SAC-AE's appendix names only the 5-bit reduction
(decision recorded in configs/sac_ae.yaml). The encoder input is still the full 8-bit image / 255.

Decoder (App. B.2, mirror of the encoder): fc 50 -> 32*35*35, ReLU, three 3x3 stride-1 transposed
convs with ReLU (35 -> 37 -> 39 -> 41), then a 3x3 stride-2 transposed conv with output padding 1
(41 -> 84) to 3*frame_stack channels, no activation.

Written by AI agent (see docs/PROVENANCE.md).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from drl2.networks import conv_init_, weight_init
from drl2.sac import SACAgent


class Decoder(nn.Module):
    def __init__(self, obs_shape, feature_dim=50, num_layers=4, num_filters=32, conv_out=35):
        super().__init__()
        self.num_filters, self.conv_out = num_filters, conv_out
        self.fc = nn.Linear(feature_dim, num_filters * conv_out * conv_out)
        self.deconvs = nn.ModuleList(
            [nn.ConvTranspose2d(num_filters, num_filters, 3, stride=1) for _ in range(num_layers - 1)]
            + [nn.ConvTranspose2d(num_filters, obs_shape[0], 3, stride=2, output_padding=1)])
        weight_init(self.fc)
        for d in self.deconvs:
            conv_init_(d, "delta_orthogonal")

    def forward(self, z):
        h = F.relu(self.fc(z)).view(-1, self.num_filters, self.conv_out, self.conv_out)
        for d in self.deconvs[:-1]:
            h = F.relu(d(h))
        return self.deconvs[-1](h)


def ae_target(obs_u8, bits=5):
    """uint8 image -> 5-bit, dequantised, centred reconstruction target in [-0.5, 0.5]."""
    bins = 2 ** bits
    x = torch.floor(obs_u8.float() / 2 ** (8 - bits))          # 0 .. 31
    x = x / bins + torch.rand_like(x) / bins                     # uniform noise inside each bin
    return x - 0.5


class SACAEAgent(SACAgent):
    metric_keys = SACAgent.metric_keys + ("rec_loss", "latent_loss")

    def __init__(self, obs_shape, action_shape, cfg, device):
        super().__init__(obs_shape, action_shape, cfg, device)
        enc = self.critic.encoder
        conv_out = int(round((enc.fc.in_features / cfg["num_filters"]) ** 0.5))
        self.decoder = Decoder(obs_shape, cfg["feature_dim"], cfg["num_conv_layers"], cfg["num_filters"],
                               conv_out).to(device)
        self.latent_lambda = cfg["decoder_latent_lambda"]
        self.decoder_update_freq = cfg["decoder_update_freq"]
        # Two optimisers, as in SAC-AE: the critic's encoder gets a second Adam for L_AE, and the
        # decoder has its own with weight decay lambda_theta.
        self.encoder_opt = torch.optim.Adam(enc.parameters(), lr=cfg["decoder_lr"])
        self.decoder_opt = torch.optim.Adam(self.decoder.parameters(), lr=cfg["decoder_lr"],
                                            weight_decay=cfg["decoder_weight_decay"])

    def update_decoder(self, obs, obs_u8):
        z = self.critic.encoder(obs)
        rec = self.decoder(z)
        rec_loss = F.mse_loss(rec, ae_target(obs_u8))
        latent_loss = (0.5 * z.pow(2).sum(1)).mean()
        loss = rec_loss + self.latent_lambda * latent_loss
        self.encoder_opt.zero_grad(set_to_none=True)
        self.decoder_opt.zero_grad(set_to_none=True)
        loss.backward()
        self.encoder_opt.step()
        self.decoder_opt.step()
        # clone: mse_loss returns its scalar in a buffer as large as the image batch (32.5 MB), and the
        # training loop keeps every metric until the next log line: 17 GB on walker (DIARY 2026-12-20).
        return {"rec_loss": rec_loss.detach().clone(), "latent_loss": latent_loss.detach()}

    def update(self, batch, step):
        metrics = super().update(batch, step)
        if step % self.decoder_update_freq == 0:
            obs_u8 = torch.as_tensor(batch["obs"], device=self.device)
            metrics.update(self.update_decoder(self.preprocess(obs_u8), obs_u8))
        return metrics

    @torch.no_grad()
    def reconstruct(self, obs_u8):
        """Decoder output mapped back to [0, 1] images (for analysis/agent_view.py)."""
        obs_u8 = torch.as_tensor(obs_u8, device=self.device)
        rec = self.decoder(self.critic.encoder(self.preprocess(obs_u8)))
        return (rec + 0.5).clamp(0, 1)

    def state_dict(self):
        return {**super().state_dict(), "decoder": self.decoder.state_dict()}

    def load_state_dict(self, sd):
        super().load_state_dict(sd)
        self.decoder.load_state_dict(sd["decoder"])
