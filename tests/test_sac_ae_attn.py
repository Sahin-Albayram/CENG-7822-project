"""Tests for drl2/sac_ae.py (Phase 8) and the AttnEncoder / DrQ variants (Phase 10).
Written by AI agent (see docs/PROVENANCE.md)."""

import torch

from drl2.config import load_config
from drl2.drq import DrQAgent
from drl2.networks import AttnEncoder
from drl2.sac import make_agent
from drl2.sac_ae import Decoder, SACAEAgent, ae_target

PIX, ACT = (9, 84, 84), (2,)
CPU = torch.device("cpu")


def cfg(method, **over):
    over = {"hidden_dim": 32, **over}
    return load_config(method, [f"{k}={v}" for k, v in over.items()])


def batch(n=4):
    u8 = lambda: torch.randint(0, 256, (n, *PIX), dtype=torch.uint8)
    return {"obs": u8(), "action": torch.rand(n, *ACT) * 2 - 1, "reward": torch.randn(n, 1),
            "next_obs": u8(), "not_done": torch.ones(n, 1)}


# ---------------------------------------------------------------------------------- SAC-AE
def test_decoder_output_shape():
    assert Decoder(PIX)(torch.zeros(2, 50)).shape == (2, *PIX)  # 35 -> 37 -> 39 -> 41 -> 84


def test_ae_target_is_5_bit_and_centred():
    x = torch.tensor([0, 7, 8, 255], dtype=torch.uint8)
    t = ae_target(x)
    assert t.min() >= -0.5 and t.max() <= 0.5
    # 0 and 7 fall in the same 5-bit bin [0, 1/32); 8 in the next; 255 in the last.
    assert (t[:2] + 0.5 < 1 / 32).all() and 1 / 32 <= t[2] + 0.5 < 2 / 32 and t[3] + 0.5 >= 31 / 32


def test_sac_ae_update_trains_encoder_and_decoder():
    a = make_agent(cfg("sac_ae"), PIX, ACT, CPU)
    assert isinstance(a, SACAEAgent) and a.cfg["batch_size"] == 128
    w_dec = a.decoder.fc.weight.detach().clone()
    m = a.update(batch(), step=1)
    assert not torch.equal(w_dec, a.decoder.fc.weight)
    assert torch.isfinite(m["rec_loss"]) and torch.isfinite(m["latent_loss"])


def test_metrics_do_not_hold_image_sized_buffers():
    """train.py keeps metrics for hundreds of updates; a scalar on an image-sized storage filled the GPU."""
    for method in ("sac_ae", "drq_kp_ssl"):
        m = make_agent(cfg(method), PIX, ACT, CPU).update(batch(), step=0)
        assert {k: v.untyped_storage().nbytes() for k, v in m.items() if v.untyped_storage().nbytes() > 1024} == {}


def test_sac_ae_reconstruction_improves_on_fixed_batch():
    torch.manual_seed(0)
    a = make_agent(cfg("sac_ae"), PIX, ACT, CPU)
    obs = (torch.nn.functional.interpolate(torch.rand(4, 9, 6, 6), size=84) * 255).to(torch.uint8)
    first = a.update_decoder(a.preprocess(obs), obs)["rec_loss"].item()
    for _ in range(25):
        last = a.update_decoder(a.preprocess(obs), obs)["rec_loss"].item()
    assert last < 0.7 * first
    assert a.reconstruct(obs).shape == obs.shape


def test_sac_ae_state_dict_roundtrip():
    a, b = make_agent(cfg("sac_ae"), PIX, ACT, CPU), make_agent(cfg("sac_ae"), PIX, ACT, CPU)
    b.load_state_dict(a.state_dict())
    assert torch.equal(a.decoder.fc.weight, b.decoder.fc.weight)


# ------------------------------------------------------------------------- attention / ablation
def test_drq_km1_config():
    c = cfg("drq_km1")
    assert c["drq_K"] == 1 and c["drq_M"] == 1 and c["pad"] == 4
    assert isinstance(make_agent(c, PIX, ACT, CPU), DrQAgent)


def test_attn_encoder_shapes_and_attention_map():
    enc = AttnEncoder(PIX, attn_dim=16, attn_heads=2)
    assert enc.grid == 11 and enc.fc.in_features == 121 * 16
    enc.keep_attn = True
    z = enc(torch.rand(3, *PIX))
    assert z.shape == (3, 50) and z.abs().max() <= 1
    w = enc.last_attn
    assert w.shape == (3, 121, 121) and torch.allclose(w.sum(-1), torch.ones(3, 121), atol=1e-5)


def test_drq_attn_ties_whole_trunk_and_actor_does_not_train_it():
    a = make_agent(cfg("drq_attn", attn_dim=16, attn_heads=2), PIX, ACT, CPU)
    ae, ce = a.actor.encoder, a.critic.encoder
    assert isinstance(ce, AttnEncoder)
    assert ae.attn is ce.attn and ae.pos is ce.pos and ae.patch_embed is ce.patch_embed
    assert ae.fc is not ce.fc
    assert a.critic_target.encoder.attn is not ce.attn
    before = [p.detach().clone() for p in ce.attn.parameters()]
    a.update_actor_and_alpha(a.preprocess(batch()["obs"]))
    assert all(torch.equal(b, p) for b, p in zip(before, ce.attn.parameters()))
    m = a.update(batch(), step=0)                       # critic update does train it
    assert any(not torch.equal(b, p) for b, p in zip(before, ce.attn.parameters()))
    assert torch.isfinite(m["critic_loss"])
