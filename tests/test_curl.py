"""Tests for drl2/curl.py. Written by AI agent (see docs/PROVENANCE.md)."""

import torch
import torch.nn.functional as F

from drl2.config import load_config
from drl2.curl import CURLAgent, CURLHead
from drl2.sac import make_agent

RAW, ACT = (9, 100, 100), (2,)


def cfg(**over):
    over = {"hidden_dim": 64, **over}
    return load_config("curl", [f"{k}={v}" for k, v in over.items()])


def batch(n=8):
    u8 = lambda: torch.randint(0, 256, (n, *RAW), dtype=torch.uint8)
    return {"obs": u8(), "action": torch.rand(n, *ACT) * 2 - 1, "reward": torch.randn(n, 1),
            "next_obs": u8(), "not_done": torch.ones(n, 1)}


def agent():
    return make_agent(cfg(), RAW, ACT, torch.device("cpu"))


def test_config_and_factory():
    c = cfg()
    assert c["render_size"] == 100 and c["image_size"] == 84
    a = agent()
    assert isinstance(a, CURLAgent)
    assert a.critic.encoder.fc.in_features == 32 * 35 * 35  # encoder built for 84, not 100


def test_cheetah_override():
    c = load_config("curl", ["task=cheetah-run"])
    assert c["lr"] == 2e-4 and c["curl_lr"] == 2e-4


def test_logits_are_row_shifted_and_match_bilinear_form():
    head = CURLHead(4)
    za, zp = torch.randn(3, 4), torch.randn(3, 4)
    logits = head.compute_logits(za, zp)
    raw = za @ head.W @ zp.T
    assert torch.allclose(logits, raw - raw.max(1, keepdim=True).values)
    assert torch.allclose(logits.max(1).values, torch.zeros(3))


def test_act_center_crops_100_to_84():
    a = agent()
    act = a.act(torch.randint(0, 256, RAW, dtype=torch.uint8).numpy(), sample=False)
    assert act.shape == ACT
    o = torch.arange(100 * 100, dtype=torch.float32).view(1, 1, 100, 100)
    assert torch.equal(a.act_obs(o), o[..., 8:92, 8:92])


def test_update_trains_encoder_and_W_but_not_key_encoder_via_curl():
    a = agent()
    w0 = a.curl.W.detach().clone()
    m = a.update(batch(), step=1)  # odd step: no actor / target update
    assert not torch.equal(w0, a.curl.W)
    for k in a.metric_keys:
        if k not in ("actor_loss", "alpha_loss", "alpha", "entropy"):
            assert torch.isfinite(m[k]), k
    # The contrastive loss alone must not touch the key (target) encoder.
    t0 = [p.detach().clone() for p in a.critic_target.encoder.parameters()]
    obs = a.crop(batch()["obs"])
    a.update_curl(obs, a.crop(batch()["obs"]))
    assert all(torch.equal(x, p) for x, p in zip(t0, a.critic_target.encoder.parameters()))


def test_contrastive_accuracy_rises_on_fixed_batch():
    """Sanity: repeated InfoNCE steps on one batch should learn to match crops (chance = 1/16).
    Smooth images are used: two crops of pure uint8 noise share no structure a frozen random key
    encoder can expose, and the loss then just settles at log(B) (all logits equal)."""
    torch.manual_seed(0)
    a = agent()
    obs = (F.interpolate(torch.rand(16, 9, 4, 4), size=100, mode="bilinear") * 255).to(torch.uint8)
    for _ in range(60):
        m = a.update_curl(a.crop(obs), a.crop(obs))
    assert m["curl_acc"] > 0.5


def test_state_dict_roundtrip():
    a, b = agent(), agent()
    b.load_state_dict(a.state_dict())
    assert torch.equal(a.curl.W, b.curl.W)
