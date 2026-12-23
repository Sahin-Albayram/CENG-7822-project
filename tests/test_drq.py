"""Tests for drl2/drq.py. Written by AI agent (see docs/PROVENANCE.md)."""

import torch

from drl2.config import load_config
from drl2.drq import DrQAgent
from drl2.sac import SACAgent, make_agent

PIX, ACT = (9, 84, 84), (2,)


def cfg(method="drq", **over):
    over = {"hidden_dim": 64, **over}
    return load_config(method, [f"{k}={v}" for k, v in over.items()])


def pixel_batch(n=8):
    u8 = lambda: torch.randint(0, 256, (n, *PIX), dtype=torch.uint8)
    return {"obs": u8(), "action": torch.rand(n, *ACT) * 2 - 1, "reward": torch.randn(n, 1),
            "next_obs": u8(), "not_done": torch.ones(n, 1)}


def test_make_agent_returns_drq():
    assert isinstance(make_agent(cfg(), PIX, ACT, torch.device("cpu")), DrQAgent)


def test_no_shift_k1_m1_equals_pixel_sac():
    """DrQ with pad 0 and K = M = 1 must be exactly pixel SAC (the only difference is augmentation)."""
    b = pixel_batch()
    out = []
    for method, over in (("pixel_sac", {}), ("drq", {"pad": 0, "drq_K": 1, "drq_M": 1})):
        torch.manual_seed(0)
        c = cfg(method, **over)
        agent = (DrQAgent if method == "drq" else SACAgent)(PIX, ACT, c, torch.device("cpu"))
        torch.manual_seed(1)
        m = agent.update(b, step=0)
        out.append((m["critic_loss"], m["actor_loss"], agent.critic.Q1[0].weight.detach().clone()))
    assert torch.allclose(out[0][0], out[1][0]) and torch.allclose(out[0][1], out[1][1])
    assert torch.allclose(out[0][2], out[1][2])


def test_update_runs_and_trains_convs():
    agent = DrQAgent(PIX, ACT, cfg(), torch.device("cpu"))
    w0 = agent.critic.encoder.convs[0].weight.detach().clone()
    m = agent.update(pixel_batch(), step=0)
    assert not torch.equal(w0, agent.critic.encoder.convs[0].weight)
    for k in ("critic_loss", "actor_loss", "alpha", "entropy", "q_mean"):
        assert torch.isfinite(m[k])


def test_views_are_independent_shifts():
    agent = DrQAgent(PIX, ACT, cfg(), torch.device("cpu"))
    x = torch.randint(0, 256, (16, *PIX), dtype=torch.uint8)
    v = agent.views(x, 2)
    assert v.shape == (32, *PIX) and v.dtype == torch.float32 and v.max() <= 1
    assert not torch.equal(v[:16], v[16:])  # two different draws


def test_act_is_not_augmented():
    agent = DrQAgent(PIX, ACT, cfg(), torch.device("cpu"))
    o = torch.randint(0, 256, PIX, dtype=torch.uint8).numpy()
    a1, a2 = agent.act(o, sample=False), agent.act(o, sample=False)
    assert (a1 == a2).all()  # deterministic eval action: no random shift inside act()


def test_drq_cutout_differs_from_drq_only_in_the_views():
    a, b = cfg("drq"), cfg("drq_cutout")
    assert {k for k in b if a.get(k) != b[k]} == {"method", "cutout_p"}
    agent = make_agent(b, PIX, ACT, torch.device("cpu"))
    assert isinstance(agent, DrQAgent)
    v = agent.views(torch.full((64, *PIX), 255, dtype=torch.uint8), 2)
    black = (v == 0).flatten(1).any(1)
    assert 0.3 < black.float().mean() < 0.7 and not torch.equal(black[:64], black[64:])
    assert torch.isfinite(agent.update(pixel_batch(), step=0)["critic_loss"])
