"""Tests for drl2/drq_vsimba.py. Written by AI agent (see docs/PROVENANCE.md)."""

import copy

import pytest
import torch

from drl2.config import load_config
from drl2.drq import DrQAgent
from drl2.drq_vsimba import DrQVSimbaAgent, PixelLinear, PixelNorm, QHead, VSimbaEncoder
from drl2.sac import make_agent

PIX, ACT, CPU = (9, 84, 84), (6,), torch.device("cpu")
NEW = {"vs_channels", "vs_encoder_blocks", "vs_actor_dim", "vs_actor_blocks", "vs_critic_dim", "vs_critic_blocks",
       "vs_action_dim", "weight_decay"}


def cfg(method="drq_vsimba", **over):
    return load_config(method, [f"{k}={v}" for k, v in {"task": "cheetah-run", **over}.items()])


def batch(n=4):
    u8 = lambda: torch.randint(0, 256, (n, *PIX), dtype=torch.uint8)
    return {"obs": u8(), "action": torch.rand(n, *ACT) * 2 - 1, "reward": torch.randn(n, 1), "next_obs": u8(),
            "not_done": torch.ones(n, 1)}


def count(m):
    return sum(p.numel() for p in m.parameters())


def test_only_the_network_settings_differ_from_drq():
    a, b = cfg("drq"), cfg()
    assert {k for k in set(a) | set(b) if a.get(k) != b.get(k)} == NEW | {"method"}
    agent = make_agent(b, PIX, ACT, CPU)
    assert isinstance(agent, DrQVSimbaAgent) and DrQVSimbaAgent.update is DrQAgent.update


def test_shapes_and_sizes():
    agent = make_agent(cfg(), PIX, ACT, CPU)
    enc = agent.critic.encoder
    assert enc.feature_dim == 32 * 5 * 5 == 800
    # stem LN 18, conv 9*32*9+32, LN 64; each block conv 9248, two LN 64, MLP 32*128+128 + 128*32+32
    assert count(enc) == 18 + 2624 + 64 + 2 * (9248 + 128 + 4224 + 4128)
    q1, q2 = agent.critic(torch.rand(3, *PIX), torch.rand(3, *ACT))
    assert q1.shape == q2.shape == (3, 1) and not torch.equal(q1, q2)
    mu, pi, logp, _ = agent.actor(torch.rand(3, *PIX))
    assert mu.shape == (3, 6) and pi.abs().max() <= 1 and logp.shape == (3, 1)


def test_norm_is_per_pixel_over_channels():
    enc = VSimbaEncoder(PIX)
    seen = []
    enc.stem.register_forward_hook(lambda m, i, o: seen.append(i[0]))
    enc(torch.rand(2, *PIX))
    assert seen[0].mean(1).abs().max() < 1e-4 and (seen[0].var(1, unbiased=False) - 1).abs().max() < 1e-2


def test_fast_layers_equal_the_pytorch_ones():
    x, w = torch.randn(2, 5, 4, 4, dtype=torch.double), torch.randn(2, 7, 16, dtype=torch.double)
    norm, ref = PixelNorm(5).double(), torch.nn.LayerNorm(5, eps=1e-6).double()
    torch.nn.init.normal_(norm.weight), torch.nn.init.normal_(norm.bias)
    ref.load_state_dict(norm.state_dict())
    lin, conv = PixelLinear(5, 7).double(), torch.nn.Conv1d(5, 7, 1).double()
    conv.weight.data, conv.bias.data = lin.weight.data[..., None].clone(), lin.bias.data.clone()
    a, b = norm(x), ref(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
    assert torch.allclose(a, b)
    c, d = lin(a.flatten(2)), conv(b.flatten(2))
    assert torch.allclose(c, d)
    (c * w).sum().backward(), (d * w).sum().backward()
    assert torch.allclose(norm.weight.grad, ref.weight.grad) and torch.allclose(norm.bias.grad, ref.bias.grad)
    assert torch.allclose(lin.weight.grad, conv.weight.grad[..., 0]) and torch.allclose(lin.bias.grad, conv.bias.grad)


def test_action_input_keeps_the_size_of_the_action():
    """Plain normalisation would make a and a/2 the same input."""
    q, h, a = QHead(800, 6, 32, 1, 16), torch.rand(2, 800), torch.rand(2, 6)
    assert not torch.allclose(q(torch.cat([h, a], 1)), q(torch.cat([h, a / 2], 1)))


def test_actor_shares_the_encoder_but_never_changes_it():
    """Also not through weight decay: AdamW must skip the shared weights in the actor step."""
    agent = make_agent(cfg(), PIX, ACT, CPU)
    assert all(a is c for a, c in zip(agent.actor.encoder.parameters(), agent.critic.encoder.parameters()))
    agent.update(batch(), 1)                                             # leaves critic gradients on the shared weights
    enc, trunk = copy.deepcopy(agent.critic.encoder.state_dict()), copy.deepcopy(agent.actor.trunk.state_dict())
    agent.update_actor_and_alpha(torch.rand(4, *PIX))
    assert all(torch.equal(v, enc[k]) for k, v in agent.critic.encoder.state_dict().items())
    assert any(not torch.equal(v, trunk[k]) for k, v in agent.actor.trunk.state_dict().items())


def test_update_trains_everything_and_state_dict_round_trips():
    agent = make_agent(cfg(), PIX, ACT, CPU)
    before = [copy.deepcopy(m.state_dict()) for m in (agent.critic, agent.actor, agent.critic_target)]
    m = agent.update(batch(), 0)
    assert all(torch.isfinite(v) for v in m.values())
    for net, old in zip((agent.critic, agent.actor, agent.critic_target), before):
        assert all(not torch.equal(v, old[k]) for k, v in net.state_dict().items() if k.endswith("weight"))
    other = make_agent(cfg(), PIX, ACT, CPU)
    other.load_state_dict(agent.state_dict())
    o = torch.randint(0, 256, PIX, dtype=torch.uint8).numpy()
    assert (agent.act(o, False) == other.act(o, False)).all()
    assert all(a is c for a, c in zip(other.actor.encoder.parameters(), other.critic.encoder.parameters()))


def test_unfold_gradient_equals_native():
    a = VSimbaEncoder(PIX, conv_grad="native")
    b = VSimbaEncoder(PIX, conv_grad="unfold")
    b.load_state_dict(a.state_dict())
    x, w = torch.rand(3, *PIX), torch.randn(3, 800)
    for e in (a, b):
        (e(x) * w).sum().backward()
    for p, q in zip(a.parameters(), b.parameters()):
        assert torch.allclose(p.grad, q.grad, rtol=1e-3, atol=1e-4 * p.grad.abs().max().item())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GPU")
def test_gpu_matches_cpu_at_training_size():
    """7 million pixels go through one LayerNorm: machine A once left part of a large output unwritten (DIARY 2026-12-20)."""
    enc = VSimbaEncoder(PIX, conv_grad="unfold")
    gpu, x = copy.deepcopy(enc).cuda(), torch.rand(1024, *PIX)
    w = torch.randn(1024, 800)
    torch.cuda.empty_cache()
    junk = [torch.full((250_000_000,), float("nan"), device="cuda") for _ in range(9)]
    del junk
    h, g = enc(x), gpu(x.cuda())
    assert torch.allclose(g.cpu(), h, atol=5e-3)
    (h * w).sum().backward()
    (g * w.cuda()).sum().backward()
    for p, q in zip(enc.parameters(), gpu.parameters()):
        assert torch.allclose(q.grad.cpu(), p.grad, atol=1e-2 * p.grad.abs().max().item())
