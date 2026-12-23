"""Tests for drl2/drq_mlr.py. Written by AI agent (see docs/PROVENANCE.md)."""

import math

import torch

from drl2.config import load_config
from drl2.drq import DrQAgent
from drl2.drq_mlr import Block, DrQMLRAgent, cube_mask
from drl2.sac import make_agent

PIX, ACT, CPU = (9, 84, 84), (2,), torch.device("cpu")


def cfg(method="drq_mlr", **over):
    over = {"task": "cheetah-run", "hidden_dim": 64, **over}
    return load_config(method, [f"{k}={v}" for k, v in over.items()])


def batch(n=4, seqs=3, K=16):
    u8 = lambda *s: torch.randint(0, 256, s, dtype=torch.uint8)
    return {"obs": u8(n, *PIX), "action": torch.rand(n, *ACT) * 2 - 1, "reward": torch.randn(n, 1), "next_obs": u8(n, *PIX),
            "not_done": torch.ones(n, 1), "seq_frames": u8(seqs, K + 2, 3, 84, 84), "seq_action": torch.rand(seqs, K, *ACT) * 2 - 1}


def test_config_is_drq_plus_the_mlr_settings():
    a, b = cfg("drq"), cfg()
    assert all(k in ("method", "task_overrides") or k.startswith("mlr_") for k in b if a.get(k) != b[k])
    assert b["mlr_cube_depth"] == 8 and cfg(task="cartpole-swingup")["mlr_cube_depth"] == 4


def test_cube_mask():
    m = cube_mask(5, 16, 8, 10, 0.5, 84, CPU)
    assert m.shape == (5, 16, 1, 84, 84)
    assert (m[:, :8] == m[:, :1]).all() and (m[:, 8:] == m[:, 8:9]).all()        # constant within a cube
    assert not torch.equal(m[:, 0], m[:, 8]) and not torch.equal(m[0], m[1])     # new draw per block and sequence
    assert abs(m.float().mean() - 0.5) < 0.05
    grid = m[:, ::8, 0][:, :, [round(8.4 * i + 4) for i in range(10)]][..., [round(8.4 * i + 4) for i in range(10)]]
    assert (grid.flatten(2).sum(-1) == 50).all()                                 # exactly half of the 100 cells


def test_decoder_size_matches_the_paper():
    """MLR table 4: 40.8K parameters for 2 layers."""
    assert abs(2 * sum(p.numel() for p in Block(50).parameters()) - 40_800) < 400


def test_stacks_are_frame_stacks():
    agent = DrQMLRAgent(PIX, ACT, cfg(), CPU)
    f = torch.arange(18).view(1, 18, 1, 1, 1).expand(1, 18, 3, 2, 2)
    o = agent.stacks(f)
    assert o.shape == (1, 16, 9, 2, 2) and o[0, 5, :, 0, 0].tolist() == [5, 5, 5, 6, 6, 6, 7, 7, 7]


def test_drq_part_is_unchanged():
    """Same seed, same batch: critic heads and actor losses equal plain DrQ's (the new loss only adds a step after)."""
    b, out = batch(), []
    for m in ("drq", "drq_mlr"):
        torch.manual_seed(0)
        agent = make_agent(cfg(m), PIX, ACT, CPU)
        torch.manual_seed(1)
        x = agent.update(b, step=1)
        out.append((x["critic_loss"], agent.critic.Q1[0].weight.detach().clone(), agent.critic.encoder.fc.weight.detach().clone()))
    assert isinstance(agent, DrQAgent) and "mlr_loss" in x
    assert torch.equal(out[0][0], out[1][0]) and torch.equal(out[0][1], out[1][1])
    assert not torch.equal(out[0][2], out[1][2])                                 # the encoder also gets the MLR step


def test_gradients_go_where_they_should():
    agent = DrQMLRAgent(PIX, ACT, cfg(), CPU)
    b = batch()
    agent.critic_opt.zero_grad(set_to_none=True)
    agent.mlr_loss(b["seq_frames"], b["seq_action"])[0].backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in agent.critic.encoder.parameters())
    assert all(p.grad is not None for p in agent.mlr.parameters())
    for net in (agent.critic.Q1, agent.critic_target, agent.g_target):
        assert all(p.grad is None for p in net.parameters())


def test_target_projection_follows_slowly_and_lr_schedule():
    agent = DrQMLRAgent(PIX, ACT, cfg(mlr_warmup=4), CPU)
    g0 = agent.g_target[0].weight.clone()
    with torch.no_grad():
        agent.mlr.g[0].weight.add_(1.0)
    agent.update_critic_target()
    assert torch.allclose(agent.g_target[0].weight - g0, torch.full_like(g0, agent.encoder_tau), atol=1e-6)
    f = agent.mlr_sched.lr_lambdas[0]
    assert f(0) == 5e-4 and f(4) == 1.0 and math.isclose(f(16), 0.5)


def test_loss_falls_and_uses_the_images():
    """On a few fixed sequences the loss must drop below the best constant answer. Slow lr settings are overridden."""
    torch.manual_seed(0)
    agent = DrQMLRAgent(PIX, ACT, cfg(mlr_seq_len=4, mlr_cube_depth=2, mlr_warmup=1, mlr_lr=1e-3, pad=0), CPU)
    frames = torch.zeros(6, 6, 3, 84, 84, dtype=torch.uint8)
    for i in range(6):                                                           # a square at a different place each time
        for t in range(6):
            frames[i, t, :, 10 * i + 5:10 * i + 25, 8 * t + 5:8 * t + 25] = 255
    act = torch.zeros(6, 4, *ACT)
    for _ in range(60):
        m = agent.update_mlr(frames, act)
    assert torch.isfinite(m["mlr_loss"]) and m["mlr_loss"] < 0.7 * m["mlr_base"], m


def test_save_and_load(tmp_path):
    a, b = (DrQMLRAgent(PIX, ACT, cfg(), CPU) for _ in range(2))
    a.save(tmp_path / "x.pt")
    b.load(tmp_path / "x.pt")
    assert all(torch.equal(p, q) for p, q in zip(a.mlr.state_dict().values(), b.mlr.state_dict().values()))
    assert torch.equal(a.g_target[0].weight, b.g_target[0].weight)


def test_chunks_give_the_same_gradient():
    """Without randomness (no shift, nothing hidden) 1 and 2 chunks must give the same gradient."""
    b, grads = batch(seqs=4, K=4), []
    for chunks in (1, 2):
        torch.manual_seed(0)
        agent = DrQMLRAgent(PIX, ACT, cfg(mlr_seq_len=4, mlr_cube_depth=2, mlr_mask_ratio=0.0, pad=0, mlr_chunks=chunks), CPU)
        agent.update_mlr(b["seq_frames"], b["seq_action"])
        grads.append([p.grad.clone() for p in agent.mlr_params])
    assert all(torch.allclose(x, y, atol=1e-5, rtol=1e-3) for x, y in zip(*grads))
