"""Tests for drl2/networks.py and drl2/sac.py (state SAC). Written by AI agent (see docs/PROVENANCE.md)."""

import copy
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from drl2.config import load_config
from drl2.networks import Actor, IdentityEncoder
from drl2.sac import SACAgent

OBS, ACT = (5,), (2,)


def make_agent(**over):
    cfg = load_config("state_sac", [f"{k}={v}" for k, v in over.items()])
    return SACAgent(OBS, ACT, cfg, torch.device("cpu"))


def batch(n=32):
    return {"obs": torch.randn(n, *OBS), "action": torch.rand(n, *ACT) * 2 - 1,
            "reward": torch.randn(n, 1), "next_obs": torch.randn(n, *OBS), "not_done": torch.ones(n, 1)}


def params(module):
    return [p.detach().clone() for p in module.parameters()]


def changed(before, module):
    return any(not torch.equal(b, p) for b, p in zip(before, module.parameters()))


def test_update_changes_critic_actor_alpha_and_target():
    agent = make_agent()
    c0, a0, t0 = params(agent.critic), params(agent.actor), params(agent.critic_target)
    alpha0 = agent.log_alpha.item()
    m = agent.update(batch(), step=0)  # step 0: actor and target updates both due
    assert changed(c0, agent.critic) and changed(a0, agent.actor) and changed(t0, agent.critic_target)
    assert agent.log_alpha.item() != alpha0
    for k in ("critic_loss", "actor_loss", "alpha", "entropy", "q_mean"):
        assert torch.isfinite(m[k])


def test_actor_update_does_not_change_critic():
    agent = make_agent()
    c0 = params(agent.critic)
    agent.update_actor_and_alpha(agent.preprocess(batch()["obs"]))
    assert not changed(c0, agent.critic)


def test_critic_update_does_not_change_actor():
    agent = make_agent()
    a0 = params(agent.actor)
    b = batch()
    y = agent.critic_target_value(b["next_obs"], b["reward"], b["not_done"])
    agent.update_critic(b["obs"], b["action"], y)
    assert not changed(a0, agent.actor)


def test_actor_update_freq_skips_actor():
    agent = make_agent(actor_update_freq=2)
    a0 = params(agent.actor)
    m = agent.update(batch(), step=1)
    assert not changed(a0, agent.actor) and "actor_loss" not in m


def test_target_soft_update_rate():
    agent = make_agent(critic_tau=0.25)
    before = copy.deepcopy(agent.critic_target.Q1)
    with torch.no_grad():
        for p in agent.critic.Q1.parameters():
            p.add_(1.0)
    agent.update_critic_target()
    for p0, p, pt in zip(before.parameters(), agent.critic.Q1.parameters(), agent.critic_target.Q1.parameters()):
        torch.testing.assert_close(pt, 0.75 * p0 + 0.25 * p)


def test_log_pi_finite_for_extreme_actions():
    actor = Actor(IdentityEncoder((4,)), 3, 64, -10, 2)
    with torch.no_grad():
        actor.trunk[-1].bias[:3] = 50.0  # mu huge -> tanh(u) == 1 in float32
    _, pi, log_pi, log_std = actor(torch.randn(16, 4))
    assert torch.isfinite(log_pi).all()
    assert (pi.abs() <= 1).all()
    assert (log_std >= -10).all() and (log_std <= 2).all()


def test_tanh_log_prob_matches_change_of_variables():
    """Density of a = tanh(u): p_a(a) = p_u(u) / prod(1 - a^2). Compare against torch.distributions."""
    torch.manual_seed(0)
    actor = Actor(IdentityEncoder((4,)), 2, 64, -10, 2)
    obs = torch.randn(256, 4)
    torch.manual_seed(1)
    _, pi, log_pi, log_std = actor(obs)
    mu_raw, _ = actor.trunk(obs).chunk(2, -1)
    u = torch.atanh(pi.clamp(-1 + 1e-6, 1 - 1e-6))
    ref = torch.distributions.Normal(mu_raw, log_std.exp()).log_prob(u).sum(-1, keepdim=True)
    ref = ref - torch.log(1 - pi.pow(2) + 1e-6).sum(-1, keepdim=True)
    ok = pi.abs().max(-1).values < 0.999  # atanh is unstable near +-1
    torch.testing.assert_close(log_pi[ok], ref[ok], rtol=1e-3, atol=1e-3)


def test_act_shapes_and_determinism():
    agent = make_agent()
    o = torch.randn(*OBS).numpy()
    a1, a2 = agent.act(o, sample=False), agent.act(o, sample=False)
    assert a1.shape == ACT and (abs(a1) <= 1).all() and (a1 == a2).all()


def test_save_load_roundtrip(tmp_path):
    a, b = make_agent(), make_agent()
    a.update(batch(), 0)
    a.save(tmp_path / "x.pt")
    b.load(tmp_path / "x.pt")
    o = torch.randn(*OBS).numpy()
    assert (a.act(o, False) == b.act(o, False)).all()
    assert a.log_alpha.item() == b.log_alpha.item()


@pytest.mark.slow
def test_train_script_end_to_end(tmp_path):
    """Tiny run: 400 env steps (50 agent steps on cartpole), 1 eval episode, video at the end."""
    repo = Path(__file__).resolve().parent.parent
    cmd = [sys.executable, str(repo / "train.py"), "--method", "state_sac", "--task", "cartpole-swingup",
           "--seed", "1", "--steps", "800", "--out_dir", str(tmp_path), "init_random_steps=20",
           "eval_every=400", "eval_episodes=1", "log_every=200", "batch_size=16", "hidden_dim=32",
           "checkpoint_steps=[0,400]", "device=cpu"]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=300, cwd=repo)
    assert out.returncode == 0, out.stdout + out.stderr
    run = tmp_path / "state_sac" / "cartpole-swingup" / "seed1"
    for f in ("config.yaml", "train.csv", "eval.csv", "final.pt", "done.txt", "ckpt_0.pt", "ckpt_400.pt",
              "video_800.mp4"):
        assert (run / f).exists(), f
    evals = (run / "eval.csv").read_text().strip().splitlines()
    assert [l.split(",")[0] for l in evals[1:]] == ["0", "400", "800"]
