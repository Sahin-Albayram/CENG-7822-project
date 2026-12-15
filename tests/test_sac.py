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


# ---------------------------------------------------------------------------------------------
# Pixel SAC (Phase 3)
PIX = (9, 84, 84)


def make_pixel_agent(**over):
    over = {"hidden_dim": 64, **over}
    cfg = load_config("pixel_sac", [f"{k}={v}" for k, v in over.items()])
    return SACAgent(PIX, ACT, cfg, torch.device("cpu"))


def pixel_batch(n=8):
    u8 = lambda: torch.randint(0, 256, (n, *PIX), dtype=torch.uint8)
    return {"obs": u8(), "action": torch.rand(n, *ACT) * 2 - 1, "reward": torch.randn(n, 1),
            "next_obs": u8(), "not_done": torch.ones(n, 1)}


@pytest.mark.parametrize("conv_grad", ["native", "unfold"])
def test_encoder_shapes_and_range(conv_grad):
    from drl2.networks import Encoder
    enc = Encoder(PIX, 50, 4, 32, conv_grad=conv_grad)
    assert enc.fc.in_features == 32 * 35 * 35  # 84 -> 41 -> 39 -> 37 -> 35
    z = enc(torch.rand(4, *PIX))
    assert z.shape == (4, 50) and z.abs().max() <= 1


def test_delta_orthogonal_init():
    from drl2.networks import Encoder
    enc = Encoder(PIX)
    w = enc.convs[1].weight.data
    assert w[:, :, 0, 0].abs().sum() == 0 and w[:, :, 1, 1].abs().sum() > 0  # only the centre tap


def test_actor_and_critic_share_conv_weights():
    agent = make_pixel_agent()
    for a, c in zip(agent.actor.encoder.convs, agent.critic.encoder.convs):
        assert a.weight is c.weight and a.bias is c.bias
    assert agent.actor.encoder.fc.weight is not agent.critic.encoder.fc.weight  # fc stays separate
    # The target critic has its own copy (not tied).
    assert agent.critic_target.encoder.convs[0].weight is not agent.critic.encoder.convs[0].weight


def test_actor_loss_gives_no_gradient_to_convs():
    agent = make_pixel_agent()
    obs = agent.preprocess(pixel_batch()["obs"])
    for p in agent.critic.parameters():
        p.grad = None
    _, pi, log_pi, _ = agent.actor(obs, detach_encoder=True)
    q1, q2 = agent.critic(obs, pi, detach_encoder=True)
    (agent.alpha.detach() * log_pi - torch.min(q1, q2)).mean().backward()
    for conv in agent.critic.encoder.convs:
        assert conv.weight.grad is None
    assert agent.actor.encoder.fc.weight.grad is not None  # the actor's own fc does train


def test_pixel_update_trains_convs_through_critic_only():
    agent = make_pixel_agent()
    conv0 = agent.critic.encoder.convs[0].weight.detach().clone()
    agent.update(pixel_batch(), step=1)  # critic only (actor_update_freq=2)
    assert not torch.equal(conv0, agent.critic.encoder.convs[0].weight)
    # Actor sees the new conv weights immediately (same Parameter).
    assert torch.equal(agent.actor.encoder.convs[0].weight, agent.critic.encoder.convs[0].weight)
    c0 = params(agent.critic.encoder.convs)
    agent.update_actor_and_alpha(agent.preprocess(pixel_batch()["obs"]))
    assert not changed(c0, agent.critic.encoder.convs)


def test_pixel_act_from_uint8():
    agent = make_pixel_agent()
    a = agent.act(torch.randint(0, 256, PIX, dtype=torch.uint8).numpy(), sample=True)
    assert a.shape == ACT and (abs(a) <= 1).all()


def test_normalize_obs(tmp_path):
    cfg = load_config("state_sac_norm", ["task=cheetah-run"])
    assert cfg["action_repeat"] == 4
    agent = SACAgent(OBS, ACT, cfg, torch.device("cpu"))
    x = torch.randn(500, *OBS) * torch.tensor([0.1, 1.0, 5.0, 20.0, 1.0]) + 3.0
    assert torch.equal(agent.preprocess(x[0]), x[0])  # no statistics yet: unchanged
    for row in x:
        agent.observe(row.numpy())
    torch.testing.assert_close(agent.obs_norm.mean.float(), x.mean(0), atol=1e-4, rtol=1e-4)
    z = agent.preprocess(x)
    torch.testing.assert_close(z.mean(0), torch.zeros(5), atol=1e-3, rtol=0)
    torch.testing.assert_close(z.std(0, unbiased=False), torch.ones(5), atol=1e-3, rtol=0)
    # Acting and updating only read the statistics; saving and loading keeps them.
    count = agent.obs_norm.count.item()
    agent.update(batch(), step=0)
    a = agent.act(x[0].numpy(), sample=False)
    assert agent.obs_norm.count.item() == count
    agent.save(tmp_path / "a.pt")
    other = SACAgent(OBS, ACT, cfg, torch.device("cpu"))
    other.load(tmp_path / "a.pt")
    assert (other.act(x[0].numpy(), sample=False) == a).all()


def test_state_sac_has_no_normalisation():
    agent = make_agent()
    agent.observe(torch.ones(5).numpy())
    assert agent.obs_norm is None and "obs_norm" not in agent.state_dict()
