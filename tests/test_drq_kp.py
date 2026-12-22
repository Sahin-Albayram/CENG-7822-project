"""Tests for the keypoint encoder and drl2/drq_kp.py (Phase 10 extension).
Written by AI agent (see docs/PROVENANCE.md)."""

import copy
import os

import pytest
import torch

from drl2.config import load_config
from drl2.drq import DrQAgent
from drl2.drq_kp import DrQKeypointAgent, change_target
from drl2.fastconv import UnfoldGradConv2d
from drl2.networks import KeypointEncoder
from drl2.sac import make_agent

PIX, ACT = (9, 84, 84), (2,)
CPU = torch.device("cpu")


def agent(method, **over):
    over = {"hidden_dim": 32, **over}
    return make_agent(load_config(method, [f"{k}={v}" for k, v in over.items()]), PIX, ACT, CPU)


def batch(n=4):
    u8 = lambda: torch.randint(0, 256, (n, *PIX), dtype=torch.uint8)
    return {"obs": u8(), "action": torch.rand(n, *ACT) * 2 - 1, "reward": torch.randn(n, 1),
            "next_obs": u8(), "not_done": torch.ones(n, 1)}


def spot(col, row, size=6):
    img = torch.zeros(3, 84, 84)
    img[:, row:row + size, col:col + size] = 1.0
    return img


def bright_spot_encoder():
    """Keypoint 0 = the sum of the conv features, sharp temperature: follows a bright spot."""
    enc = KeypointEncoder(PIX, num_keypoints=2)
    with torch.no_grad():
        for c in enc.convs:
            c.weight.fill_(0.0)
            c.weight[:, :, 1, 1] = 1.0 / c.weight.shape[1]
        enc.heat.fill_(1.0)
        enc.log_temp.fill_(-3.0)
    return enc


def test_shapes():
    enc = KeypointEncoder(PIX, num_keypoints=16)
    assert enc.fc.in_features == 6 * 16 + 16 * 32
    z = enc(torch.rand(3, *PIX))
    assert z.shape == (3, 50) and z.abs().max() <= 1
    mu, p, _ = enc.keypoints(torch.rand(3, *PIX))
    assert mu.shape == (3, 3, 16, 2) and mu.abs().max() <= 1
    assert torch.allclose(p.sum(-1), torch.ones(3, 3, 16), atol=1e-5)


def test_keypoint_position_order_and_motion_sign():
    enc = bright_spot_encoder()
    # The spot moves right by 10 pixels per frame, in the upper part of the image.
    obs = torch.cat([spot(20, 15), spot(30, 15), spot(40, 15)])[None]
    mu = enc.keypoints(obs)[0][0, :, 0]                       # (3 frames, xy)
    assert mu[0, 0] < mu[1, 0] < mu[2, 0]                     # x grows: oldest frame first
    assert (mu[:, 1] < -0.2).all()                            # y: top of the image is negative
    h = enc.forward_conv(obs)[0]
    K = enc.K
    assert torch.allclose(h[:2], mu[2])                       # newest position first
    d_t = h[2 * K + 2 * K:][:2]                               # then d^(t-1), then d^t
    assert torch.allclose(d_t, 10 * (mu[2] - mu[1]), atol=1e-5) and d_t[0] > 0


def test_softmax_gradient_matches_formula():
    # d mu / d a_i = p_i (x_i - mu): the worked example in the study notes.
    a = torch.tensor([0.0, 2.0, 1.0], requires_grad=True)
    x = torch.tensor([-1.0, 0.0, 1.0])
    p = torch.softmax(a, 0)
    mu = (p * x).sum()
    mu.backward()
    assert torch.allclose(a.grad, (p * (x - mu)).detach())


def test_tying_and_actor_does_not_train_trunk():
    a = agent("drq_kp")
    ae, ce = a.actor.encoder, a.critic.encoder
    assert isinstance(a, DrQKeypointAgent) and a.predictor is None
    assert ae.heat is ce.heat and ae.log_temp is ce.log_temp and ae.convs[0].weight is ce.convs[0].weight
    assert ae.fc is not ce.fc and a.critic_target.encoder.heat is not ce.heat
    trunk = [ce.heat, ce.log_temp, ce.convs[0].weight]
    before = [p.detach().clone() for p in trunk]
    a.update_actor_and_alpha(a.preprocess(batch()["obs"]))
    assert all(torch.equal(b, p) for b, p in zip(before, trunk))
    m = a.update(batch(), step=0)
    assert all(not torch.equal(b, p) for b, p in zip(before, trunk))     # the critic does train it
    assert torch.isfinite(m["critic_loss"]) and "ssl_loss" not in m and 0 < m["kp_spread"] < 0.9


def test_ssl_trains_trunk_and_predictor():
    a = agent("drq_kp_ssl")
    b = batch()
    a.update(b, step=1)  # the predictor's last layer starts at zero, so the trunk gets gradient from step 2 on
    a.critic.zero_grad(set_to_none=True)
    obs = a.preprocess(b["obs"])
    loss = a.ssl_loss(a.critic.encoder.forward_conv(obs), b["action"], obs[:, -3:], a.preprocess(b["next_obs"])[:, -3:])
    loss.backward()
    assert a.critic.encoder.heat.grad.abs().sum() > 0 and a.critic.encoder.convs[0].weight.grad.abs().sum() > 0
    w = a.predictor[0].weight.detach().clone()
    m = a.update(b, step=0)
    assert torch.isfinite(m["ssl_loss"]) and not torch.equal(w, a.predictor[0].weight)


def test_change_target_is_zero_for_static_images_under_shift():
    a = agent("drq_kp_ssl")
    frame = torch.randint(0, 256, (4, 3, 84, 84), dtype=torch.uint8)
    v = a.views(torch.cat([frame, frame], 1), 2)              # shifted together
    assert change_target(v[:, :3], v[:, 3:]).abs().max() == 0


def test_update_equals_drq_update():
    # The re-written update (view by view) must be DrQ's own update, when there is no extra loss.
    torch.manual_seed(0)
    a = agent("drq_kp")
    plain = DrQAgent(PIX, ACT, a.cfg, CPU)
    plain.load_state_dict(a.state_dict())
    data = batch()
    for ag in (a, plain):
        torch.manual_seed(1)
        ag.update(data, step=0)
    for x, y in zip([*a.critic.parameters(), *a.actor.parameters(), *a.critic_target.parameters()],
                    [*plain.critic.parameters(), *plain.actor.parameters(), *plain.critic_target.parameters()]):
        assert torch.allclose(x, y, atol=2e-5)


@pytest.mark.parametrize("method", ["drq_kp", "drq_kp_ssl", "drq_kp_inv", "drq_kp_inv_cov"])
def test_state_dict_roundtrip(method):
    a, b = agent(method), agent(method)
    b.load_state_dict(a.state_dict())
    o = torch.rand(2, *PIX)
    assert torch.equal(a.critic.encoder(o), b.critic.encoder(o))


def test_chunked_conv_gradient(monkeypatch):
    conv, x = UnfoldGradConv2d(3, 4, 3, stride=2), torch.rand(7, 3, 12, 12)
    grads = []
    for chunk in (1024, 3):
        monkeypatch.setattr("drl2.fastconv.CHUNK", chunk)
        conv.zero_grad()
        conv(x).pow(2).sum().backward()
        grads.append(conv.weight.grad.clone())
    assert torch.allclose(grads[0], grads[1], rtol=1e-5)


@pytest.mark.skipif(not (os.environ.get("DRL2_GPU_TESTS") and torch.cuda.is_available()),
                    reason="uses 10 GB of GPU memory: set DRL2_GPU_TESTS=1, with no training running")
def test_gpu_output_is_fully_written():
    """A GPU kernel that skips part of its output shows whatever was in memory before. Fill memory
    with NaN, free it, then run the encoder at training size and compare with the CPU."""
    enc = KeypointEncoder(PIX, conv_grad="unfold")
    gpu = copy.deepcopy(enc).cuda()
    obs = torch.rand(1024, *PIX)

    def poison():
        torch.cuda.empty_cache()
        x = [torch.full((250_000_000,), float("nan"), device="cuda") for _ in range(9)]
        del x

    poison()
    with torch.no_grad():
        h = gpu.forward_conv(obs.cuda()).cpu()
        assert torch.isfinite(h).all()
        assert torch.allclose(h[-8:], enc.forward_conv(obs[-8:]), atol=1e-3)
    poison()
    gpu(obs[:512].cuda()).pow(2).sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in gpu.parameters())


def test_variants_differ_only_in_the_ssl_loss():
    a, b = load_config("drq_kp", []), load_config("drq_kp_ssl", [])
    diff = {k for k in set(a) | set(b) if a.get(k) != b.get(k)} - {"_meta"}
    assert diff == {"method", "ssl_lambda", "ssl_hidden"}
    c = load_config("drq_kp_inv", [])
    assert {k for k in set(b) | set(c) if b.get(k) != c.get(k)} - {"_meta"} == {"method", "ssl_target"}
    d = load_config("drq_kp_inv_cov", [])
    assert {k for k in set(c) | set(d) if c.get(k) != d.get(k)} - {"_meta"} == {"method", "kp_cov"}


def test_covariance_separates_one_peak_from_two():
    """The worked example of the study: same mean, different spread. Also against torch.cov's definition."""
    enc = KeypointEncoder(PIX, num_keypoints=3, use_cov=True)
    side = 35
    p = torch.zeros(1, 1, 3, side * side)
    at = lambda row, col: row * side + col
    p[0, 0, 0, at(17, 17)] = 1.0                                  # one peak in the middle
    p[0, 0, 1, [at(17, 7), at(17, 27)]] = 0.5                     # two peaks, left and right
    p[0, 0, 2, [at(7, 7), at(27, 27)]] = 0.5                      # two peaks on the diagonal
    mu = p @ enc.grid
    c, s2 = enc.covariance(mu, p)[0, 0], (10 / 17) ** 2           # 10 cells = 10/17 in [-1, 1] units
    assert mu.abs().max() < 1e-6
    assert torch.allclose(c, torch.tensor([[0, 0, 0], [s2, 0, 0], [s2, s2, s2]]), atol=1e-6)
    q = torch.softmax(torch.randn(1, 1, 3, side * side), -1)
    m = q @ enc.grid
    x = enc.grid[None] - m[0, 0][:, None]                         # (K, N, 2), centred
    full = torch.einsum("kn,kni,knj->kij", q[0, 0], x, x)
    ref = torch.stack([full[:, 0, 0], full[:, 1, 1], full[:, 0, 1]], -1)
    assert torch.allclose(enc.covariance(m, q)[0, 0], ref, atol=1e-5)


def test_cov_is_appended_and_trains():
    a, data = agent("drq_kp_inv_cov"), batch()
    enc = a.critic.encoder
    K = enc.K
    assert enc.fc.in_features == 6 * K + 32 * K + 9 * K and a.predictor[0].in_features == 8 * K
    obs = a.preprocess(data["obs"])
    mu, p, f = enc.keypoints(obs)
    h, c = enc.vector(mu, p, f), enc.covariance(mu, p)
    enc.use_cov = False
    assert torch.equal(h[:, : 38 * K], enc.vector(mu, p, f))      # the old part of h is unchanged
    enc.use_cov = True
    assert torch.allclose(h[:, 38 * K: 41 * K], c[:, 2].flatten(1))            # newest frame first
    assert torch.allclose(h[:, 44 * K:], 10 * (c[:, 2] - c[:, 1]).flatten(1), atol=1e-5)
    h[:, 38 * K:].pow(2).sum().backward()                         # through the covariance alone
    assert torch.isfinite(enc.heat.grad).all() and enc.heat.grad.abs().sum() > 0
    m = a.update(data, step=0)
    assert all(torch.isfinite(m[k]) for k in ("critic_loss", "actor_loss", "ssl_loss"))


def test_inverse_h_does_not_see_the_next_frame():
    """The critic's input must not depend on the next frame, only the action prediction may."""
    enc = agent("drq_kp_inv").critic.encoder
    obs, nxt = torch.rand(2, *PIX), torch.rand(2, 3, 84, 84)
    mu, p, f = enc.keypoints(torch.cat([obs, nxt], 1))
    assert mu.shape == (2, 4, 16, 2)
    assert torch.allclose(enc.vector(mu[:, :3], p[:, :3], f[:, :3]), enc.forward_conv(obs), atol=1e-5)
    assert torch.allclose(mu[:, 1:], enc.keypoints(torch.cat([obs[:, 3:], nxt], 1))[0], atol=1e-5)


def test_inverse_trains_trunk_and_predictor():
    a, b = agent("drq_kp_inv"), batch()
    a.update(b, step=1)
    a.critic.zero_grad(set_to_none=True)
    x = a.preprocess(torch.cat([b["obs"], b["next_obs"][:, -3:]], 1))
    a.inverse_loss(a.critic.encoder.keypoints(x)[0], b["action"]).backward()
    assert a.critic.encoder.heat.grad.abs().sum() > 0 and a.critic.encoder.convs[0].weight.grad.abs().sum() > 0
    w = a.predictor[0].weight.detach().clone()
    m = a.update(b, step=0)
    assert torch.isfinite(m["ssl_loss"]) and not torch.equal(w, a.predictor[0].weight)


def test_inverse_loss_finds_the_controlled_spot():
    """The next frame shows a spot moved by the action: the loss must fall far below 1 (= mean action),
    and must not when the action has nothing to do with the motion."""
    def final_loss(controlled):
        torch.manual_seed(0)
        a = agent("drq_kp_inv", drq_M=1, drq_K=1)
        opt = torch.optim.Adam([*a.critic.encoder.parameters(), *a.predictor.parameters()], lr=1e-3)
        def data(n=8):
            col, move = torch.randint(25, 50, (n,)), torch.randint(-6, 7, (n, 2))
            x = torch.stack([torch.cat([spot(c, 40)] * 3 + [spot(c + m[0], 40 + m[1])])
                             for c, m in zip(col.tolist(), move.tolist())])
            return x, (move / 6.0 if controlled else torch.rand(n, 2) * 2 - 1)
        for _ in range(60):
            x, act = data()
            loss = a.inverse_loss(a.critic.encoder.keypoints(x)[0], act)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            x, act = data(64)
            return a.inverse_loss(a.critic.encoder.keypoints(x)[0], act).item()
    assert final_loss(True) < 0.6
    assert final_loss(False) > 0.8


def test_ssl_loss_falls_below_no_change():
    """1.0 = predicting no change. Small changes (one moving spot), as in the real frames."""
    torch.manual_seed(0)
    a = agent("drq_kp_ssl", drq_M=1, drq_K=1)
    pos = torch.randint(10, 60, (6,)).tolist()
    obs = torch.stack([torch.cat([spot(c, 40), spot(c + 2, 40), spot(c + 4, 40)]) for c in pos]) * 0.1
    nxt = torch.stack([spot(c + 6, 40) for c in pos]) * 0.1
    opt = torch.optim.Adam([*a.critic.encoder.parameters(), *a.predictor.parameters()], lr=1e-3)
    for _ in range(60):
        loss = a.ssl_loss(a.critic.encoder.forward_conv(obs), torch.zeros(6, *ACT), obs[:, -3:], nxt)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.9
