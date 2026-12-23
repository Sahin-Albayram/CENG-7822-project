"""Tests for drl2/augment.py. Written by AI agent (see docs/PROVENANCE.md)."""

import torch

from drl2.augment import center_crop, random_crop, random_cutout, random_shift


def test_shapes_and_dtype():
    x = torch.randint(0, 256, (16, 9, 84, 84), dtype=torch.uint8)
    assert random_shift(x).shape == x.shape and random_shift(x).dtype == torch.uint8
    y = torch.rand(16, 9, 100, 100)
    assert random_crop(y, 84).shape == (16, 9, 84, 84)
    assert center_crop(y, 84).shape == (16, 9, 84, 84)


def test_zero_shift_is_identity():
    x = torch.rand(4, 3, 10, 10)
    assert torch.equal(random_shift(x, pad=0), x)


def test_shift_is_a_translation_with_replicated_border():
    torch.manual_seed(0)
    x = torch.arange(32 * 32, dtype=torch.float32).reshape(1, 1, 32, 32).repeat(64, 1, 1, 1)
    y = random_shift(x, pad=4)
    for i in range(64):
        # Find the shift from the centre pixel, then check the interior matches that translation.
        dy, dx = divmod(int(y[i, 0, 16, 16].item()) - (16 * 32 + 16), 32)
        if dx > 4:  # divmod of negative dx wraps to the row above
            dy, dx = dy + 1, dx - 32
        assert -4 <= dy <= 4 and -4 <= dx <= 4
        assert torch.equal(y[i, 0, 4:28, 4:28], x[i, 0, 4 + dy:28 + dy, 4 + dx:28 + dx])
    # Border is replicate padding: values stay in the original range.
    assert y.min() >= 0 and y.max() <= 32 * 32 - 1


def test_samples_get_different_shifts():
    torch.manual_seed(0)
    x = torch.rand(1, 3, 20, 20).repeat(32, 1, 1, 1)
    y = random_shift(x, pad=4)
    distinct = {tuple(y[i].flatten()[:50].tolist()) for i in range(32)}
    assert len(distinct) > 10


def test_center_crop_takes_8_to_92():
    x = torch.rand(2, 3, 100, 100)
    assert torch.equal(center_crop(x, 84), x[:, :, 8:92, 8:92])


def test_random_crop_is_a_window_of_the_input():
    torch.manual_seed(0)
    x = torch.arange(100 * 100, dtype=torch.float32).reshape(1, 1, 100, 100).repeat(8, 1, 1, 1)
    y = random_crop(x, 84)
    for i in range(8):
        top, left = divmod(int(y[i, 0, 0, 0].item()), 100)
        assert 0 <= top <= 16 and 0 <= left <= 16
        assert torch.equal(y[i, 0], x[i, 0, top:top + 84, left:left + 84])


def test_random_cutout_is_one_black_box_shared_by_all_frames():
    torch.manual_seed(0)
    x = torch.randint(1, 256, (2000, 9, 84, 84), dtype=torch.uint8)     # no zeros before the cutout
    y = random_cutout(x, p=0.5)
    gone = y == 0
    assert y.shape == x.shape and y.dtype == torch.uint8 and torch.equal(y[~gone], x[~gone])
    assert torch.equal(gone, gone[:, :1].expand_as(gone))               # same region in every channel
    m = gone[:, 0]
    rows, cols, n = m.any(2).sum(1), m.any(1).sum(1), m.sum((1, 2))
    assert torch.equal(rows * cols, n)                                  # a full rectangle: rows x cols pixels, no holes
    hit = n > 0
    assert 0.45 < hit.float().mean() < 0.55
    frac = n[hit] / 84**2
    assert 0.015 < frac.min() < 0.04 and 0.28 < frac.max() < 0.34 and 0.16 < frac.mean() < 0.19
    centre = (m[hit].float().mean(0))
    edges = torch.stack([centre[0].max(), centre[-1].max(), centre[:, 0].max(), centre[:, -1].max()])
    assert centre[42, 42] > edges.max() and edges.min() > 0             # boxes reach all four edges, the middle is hidden most often


def test_random_cutout_off_draws_no_random_numbers():
    x = torch.randint(0, 256, (4, 9, 84, 84), dtype=torch.uint8)
    s = torch.get_rng_state()
    assert random_cutout(x, p=0) is x and torch.equal(s, torch.get_rng_state())
