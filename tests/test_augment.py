"""Tests for drl2/augment.py. Written by AI agent (see docs/PROVENANCE.md)."""

import torch

from drl2.augment import center_crop, random_crop, random_shift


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
