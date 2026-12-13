"""Image augmentations on batches (B, C, H, W). All are vectorised: one gather, no Python loop
over the batch. They work on uint8 or float tensors.

random_shift  DrQ (Kostrikov et al. 2020, sec. 3.1): replicate-pad by `pad`, then crop back to the
              original size at a random offset. Equivalent to shifting the image by up to +-pad
              pixels, with the border pixels repeated.
random_crop   CURL (Laskin et al. 2020, sec. 4.4): crop a random out x out window (100 -> 84).
center_crop   CURL at act/eval time: the deterministic central window.

Written by AI agent (see docs/PROVENANCE.md).
"""

import torch


def _crop(x, top, left, out_h, out_w):
    """Per-sample crop. top/left: (B,) long tensors, may point outside the image; out-of-range
    rows/columns are clamped to the edge, which is exactly replicate padding."""
    b, c, h, w = x.shape
    rows = (top[:, None] + torch.arange(out_h, device=x.device)).clamp_(0, h - 1)  # (B, out_h)
    cols = (left[:, None] + torch.arange(out_w, device=x.device)).clamp_(0, w - 1)  # (B, out_w)
    bidx = torch.arange(b, device=x.device)[:, None, None]
    # Advanced indexing on dims 0, 2, 3 -> (B, out_h, out_w, C); move channels back to dim 1.
    out = x.permute(0, 2, 3, 1)[bidx, rows[:, :, None], cols[:, None, :]]
    return out.permute(0, 3, 1, 2).contiguous()


def random_shift(x, pad=4):
    """DrQ random shift: each sample moved by an independent integer offset in [-pad, pad]."""
    if pad == 0:
        return x
    b, _, h, w = x.shape
    # Offsets into the (virtually) padded image are in [0, 2*pad]; subtract pad for the original.
    top = torch.randint(0, 2 * pad + 1, (b,), device=x.device) - pad
    left = torch.randint(0, 2 * pad + 1, (b,), device=x.device) - pad
    return _crop(x, top, left, h, w)


def random_crop(x, out=84):
    """CURL random crop: independent out x out window per sample."""
    b, _, h, w = x.shape
    top = torch.randint(0, h - out + 1, (b,), device=x.device)
    left = torch.randint(0, w - out + 1, (b,), device=x.device)
    return _crop(x, top, left, out, out)


def center_crop(x, out=84):
    """Central out x out window; for 100 -> 84 that is pixels 8:92."""
    h, w = x.shape[-2:]
    top, left = (h - out) // 2, (w - out) // 2
    return x[..., top:top + out, left:left + out]
