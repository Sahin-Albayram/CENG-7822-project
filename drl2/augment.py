"""Image augmentations on batches (B, C, H, W). All are vectorised: one gather, no Python loop
over the batch. They work on uint8 or float tensors.

random_shift  DrQ (Kostrikov et al. 2020, sec. 3.1): replicate-pad by `pad`, then crop back to the
              original size at a random offset. Equivalent to shifting the image by up to +-pad
              pixels, with the border pixels repeated.
random_cutout DrQ App. E: with probability p, one random rectangle of the image is set to 0 (black).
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


def random_cutout(x, p=0.5, scale=(0.02, 0.33), ratio=(0.3, 3.3)):
    """DrQ App. E "cutout" = kornia RandomErasing(p=0.5) with its defaults: a black box whose area is a fraction
    U(scale) of the image and whose height/width ratio is U(ratio), cut to the image size, at a random place inside it.
    One box per sample, the same in all channels, so all 3 stacked frames lose the same region (no fake motion)."""
    if p == 0:
        return x
    b, _, h, w = x.shape
    u = torch.rand(5, b, device=x.device)
    area = (scale[0] + (scale[1] - scale[0]) * u[0]) * h * w
    r = ratio[0] + (ratio[1] - ratio[0]) * u[1]
    bh = (area * r).sqrt().round().clamp(1, h)
    bw = (area / r).sqrt().round().clamp(1, w)
    top, left = (u[2] * (h - bh + 1)).floor(), (u[3] * (w - bw + 1)).floor()
    rows, cols = torch.arange(h, device=x.device), torch.arange(w, device=x.device)
    in_row = (rows >= top[:, None]) & (rows < (top + bh)[:, None])                 # (B, H)
    in_col = (cols >= left[:, None]) & (cols < (left + bw)[:, None])               # (B, W)
    box = in_row[:, :, None] & in_col[:, None, :] & (u[4] < p)[:, None, None]      # (B, H, W)
    return x.masked_fill(box[:, None], 0)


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
