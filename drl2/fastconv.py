"""Conv2d with a faster weight gradient. A speed workaround only: the maths is unchanged.

Why this exists
---------------
On machine A (AMD RX 9070 XT, ROCm 7.2.1 on Windows), MIOpen's kernel for the conv WEIGHT
gradient is very slow for our encoder shapes. For the first layer (9 -> 32 channels, 3x3,
stride 2, batch 512) the forward pass takes 0.9 ms and the weight gradient 44 ms. Profiling is in
the Phase 1 report (docs/STUDY_NOTES.md).

What it does
------------
A convolution is a matrix product in disguise. `F.unfold` cuts the input into all its 3x3
patches, giving cols of shape (B, C_in*3*3, L) with L = number of output pixels. Then

    out[b]      = W  @ cols[b]                      (W reshaped to C_out x C_in*9)
    dLoss/dW    = sum_b  grad_out[b] @ cols[b]^T    (the chain rule through that product)

The forward pass and the input gradient still use the normal conv kernels (those are fast); only
the weight gradient is computed as unfold + batched matmul + sum over the batch, which runs on
plain GEMM kernels. Gradients match nn.Conv2d to float32 rounding (tests/test_fastconv.py).

Works on any device (it is ordinary PyTorch), so it is safe on machine B as well; whether it is
FASTER there is measured by scripts/benchmark.py. Select with config key `conv_grad`:
"native" (nn.Conv2d) or "unfold" (this module).

Written by AI agent (see docs/PROVENANCE.md).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


CHUNK = 1024  # DrQ's largest batch (M x 512), so the existing methods still use a single chunk


class _UnfoldGradConv2dFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, stride, padding):
        ctx.save_for_backward(x, weight)
        ctx.stride, ctx.padding = stride, padding
        ctx.has_bias = bias is not None
        return F.conv2d(x, weight, bias, stride=stride, padding=padding)

    @staticmethod
    def backward(ctx, grad_out):
        x, weight = ctx.saved_tensors
        grad_x = grad_w = grad_b = None
        if ctx.needs_input_grad[0]:  # not needed for the first layer (the observation)
            grad_x = torch.nn.grad.conv2d_input(x.shape, weight, grad_out,
                                                stride=ctx.stride, padding=ctx.padding)
        if ctx.needs_input_grad[1]:
            c_out = grad_out.shape[1]
            grad_w = torch.zeros_like(weight)
            # In chunks of CHUNK images: cols is 9x the size of x, and the keypoint encoder sends
            # 3 x 1024 single frames at once. The sum over the batch is the same either way.
            for xc, gc in zip(x.split(CHUNK), grad_out.split(CHUNK)):
                cols = F.unfold(xc, weight.shape[-2:], stride=ctx.stride, padding=ctx.padding)  # (B, C_in*k*k, L)
                g = gc.reshape(gc.shape[0], c_out, -1)                                         # (B, C_out, L)
                grad_w += torch.bmm(g, cols.transpose(1, 2)).sum(0).view_as(weight)
        if ctx.has_bias and ctx.needs_input_grad[2]:
            grad_b = grad_out.sum(dim=(0, 2, 3))
        return grad_x, grad_w, grad_b, None, None


class UnfoldGradConv2d(nn.Conv2d):
    """Drop-in nn.Conv2d (same parameters, same init, same outputs) with the weight gradient above.
    Supports the options our encoder uses: integer stride/padding, no dilation, groups=1."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.groups == 1 and self.dilation == (1, 1) and self.padding_mode == "zeros"

    def forward(self, x):
        return _UnfoldGradConv2dFn.apply(x, self.weight, self.bias, self.stride, self.padding)


def make_conv(kind, *args, **kwargs):
    """kind: 'native' -> nn.Conv2d, 'unfold' -> UnfoldGradConv2d."""
    if kind == "native":
        return nn.Conv2d(*args, **kwargs)
    if kind == "unfold":
        return UnfoldGradConv2d(*args, **kwargs)
    raise ValueError(f"conv_grad must be 'native' or 'unfold', got {kind!r}")
