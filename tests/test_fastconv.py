"""UnfoldGradConv2d must give the same outputs and gradients as nn.Conv2d.
Written by AI agent (see docs/PROVENANCE.md)."""

import pytest
import torch
import torch.nn as nn

from drl2.fastconv import UnfoldGradConv2d

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("c_in,stride,padding,input_grad", [(9, 2, 0, False), (32, 1, 0, True), (3, 1, 1, True)])
def test_matches_nn_conv2d(device, c_in, stride, padding, input_grad):
    torch.manual_seed(0)
    ref = nn.Conv2d(c_in, 32, 3, stride=stride, padding=padding).to(device)
    fast = UnfoldGradConv2d(c_in, 32, 3, stride=stride, padding=padding).to(device)
    fast.load_state_dict(ref.state_dict())
    x = torch.rand(16, c_in, 21, 21, device=device)
    xr, xf = x.clone().requires_grad_(input_grad), x.clone().requires_grad_(input_grad)
    yr, yf = ref(xr), fast(xf)
    torch.testing.assert_close(yf, yr)
    g = torch.randn_like(yr)
    yr.backward(g)
    yf.backward(g)
    torch.testing.assert_close(fast.weight.grad, ref.weight.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(fast.bias.grad, ref.bias.grad, rtol=1e-4, atol=1e-4)
    if input_grad:
        torch.testing.assert_close(xf.grad, xr.grad, rtol=1e-4, atol=1e-4)
