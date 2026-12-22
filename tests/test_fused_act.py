import pytest
import torch
from torch.nn import functional as F

import op.fused_act as fused_act_module
from op.fused_act import fused_leaky_relu


def reference(input, bias, negative_slope, scale):
    if bias is not None:
        rest_dim = [1] * (input.ndim - bias.ndim - 1)
        input = input + bias.view(1, bias.shape[0], *rest_dim)

    return F.leaky_relu(input, negative_slope=negative_slope) * scale


@pytest.mark.parametrize("negative_slope", [0.2, 0.1, 0.05])
@pytest.mark.parametrize("use_bias", [True, False])
def test_cpu_matches_reference(negative_slope, use_bias):
    torch.manual_seed(0)
    input = torch.randn(2, 8, 4, 4)
    bias = torch.randn(8) if use_bias else None

    out = fused_leaky_relu(input, bias, negative_slope=negative_slope)

    expected = reference(input, bias, negative_slope, 2 ** 0.5)
    assert torch.allclose(out, expected)


def test_cpu_backward_matches_reference():
    torch.manual_seed(0)
    input = torch.randn(2, 8, 4, 4, dtype=torch.double, requires_grad=True)
    bias = torch.randn(8, dtype=torch.double, requires_grad=True)

    out = fused_leaky_relu(input, bias, negative_slope=0.1)
    out.sum().backward()

    input_ref = input.detach().clone().requires_grad_(True)
    bias_ref = bias.detach().clone().requires_grad_(True)
    reference(input_ref, bias_ref, 0.1, 2 ** 0.5).sum().backward()

    assert torch.allclose(input.grad, input_ref.grad)
    assert torch.allclose(bias.grad, bias_ref.grad)


def test_cpu_path_does_not_compile_cuda_extension(monkeypatch):
    monkeypatch.setattr(fused_act_module, "_fused", None)

    input = torch.randn(1, 4, 2, 2)
    fused_leaky_relu(input, torch.zeros(4))

    assert fused_act_module._fused is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize("use_bias", [True, False])
def test_cuda_matches_reference(use_bias):
    torch.manual_seed(0)
    input = torch.randn(2, 8, 4, 4, device="cuda")
    bias = torch.randn(8, device="cuda") if use_bias else None

    out = fused_leaky_relu(input, bias)

    expected = reference(input.cpu(), bias.cpu() if use_bias else None, 0.2, 2 ** 0.5)
    assert torch.allclose(out.cpu(), expected, atol=1e-5)
