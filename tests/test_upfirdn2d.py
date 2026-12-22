import importlib

import pytest
import torch

upfirdn2d_module = importlib.import_module("op.upfirdn2d")
from op.upfirdn2d import upfirdn2d, upfirdn2d_native


def test_identity_kernel():
    input = torch.randn(2, 3, 8, 8)
    kernel = torch.ones(1, 1)

    out = upfirdn2d(input, kernel)

    assert torch.equal(out, input)


def test_downsample():
    input = torch.randn(1, 2, 8, 8)
    kernel = torch.ones(1, 1)

    out = upfirdn2d(input, kernel, down=2)

    assert out.shape == (1, 2, 4, 4)
    assert torch.equal(out, input[:, :, ::2, ::2])


def test_upsample_with_identity_kernel():
    input = torch.randn(2, 3, 8, 8)
    kernel = torch.ones(1, 1)

    out = upfirdn2d(input, kernel, up=2)

    expected = torch.zeros(2, 3, 16, 16)
    expected[:, :, ::2, ::2] = input

    assert out.shape == (2, 3, 16, 16)
    assert torch.equal(out, expected)


def test_cpu_path_does_not_compile_cuda_extension(monkeypatch):
    monkeypatch.setattr(upfirdn2d_module, "_upfirdn2d_op", None)

    upfirdn2d(torch.randn(1, 1, 4, 4), torch.ones(1, 1))

    assert upfirdn2d_module._upfirdn2d_op is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_cuda_matches_native():
    torch.manual_seed(0)
    input = torch.randn(2, 3, 8, 8, device="cuda")
    kernel = torch.randn(3, 3, device="cuda")

    out = upfirdn2d(input, kernel, up=2, pad=(1, 1))
    expected = upfirdn2d_native(input.cpu(), kernel.cpu(), 2, 2, 1, 1, 1, 1, 1, 1)

    assert torch.allclose(out.cpu(), expected, atol=1e-4)
