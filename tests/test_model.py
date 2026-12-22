import torch

from model import Generator


def test_generator_cpu_smoke():
    torch.manual_seed(0)
    generator = Generator(32, 32, 2).eval()

    with torch.no_grad():
        image, _ = generator([torch.randn(2, 32)])

    assert image.shape == (2, 3, 32, 32)
    assert torch.isfinite(image).all()
