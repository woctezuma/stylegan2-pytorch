import torch

from model import Generator
from train import accumulate


def test_accumulate_updates_parameters_in_place():
    torch.manual_seed(0)
    model1 = Generator(32, 32, 2)
    model2 = Generator(32, 32, 2)

    with torch.no_grad():
        for p in model1.parameters():
            p.fill_(1.0)
        for p in model2.parameters():
            p.fill_(3.0)

    accumulate(model1, model2, decay=0.5)

    for p in model1.parameters():
        assert torch.allclose(p, torch.full_like(p, 2.0))
        assert p.grad is None
        assert p.requires_grad
