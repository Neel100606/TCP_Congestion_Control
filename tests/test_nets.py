"""Tests for agents.nets (M2.1)."""

import torch

from agents.nets import mlp


def test_output_shape_is_correct():
    net = mlp(in_dim=6, out_dim=3, hidden=(16, 8))
    out = net(torch.zeros(5, 6))
    assert out.shape == (5, 3)


def test_network_can_overfit_four_points():
    # A tiny network should drive the error to almost zero on 4 points.
    torch.manual_seed(0)
    x = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = torch.tensor([[0.0], [1.0], [1.0], [0.0]])  # XOR
    net = mlp(2, 1, hidden=(16, 16))
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    for _ in range(3000):
        loss = torch.mean((net(x) - y) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 1e-3


def test_backward_pass_gives_gradients_for_every_layer():
    net = mlp(3, 2, hidden=(4,))
    net(torch.ones(1, 3)).sum().backward()
    assert all(p.grad is not None for p in net.parameters())
