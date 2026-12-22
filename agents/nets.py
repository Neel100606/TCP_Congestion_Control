"""Small neural network helper (M2.1).

An MLP (multi-layer perceptron) is a stack of linear layers with a non-linear
activation between them. Without the activation, stacking linear layers would
still be one linear map. Tanh is used because it is smooth and bounded.
"""

from typing import Sequence, Type

import torch
import torch.nn as nn


def mlp(in_dim: int, out_dim: int, hidden: Sequence[int] = (64, 64),
        activation: Type[nn.Module] = nn.Tanh) -> nn.Sequential:
    """Build: Linear -> activation -> ... -> Linear (no activation on the output)."""
    layers = []
    prev = in_dim
    for width in hidden:
        layers.append(nn.Linear(prev, width))
        layers.append(activation())
        prev = width
    layers.append(nn.Linear(prev, out_dim))
    return nn.Sequential(*layers)


def as_tensor(x) -> torch.Tensor:
    """NumPy array or list to a float32 tensor."""
    return torch.as_tensor(x, dtype=torch.float32)
