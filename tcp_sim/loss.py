"""Random (non-congestion) packet loss (M1.4).

Each packet is dropped with probability p, independently of the others.
This models loss that has nothing to do with queue overflow, such as a
noisy wireless link. Loss-based TCP cannot tell the difference and slows
down anyway.
"""

import numpy as np


class RandomLoss:
    """Bernoulli loss: each call to should_drop() is an independent coin flip."""

    def __init__(self, p: float, rng: np.random.Generator) -> None:
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"loss probability must be in [0, 1], got {p}")
        self.p = p
        self.rng = rng

    def should_drop(self) -> bool:
        # rng.random() gives a number in [0, 1). Drop if it falls below p.
        return bool(self.rng.random() < self.p)
