"""Running mean and standard deviation for observations (M2.2).

Neural networks learn best when inputs have similar sizes and centre near zero.
The normaliser keeps a running estimate of each feature's mean and variance,
updated one sample at a time (Welford's method), and rescales inputs with it.

Why this matters for us: the features are ratios and gradients with different
ranges. Without normalising, the large-valued features dominate the network.
The statistics must be saved with a trained policy, or the policy will see
differently scaled inputs when it is used later (ROADMAP risk R5-3).
"""

import numpy as np


class RunningNormalizer:
    def __init__(self, size: int, clip: float = 10.0, eps: float = 1e-8) -> None:
        self.size = size
        self.clip = clip  # limit normalised values to [-clip, clip]
        self.eps = eps
        self.count = 0
        self.mean = np.zeros(size, dtype=np.float64)
        self._m2 = np.zeros(size, dtype=np.float64)  # sum of squared deviations

    def update(self, x: np.ndarray) -> None:
        """Add one observation (a vector of length `size`)."""
        x = np.asarray(x, dtype=np.float64).reshape(self.size)
        self.count += 1
        delta = x - self.mean
        self.mean += delta / self.count
        self._m2 += delta * (x - self.mean)

    @property
    def var(self) -> np.ndarray:
        if self.count < 2:
            return np.ones(self.size)
        return self._m2 / (self.count - 1)

    @property
    def std(self) -> np.ndarray:
        return np.sqrt(self.var)

    def normalize(self, x: np.ndarray) -> np.ndarray:
        """Return (x - mean) / std, clipped. Does not change the statistics."""
        x = np.asarray(x, dtype=np.float64)
        z = (x - self.mean) / (self.std + self.eps)
        return np.clip(z, -self.clip, self.clip)

    def state_dict(self) -> dict:
        """Everything needed to restore the normaliser (saved with a policy)."""
        return {"count": self.count, "mean": self.mean.copy(),
                "m2": self._m2.copy(), "clip": self.clip, "eps": self.eps}

    def load_state_dict(self, state: dict) -> None:
        self.count = int(state["count"])
        self.mean = np.asarray(state["mean"], dtype=np.float64).copy()
        self._m2 = np.asarray(state["m2"], dtype=np.float64).copy()
        self.clip = float(state["clip"])
        self.eps = float(state["eps"])
