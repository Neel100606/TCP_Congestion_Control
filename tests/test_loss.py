"""Tests for tcp_sim.loss.RandomLoss (M1.4)."""

import numpy as np
import pytest

from tcp_sim.loss import RandomLoss


def test_zero_loss_never_drops():
    loss = RandomLoss(0.0, np.random.default_rng(1))
    assert not any(loss.should_drop() for _ in range(10_000))


def test_full_loss_always_drops():
    loss = RandomLoss(1.0, np.random.default_rng(1))
    assert all(loss.should_drop() for _ in range(1_000))


def test_observed_rate_matches_p_over_many_packets():
    p = 0.03
    loss = RandomLoss(p, np.random.default_rng(42))
    n = 200_000
    drops = sum(loss.should_drop() for _ in range(n))
    # Standard error is about 0.00038, so 0.002 is a generous tolerance.
    assert abs(drops / n - p) < 0.002


def test_same_seed_gives_same_drops():
    a = RandomLoss(0.1, np.random.default_rng(7))
    b = RandomLoss(0.1, np.random.default_rng(7))
    assert [a.should_drop() for _ in range(500)] == [b.should_drop() for _ in range(500)]


def test_invalid_probability_is_rejected():
    with pytest.raises(ValueError):
        RandomLoss(1.5, np.random.default_rng(0))
    with pytest.raises(ValueError):
        RandomLoss(-0.1, np.random.default_rng(0))
