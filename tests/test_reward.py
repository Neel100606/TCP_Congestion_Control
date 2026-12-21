"""Tests for rl_env.reward (M1.13)."""

import pytest

from rl_env.reward import RewardWeights, compute_reward

W = RewardWeights(throughput=1.0, delay=0.5, loss=1.0)


def test_full_link_empty_queue_no_loss_gives_the_maximum():
    r = compute_reward(10, 10, mean_rtt_ms=40, base_rtt_ms=40, loss_rate=0, weights=W)
    assert r == pytest.approx(1.0)


def test_full_queue_lowers_the_reward():
    # RTT doubles from 40 to 80 ms: queue delay is 1 x base RTT.
    empty = compute_reward(10, 10, 40, 40, 0, W)
    full = compute_reward(10, 10, 80, 40, 0, W)
    assert full < empty
    assert full == pytest.approx(1.0 - 0.5)


def test_loss_lowers_the_reward():
    no_loss = compute_reward(10, 10, 40, 40, 0.0, W)
    some_loss = compute_reward(10, 10, 40, 40, 0.1, W)
    assert some_loss == pytest.approx(no_loss - 0.1)


def test_half_the_capacity_gives_half_the_throughput_term():
    assert compute_reward(5, 10, 40, 40, 0, W) == pytest.approx(0.5)


def test_rtt_below_base_does_not_give_a_bonus():
    # Measurement noise can put the RTT slightly under the base; no reward gain.
    assert compute_reward(10, 10, 39, 40, 0, W) == pytest.approx(1.0)
