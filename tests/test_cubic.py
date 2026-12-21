"""Tests for TCP Cubic (M1.8): the formula, and the loss rule."""

import math

import pytest

from tcp_sim.cc.cubic import BETA, C, Cubic, cubic_k, cubic_window


def test_curve_is_at_w_max_when_t_equals_k():
    k = cubic_k(100)
    assert cubic_window(k, 100, k) == pytest.approx(100)


def test_curve_starts_at_beta_times_w_max():
    k = cubic_k(100)
    assert cubic_window(0.0, 100, k) == pytest.approx(BETA * 100)


def test_k_formula_matches_the_definition():
    w_max = 100
    assert cubic_k(w_max) == pytest.approx(math.cbrt(w_max * (1 - BETA) / C))


def test_loss_sets_window_to_beta_times_cwnd():
    cc = Cubic(initial_cwnd=100)
    cc.on_loss(now_ms=1000)
    assert cc.cwnd == pytest.approx(70)
    assert cc.w_max == 100


def test_window_climbs_back_towards_w_max_after_a_loss():
    cc = Cubic(initial_cwnd=100)
    cc.on_ack(rtt_ms=40, now_ms=0)  # sets min RTT
    cc.on_loss(now_ms=1000)
    k_ms = cc.k * 1000
    # Send ACKs for 2 seconds after the loss, spaced 1 ms apart.
    for t in range(1, 2001):
        cc.on_ack(rtt_ms=40, now_ms=1000 + t)
    # By then t > K, so the curve has passed W_max and cwnd is near it.
    assert 95 <= cc.cwnd <= 110
    assert cc.cwnd > 70


def test_cwnd_tracks_the_formula_during_recovery():
    cc = Cubic(initial_cwnd=100)
    cc.on_ack(rtt_ms=40, now_ms=0)
    cc.on_loss(now_ms=0)
    # Feed ACKs and compare the window with the formula at the same time.
    worst_gap = 0.0
    for t in range(1, 3001):
        cc.on_ack(rtt_ms=40, now_ms=t)
        target = cubic_window(t / 1000, 100, cc.k)
        if target > 75:  # ignore the very first moments
            worst_gap = max(worst_gap, abs(cc.cwnd - target) / target)
    # The per-ACK update follows the curve closely; allow a few percent.
    assert worst_gap < 0.05


def test_tcp_friendly_region_keeps_small_windows_growing_like_reno():
    # Small window, short RTT: the cubic curve is nearly flat, so the
    # Reno-equivalent estimate sets the pace.
    cc = Cubic(initial_cwnd=10)
    cc.on_loss(now_ms=0)  # cwnd = 7, W_max = 10
    assert cc.cwnd == pytest.approx(7)
    # Simulate 25 RTTs (1 s) with one ACK per packet in the window each RTT.
    now = 0
    for _ in range(25):
        now += 40
        for _ in range(int(cc.cwnd)):
            cc.on_ack(rtt_ms=40, now_ms=now)
    # Reno would add about ALPHA per RTT: 7 + 25 x 0.529 = 20.2.
    assert 17.5 <= cc.cwnd <= 22.5


def test_second_loss_within_an_rtt_is_ignored():
    cc = Cubic(initial_cwnd=100)
    cc.on_ack(rtt_ms=40, now_ms=0)
    cc.on_loss(now_ms=100)
    after_first = cc.cwnd
    cc.on_loss(now_ms=120)
    assert cc.cwnd == after_first
