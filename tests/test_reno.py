"""Tests for TCP Reno (M1.7): unit rules, and the sawtooth on a real link."""

import math

import pytest

from tcp_sim.cc.reno import Reno
from tcp_sim.simulator import LinkConfig, Simulator


def test_slow_start_adds_one_packet_per_ack():
    r = Reno(initial_cwnd=10)
    for i in range(5):
        r.on_ack(rtt_ms=40, now_ms=i)
    assert r.cwnd == 15


def test_congestion_avoidance_adds_about_one_packet_per_rtt():
    r = Reno(initial_cwnd=20)
    r.ssthresh = 10  # already past slow start
    before = r.cwnd
    for i in range(20):  # 20 ACKs = one window's worth
        r.on_ack(rtt_ms=40, now_ms=i)
    assert math.isclose(r.cwnd - before, 1.0, rel_tol=0.05)


def test_loss_halves_the_window():
    r = Reno(initial_cwnd=20)
    r.on_loss(now_ms=100)
    assert r.cwnd == 10
    assert r.ssthresh == 10


def test_second_loss_in_the_same_rtt_is_ignored():
    r = Reno(initial_cwnd=40)
    r.on_ack(rtt_ms=40, now_ms=0)  # sets min RTT to 40 ms
    r.on_loss(now_ms=100)
    cwnd_after_first = r.cwnd
    r.on_loss(now_ms=120)  # within 40 ms: same congestion event
    assert r.cwnd == cwnd_after_first


def test_loss_after_one_rtt_reduces_again():
    r = Reno(initial_cwnd=40)
    r.on_ack(rtt_ms=40, now_ms=0)
    r.on_loss(now_ms=100)
    after_first = r.cwnd  # 20.5 (41 after slow start, halved)
    r.on_loss(now_ms=150)  # more than 40 ms later: a new congestion event
    assert r.cwnd == pytest.approx(after_first / 2)


def test_window_never_drops_below_two_packets():
    r = Reno(initial_cwnd=2)
    r.on_loss(now_ms=0)
    assert r.cwnd == 2


def test_sawtooth_on_a_real_link():
    # 10 Mbps, one-way delay 20 ms, buffer about 1 BDP (33 packets).
    sim = Simulator(LinkConfig(bandwidth_mbps=10, buffer_packets=33, seed=3))
    sim.add_flow(Reno(), owd_ms=20)
    sim.run(20_000)
    history = [w for _, w in sim.stats[0].cwnd_history]

    # Find each big drop: the window falls by more than 30 percent in one tick.
    drops = []
    for i in range(1, len(history)):
        if history[i] < 0.7 * history[i - 1]:
            drops.append((history[i - 1], history[i]))

    assert len(drops) >= 3, "Reno should lose packets repeatedly on this link"
    # Each halving drops the window by about 2x (allowing for timing).
    for before, after in drops[1:]:  # skip the first, which is the slow-start overshoot
        assert 1.5 <= before / after <= 2.5
    # After the first loss, the peak sits near BDP + buffer (33 + 33 = 66).
    # The first peak (about 100) is slow-start overshoot: loss notices take
    # one RTT to arrive, so the window keeps growing in the meantime.
    first_drop_index = next(i for i in range(1, len(history))
                            if history[i] < 0.7 * history[i - 1])
    peak_after_first_drop = max(history[first_drop_index:])
    assert 55 <= peak_after_first_drop <= 80
