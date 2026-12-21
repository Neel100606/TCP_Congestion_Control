"""Tests for tcp_sim.link: service rate and delay line (M1.3)."""

import pytest

from tcp_sim.link import BottleneckLink, DelayLine, packets_per_ms
from tcp_sim.packet import Packet
from tcp_sim.queue import DropTailQueue


def pkt(i: int) -> Packet:
    return Packet(packet_id=i, flow_id=0, send_time_ms=0)


def test_rate_for_10_mbps_is_about_0_833_packets_per_ms():
    assert packets_per_ms(10) == pytest.approx(0.8333, abs=1e-4)


def test_rate_scales_with_bandwidth():
    assert packets_per_ms(100) == pytest.approx(10 * packets_per_ms(10))


def test_empty_queue_serves_nothing():
    link = BottleneckLink(10, DropTailQueue(10))
    for _ in range(10):
        assert link.serve() == []


def test_one_packet_is_served_after_the_transmission_time():
    # At 0.833 packets/ms the first packet finishes on the 2nd tick (~1.2 ms).
    q = DropTailQueue(10)
    link = BottleneckLink(10, q)
    q.enqueue(pkt(1))
    ticks = [link.serve() for _ in range(3)]
    assert ticks[0] == []
    assert [p.packet_id for p in ticks[1]] == [1]


def test_saturated_link_serves_at_its_rate():
    q = DropTailQueue(10_000)
    link = BottleneckLink(10, q)
    served = 0
    for i in range(10_000):
        q.enqueue(pkt(i))  # keep the queue never empty
        served += len(link.serve())
    # 10,000 ms at 0.8333 packets/ms = 8333 packets (within 1 packet).
    assert abs(served - 8333) <= 1


def test_fractional_rate_carries_credit():
    # 6 Mbps = 0.5 packets/ms: exactly one packet every second tick.
    q = DropTailQueue(100)
    link = BottleneckLink(6, q)
    for i in range(20):
        q.enqueue(pkt(i))
    served_per_tick = [len(link.serve()) for _ in range(10)]
    assert served_per_tick == [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]


def test_idle_link_does_not_bank_capacity():
    q = DropTailQueue(100)
    link = BottleneckLink(10, q)
    for _ in range(100):
        link.serve()  # idle for 100 ms
    for i in range(5):
        q.enqueue(pkt(i))
    # Only the normal rate applies: no burst of 5 packets on the first tick.
    assert len(link.serve()) <= 1


def test_zero_bandwidth_is_rejected():
    with pytest.raises(ValueError):
        BottleneckLink(0, DropTailQueue(10))


def test_delay_line_releases_items_when_due():
    line = DelayLine()
    line.push(5, "b")
    line.push(3, "a")
    assert line.pop_due(2) == []
    assert line.pop_due(3) == ["a"]
    assert line.pop_due(4) == []
    assert line.pop_due(10) == ["b"]
    assert len(line) == 0


def test_delay_line_keeps_order_for_equal_due_times():
    line = DelayLine()
    line.push(7, "first")
    line.push(7, "second")
    assert line.pop_due(7) == ["first", "second"]
