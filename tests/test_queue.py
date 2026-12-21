"""Tests for tcp_sim.queue.DropTailQueue (M1.2)."""

import pytest

from tcp_sim.packet import Packet
from tcp_sim.queue import DropTailQueue


def make_pkt(i: int) -> Packet:
    return Packet(packet_id=i, flow_id=0, send_time_ms=0)


def test_new_queue_is_empty():
    q = DropTailQueue(capacity=3)
    assert len(q) == 0
    assert q.dequeue() is None


def test_fifo_order_is_kept():
    q = DropTailQueue(capacity=10)
    for i in range(5):
        assert q.enqueue(make_pkt(i)) is True
    out = [q.dequeue().packet_id for _ in range(5)]
    assert out == [0, 1, 2, 3, 4]


def test_full_queue_drops_the_new_packet():
    q = DropTailQueue(capacity=2)
    assert q.enqueue(make_pkt(1)) is True
    assert q.enqueue(make_pkt(2)) is True
    assert q.is_full()
    # Third packet arrives while full: it is the one dropped.
    assert q.enqueue(make_pkt(3)) is False
    assert q.drops == 1
    # The packets already waiting are untouched, in order.
    assert q.dequeue().packet_id == 1
    assert q.dequeue().packet_id == 2
    assert q.dequeue() is None


def test_space_frees_up_after_dequeue():
    q = DropTailQueue(capacity=1)
    assert q.enqueue(make_pkt(1)) is True
    assert q.enqueue(make_pkt(2)) is False  # full, dropped
    q.dequeue()
    assert q.enqueue(make_pkt(3)) is True   # space again
    assert q.drops == 1


def test_drop_counter_counts_every_drop():
    q = DropTailQueue(capacity=2)
    for i in range(10):
        q.enqueue(make_pkt(i))
    assert q.accepted == 2
    assert q.drops == 8


def test_conservation_every_packet_is_accounted_for():
    # Packets offered = accepted + dropped.
    # Packets accepted = dequeued + still waiting.
    q = DropTailQueue(capacity=4)
    offered = 0
    dequeued = 0
    for i in range(30):
        q.enqueue(make_pkt(i))
        offered += 1
        if i % 3 == 0:  # the link takes a packet out now and then
            if q.dequeue() is not None:
                dequeued += 1
    assert offered == q.accepted + q.drops
    assert q.accepted == dequeued + len(q)


def test_zero_capacity_drops_everything():
    q = DropTailQueue(capacity=0)
    assert q.enqueue(make_pkt(1)) is False
    assert q.drops == 1
    assert len(q) == 0


def test_negative_capacity_is_rejected():
    with pytest.raises(ValueError):
        DropTailQueue(capacity=-1)
