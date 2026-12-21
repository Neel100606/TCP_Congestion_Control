"""Tests for tcp_sim.sender.Sender (M1.5)."""

from tcp_sim.cc.base import CongestionControl
from tcp_sim.cc.fixed import FixedWindow
from tcp_sim.link import Feedback
from tcp_sim.sender import Sender


class RecordingCC(CongestionControl):
    """Counts the calls it receives, so we can check the sender calls it."""

    def __init__(self, cwnd: float) -> None:
        super().__init__(cwnd)
        self.acks = []
        self.losses = []

    def on_ack(self, rtt_ms, now_ms):
        self.acks.append((rtt_ms, now_ms))

    def on_loss(self, now_ms):
        self.losses.append(now_ms)


def test_sender_fills_its_window_and_no_more():
    s = Sender(0, FixedWindow(3))
    assert s.packets_to_send(0) == 3
    for _ in range(3):
        s.on_sent()
    assert s.packets_to_send(0) == 0  # window is full


def test_ack_frees_one_slot_and_reports_rtt():
    cc = RecordingCC(2)
    s = Sender(0, cc)
    s.on_sent()
    s.on_sent()
    rtt = s.on_feedback(Feedback("ack", 0, send_time_ms=10), now_ms=50)
    assert rtt == 40
    assert s.inflight == 1
    assert cc.acks == [(40, 50)]
    assert s.packets_to_send(50) == 1


def test_loss_frees_a_slot_and_tells_congestion_control():
    cc = RecordingCC(2)
    s = Sender(0, cc)
    s.on_sent()
    rtt = s.on_feedback(Feedback("loss", 0, send_time_ms=10), now_ms=50)
    assert rtt is None
    assert s.inflight == 0
    assert cc.losses == [50]


def test_inflight_never_exceeds_window_during_a_run():
    s = Sender(0, FixedWindow(5))
    for t in range(100):
        for _ in range(s.packets_to_send(t)):
            s.on_sent()
        assert s.inflight <= 5
        # ACK the oldest packet every 3 ms, as if the network were slow.
        if t % 3 == 0 and s.inflight > 0:
            s.on_feedback(Feedback("ack", 0, send_time_ms=t), now_ms=t)


def test_sender_waits_until_its_start_time():
    s = Sender(0, FixedWindow(4), start_ms=100)
    assert s.packets_to_send(99) == 0
    assert s.packets_to_send(100) == 4


def test_feedback_with_nothing_in_flight_is_an_error():
    import pytest

    s = Sender(0, FixedWindow(4))
    with pytest.raises(RuntimeError):
        s.on_feedback(Feedback("ack", 0, send_time_ms=0), now_ms=1)
