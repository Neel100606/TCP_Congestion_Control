"""Window-based sender (M1.5).

The sender keeps at most `cwnd` packets unacknowledged ("in flight").
When an ACK or loss notice comes back, one slot frees up and the simulator
can send a new packet. This is ACK clocking.
"""

from typing import Optional

from tcp_sim.link import Feedback


class Sender:
    """One flow's sender. Congestion control is a separate object (`cc`)."""

    def __init__(self, flow_id: int, cc, start_ms: int = 0) -> None:
        self.flow_id = flow_id
        self.cc = cc  # any object with .cwnd, .on_ack(), .on_loss()
        self.start_ms = start_ms
        self.inflight = 0

    def packets_to_send(self, now_ms: int) -> int:
        """How many new packets may be sent right now."""
        if now_ms < self.start_ms:
            return 0
        window = max(1, int(self.cc.cwnd))  # at least one packet in flight
        return max(0, window - self.inflight)

    def on_sent(self) -> None:
        self.inflight += 1

    def on_feedback(self, fb: Feedback, now_ms: int) -> Optional[int]:
        """Handle an ACK or loss notice. Returns the RTT for an ACK, else None."""
        if self.inflight <= 0:
            raise RuntimeError("feedback received with nothing in flight")
        self.inflight -= 1
        if fb.kind == "ack":
            rtt_ms = now_ms - fb.send_time_ms
            self.cc.on_ack(rtt_ms, now_ms)
            return rtt_ms
        if fb.kind == "loss":
            self.cc.on_loss(now_ms)
            return None
        raise ValueError(f"unknown feedback kind: {fb.kind}")
