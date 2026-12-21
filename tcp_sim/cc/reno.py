"""TCP Reno: AIMD with slow start (M1.7).

- Slow start: cwnd grows by 1 packet per ACK (doubles every RTT) until
  cwnd reaches ssthresh.
- Congestion avoidance: cwnd grows by 1/cwnd per ACK (about 1 packet per RTT).
- On loss: ssthresh = cwnd / 2, and cwnd = ssthresh (multiplicative decrease).

This gives the sawtooth: slow additive growth, then a halving at each loss.
"""

import math

from tcp_sim.cc.base import CongestionControl


class Reno(CongestionControl):
    def __init__(self, initial_cwnd: float = 10.0) -> None:
        super().__init__(initial_cwnd)
        self.ssthresh = math.inf  # no limit until the first loss

    def on_ack(self, rtt_ms: int, now_ms: int) -> None:
        self._observe_rtt(rtt_ms)
        if self.cwnd < self.ssthresh:
            self.cwnd += 1.0          # slow start
        else:
            self.cwnd += 1.0 / self.cwnd  # congestion avoidance

    def on_loss(self, now_ms: int) -> None:
        if not self._may_reduce(now_ms):
            return  # already reduced in this round trip
        self.ssthresh = max(self.cwnd / 2.0, 2.0)
        self.cwnd = self.ssthresh
        self._mark_reduction(now_ms)
