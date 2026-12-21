"""The interface every congestion control algorithm follows (M1.7).

A congestion control object has:
  - cwnd: the congestion window in packets (a float; the sender uses int(cwnd)).
  - on_ack(rtt_ms, now_ms): called for every ACK.
  - on_loss(now_ms): called for every loss notice.

Real TCP reduces its window at most once per round trip, even if many packets
are lost in that round trip. `_may_reduce` implements that rule.
"""

from abc import ABC, abstractmethod
from typing import Optional


class CongestionControl(ABC):
    def __init__(self, initial_cwnd: float = 10.0) -> None:
        self.cwnd = float(initial_cwnd)
        self.min_rtt_ms: Optional[int] = None
        self._last_reduction_ms: Optional[int] = None

    def _observe_rtt(self, rtt_ms: int) -> None:
        if self.min_rtt_ms is None or rtt_ms < self.min_rtt_ms:
            self.min_rtt_ms = rtt_ms

    def _may_reduce(self, now_ms: int) -> bool:
        """True if at least one RTT has passed since the last reduction."""
        if self._last_reduction_ms is None or self.min_rtt_ms is None:
            return True
        return now_ms - self._last_reduction_ms >= self.min_rtt_ms

    def _mark_reduction(self, now_ms: int) -> None:
        self._last_reduction_ms = now_ms

    @abstractmethod
    def on_ack(self, rtt_ms: int, now_ms: int) -> None:
        """Update cwnd after one ACK."""

    @abstractmethod
    def on_loss(self, now_ms: int) -> None:
        """Update cwnd after one loss notice."""
