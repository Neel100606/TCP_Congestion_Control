"""TCP Cubic (M1.8), core rules only.

After a loss at window W_max:
  - cwnd drops to beta * W_max (beta = 0.7).
  - Then cwnd follows   W(t) = C * (t - K)^3 + W_max
    where t is seconds since the loss and K = cbrt(W_max * (1 - beta) / C).

The curve is flat near W_max (careful probing) and grows fast far from it.
Because it depends on elapsed time, not on RTT per ACK, Cubic is less
RTT-biased than Reno.

TCP-friendly region (RFC 8312): Cubic never grows slower than Reno would.
We track a Reno-style estimate W_est that grows by ALPHA packets per RTT,
and use max(cubic target, W_est). This matters on short-RTT, small-window
links, where the cubic curve is flat for a long time.

Simplification (not implemented): fast convergence.
Before the first loss, Cubic uses slow start, like Reno.
"""

import math
from typing import Optional

from tcp_sim.cc.base import CongestionControl

C = 0.4      # scaling constant (packets / second^3)
BETA = 0.7   # window fraction kept after a loss
# Growth per RTT of the Reno-equivalent estimate (RFC 8312 section 4.2).
ALPHA = 3 * (1 - BETA) / (1 + BETA)  # about 0.529


def cubic_k(w_max: float) -> float:
    """Seconds from a loss until the curve is back at w_max."""
    return math.cbrt(w_max * (1.0 - BETA) / C)


def cubic_window(t_s: float, w_max: float, k: float) -> float:
    """The cubic target window t_s seconds after the loss."""
    return C * (t_s - k) ** 3 + w_max


class Cubic(CongestionControl):
    def __init__(self, initial_cwnd: float = 10.0) -> None:
        super().__init__(initial_cwnd)
        self.w_max: Optional[float] = None  # window just before the last loss
        self.k: float = 0.0
        self.epoch_ms: int = 0              # time of the last loss
        self.w_est: float = 0.0             # Reno-equivalent window (friendly region)

    def on_ack(self, rtt_ms: int, now_ms: int) -> None:
        self._observe_rtt(rtt_ms)
        if self.w_max is None:
            self.cwnd += 1.0  # slow start until the first loss
            return
        # Reno-equivalent growth: ALPHA packets per RTT, i.e. ALPHA / cwnd per ACK
        # when about cwnd ACKs arrive per RTT.
        self.w_est += ALPHA / self.cwnd
        t_s = (now_ms - self.epoch_ms) / 1000.0
        target = max(cubic_window(t_s, self.w_max, self.k), self.w_est)
        if target > self.cwnd:
            # Move cwnd towards the target, by about the gap per ACK.
            self.cwnd += (target - self.cwnd) / self.cwnd

    def on_loss(self, now_ms: int) -> None:
        if not self._may_reduce(now_ms):
            return
        self.w_max = self.cwnd
        self.cwnd = max(self.cwnd * BETA, 2.0)
        self.k = cubic_k(self.w_max)
        self.epoch_ms = now_ms
        self.w_est = self.cwnd  # Reno-equivalent starts at the reduced window
        self._mark_reduction(now_ms)
