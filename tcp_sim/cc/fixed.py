"""A window that never changes on its own (used for sanity tests and by the RL env).

The window is set from outside (by a test or by the RL agent), so on_ack and
on_loss do nothing.
"""

from tcp_sim.cc.base import CongestionControl


class FixedWindow(CongestionControl):
    def on_ack(self, rtt_ms: int, now_ms: int) -> None:
        self._observe_rtt(rtt_ms)

    def on_loss(self, now_ms: int) -> None:
        pass
