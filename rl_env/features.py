"""Observation features built from one monitor interval (M1.12).

The agent acts once per monitor interval (MI), which lasts about one RTT.
After each MI we compute six features, all scale-free (ratios or
dimensionless numbers), so one policy can work on a 1 Mbps and a 100 Mbps
link. The agent sees the last `history_len` MIs, oldest first.

Features:
  0 throughput_ratio : this MI's throughput / previous MI's throughput.
  1 latency_ratio    : mean RTT / lowest mean RTT seen so far (>= 1).
  2 latency_gradient : change in mean RTT over the MI, divided by the lowest
                       RTT. Positive means a queue is building.
  3 loss_rate        : lost packets / sent packets.
  4 sending_ratio    : sent packets / delivered packets (capped), scaled to 0..1.
  5 prev_action      : the multiplier the agent applied in the previous MI.
"""

from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

from tcp_sim.packet import PACKET_SIZE_BYTES

FEATURE_NAMES = (
    "throughput_ratio",
    "latency_ratio",
    "latency_gradient",
    "loss_rate",
    "sending_ratio",
    "prev_action",
)
NUM_FEATURES = len(FEATURE_NAMES)


@dataclass
class MonitorInterval:
    """Raw counts for one MI. mean_rtt_ms is None if no ACK arrived."""

    duration_ms: int
    sent: int
    delivered: int
    lost: int
    mean_rtt_ms: Optional[float]


class FeatureBuilder:
    def __init__(self, history_len: int = 10) -> None:
        if history_len < 1:
            raise ValueError("history_len must be >= 1")
        self.history_len = history_len
        self.reset()

    def reset(self) -> None:
        self._rows = deque([np.zeros(NUM_FEATURES)] * self.history_len,
                           maxlen=self.history_len)
        self._prev_throughput: Optional[float] = None
        self._prev_rtt: Optional[float] = None
        self._min_rtt: Optional[float] = None

    def update(self, mi: MonitorInterval, prev_action: float) -> np.ndarray:
        """Add one MI's features to the history and return the observation."""
        # Throughput in Mbps for this MI.
        thr = mi.delivered * PACKET_SIZE_BYTES * 8 / (mi.duration_ms / 1000.0) / 1e6
        if self._prev_throughput and self._prev_throughput > 0:
            thr_ratio = thr / self._prev_throughput
        else:
            thr_ratio = 1.0  # no previous MI to compare with
        self._prev_throughput = thr

        if mi.mean_rtt_ms is None:
            rtt_ratio, gradient = 1.0, 0.0  # nothing measured this MI
        else:
            rtt = mi.mean_rtt_ms
            if self._min_rtt is None or rtt < self._min_rtt:
                self._min_rtt = rtt
            rtt_ratio = rtt / self._min_rtt
            if self._prev_rtt is None:
                gradient = 0.0
            else:
                gradient = (rtt - self._prev_rtt) / self._min_rtt
            self._prev_rtt = rtt

        loss_rate = mi.lost / mi.sent if mi.sent > 0 else 0.0
        sending_ratio = min(mi.sent / max(mi.delivered, 1), 10.0) / 10.0

        row = np.array([
            np.clip(thr_ratio, 0.0, 10.0),
            np.clip(rtt_ratio, 1.0, 10.0),
            np.clip(gradient, -1.0, 1.0),
            np.clip(loss_rate, 0.0, 1.0),
            sending_ratio,
            prev_action,
        ], dtype=float)
        self._rows.append(row)
        return self.observation()

    def observation(self) -> np.ndarray:
        """The last `history_len` rows, oldest first, flattened."""
        return np.concatenate(list(self._rows))
