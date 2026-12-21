"""Metrics computed from the simulator's recorded lists (M1.9).

All functions use a time window [start_ms, end_ms) so we can skip warm-up.
Delay is reported two ways:
  - rtt: the measured round-trip time of each ACK.
  - queue delay: rtt minus the base RTT (2 x one-way delay). This is the time
    packets spent waiting in the bottleneck queue (plus about 1 ms of sending).
"""

from typing import Dict, Sequence

import numpy as np

from tcp_sim.packet import PACKET_SIZE_BYTES
from tcp_sim.simulator import FlowStats


def throughput_mbps(num_packets: int, duration_ms: int,
                    size_bytes: int = PACKET_SIZE_BYTES) -> float:
    if duration_ms <= 0:
        return 0.0
    bits = num_packets * size_bytes * 8
    return bits / (duration_ms / 1000.0) / 1e6


def percentile(values: Sequence[float], q: float) -> float:
    """q in [0, 100]. Returns NaN for an empty list (nothing to report)."""
    if len(values) == 0:
        return float("nan")
    return float(np.percentile(np.asarray(values, dtype=float), q))


def jain_index(values: Sequence[float]) -> float:
    """Jain's fairness index: (sum x)^2 / (n * sum x^2).

    1.0 means all values are equal. 1/n means one flow gets everything.
    If every value is zero, nobody gets anything, so we return 1.0.
    """
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        raise ValueError("jain_index needs at least one value")
    sum_sq = float(np.sum(x * x))
    if sum_sq == 0.0:
        return 1.0
    return float(np.sum(x) ** 2 / (x.size * sum_sq))


def window_summary(st: FlowStats, start_ms: int, end_ms: int,
                   bandwidth_mbps: float) -> Dict[str, float]:
    """Summary of one flow over [start_ms, end_ms).

    Loss rate uses packets sent and loss notices in the window. Notices arrive
    about one RTT after the drop, so this is a close approximation.
    """
    duration = end_ms - start_ms
    sent = sum(start_ms <= t < end_ms for t in st.sent_times)
    delivered = sum(start_ms <= t < end_ms for t in st.ack_times)
    lost = sum(start_ms <= t < end_ms for t in st.loss_times)
    rtts = [r for t, r in zip(st.ack_times, st.rtts) if start_ms <= t < end_ms]
    base_rtt = 2 * st.owd_ms  # propagation-only RTT
    queue_delays = [r - base_rtt for r in rtts]

    thr = throughput_mbps(delivered, duration)
    return {
        "throughput_mbps": thr,
        "utilisation": thr / bandwidth_mbps,
        "mean_rtt_ms": float(np.mean(rtts)) if rtts else float("nan"),
        "p95_rtt_ms": percentile(rtts, 95),
        "mean_queue_delay_ms": float(np.mean(queue_delays)) if queue_delays else float("nan"),
        "p95_queue_delay_ms": percentile(queue_delays, 95),
        "loss_rate": lost / sent if sent else 0.0,
        "sent": sent,
        "delivered": delivered,
        "lost": lost,
    }
