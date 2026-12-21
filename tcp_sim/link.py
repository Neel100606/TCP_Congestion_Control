"""Bottleneck link and delay lines (M1.3).

BottleneckLink takes packets out of the drop-tail queue at the link's speed.
DelayLine holds items (packets or feedback) until their due time.
"""

import heapq
import itertools
from dataclasses import dataclass
from typing import Any, List

from tcp_sim.packet import PACKET_SIZE_BYTES, Packet
from tcp_sim.queue import DropTailQueue


def packets_per_ms(bandwidth_mbps: float) -> float:
    """How many full-size packets the link can send in one 1 ms tick.

    Example: 10 Mbps is 10,000,000 bits/s. A 1500-byte packet is 12,000 bits,
    so the link sends 10e6 / 12000 = 833.3 packets/s = 0.833 packets per ms.
    """
    packets_per_second = bandwidth_mbps * 1e6 / (PACKET_SIZE_BYTES * 8)
    return packets_per_second / 1000.0


class BottleneckLink:
    """Serves packets from the queue at a fixed rate.

    A fractional "credit" carries the leftover part of a packet between ticks,
    so a link of 0.833 packets/ms sends 5 packets in every 6 ms, on average.
    Credit is not banked while the queue is empty: an idle link does not
    save up capacity to send a burst later.
    """

    def __init__(self, bandwidth_mbps: float, queue: DropTailQueue) -> None:
        if bandwidth_mbps <= 0:
            raise ValueError(f"bandwidth must be > 0, got {bandwidth_mbps}")
        self.bandwidth_mbps = bandwidth_mbps
        self.rate = packets_per_ms(bandwidth_mbps)  # packets per tick
        self.queue = queue
        self._credit = 0.0

    def serve(self) -> List[Packet]:
        """Called once per tick. Returns the packets that finish sending now."""
        if len(self.queue) == 0:
            self._credit = 0.0  # do not bank unused capacity
            return []
        self._credit += self.rate
        served: List[Packet] = []
        while self._credit >= 1.0 and len(self.queue) > 0:
            served.append(self.queue.dequeue())
            self._credit -= 1.0
        if len(self.queue) == 0:
            self._credit = 0.0
        return served


class DelayLine:
    """Holds items and releases each one at its due time (propagation delay)."""

    def __init__(self) -> None:
        self._heap: list = []
        self._order = itertools.count()  # keeps insertion order for equal times

    def push(self, due_ms: int, item: Any) -> None:
        heapq.heappush(self._heap, (due_ms, next(self._order), item))

    def pop_due(self, now_ms: int) -> List[Any]:
        """Remove and return every item whose due time is <= now_ms."""
        due = []
        while self._heap and self._heap[0][0] <= now_ms:
            due.append(heapq.heappop(self._heap)[2])
        return due

    def __len__(self) -> int:
        return len(self._heap)


@dataclass
class Feedback:
    """Information the sender receives back over the reverse path.

    kind: "ack" (packet arrived) or "loss" (packet was dropped; the sender is
          told about it after about one RTT, see simulator.py).
    """

    kind: str
    flow_id: int
    send_time_ms: int
