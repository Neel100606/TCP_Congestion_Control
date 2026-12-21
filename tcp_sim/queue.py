"""Drop-tail FIFO queue: the bottleneck router's buffer.

Packets wait here when they arrive faster than the link can send them.

- FIFO: packets leave in the order they arrived.
- Drop-tail: if the buffer is full, the NEW packet is dropped. Packets
  already waiting are never removed.
"""

from collections import deque
from typing import Optional

from tcp_sim.packet import Packet


class DropTailQueue:
    """A bounded FIFO buffer that drops newly arriving packets when full.

    Attributes:
        capacity: maximum number of packets the buffer can hold.
        accepted: total packets that were stored (not dropped).
        drops: total packets that were dropped because the buffer was full.
    """

    def __init__(self, capacity: int) -> None:
        if capacity < 0:
            raise ValueError(f"capacity must be >= 0, got {capacity}")
        self.capacity = capacity
        self._packets: deque[Packet] = deque()
        self.accepted = 0
        self.drops = 0

    def __len__(self) -> int:
        """Number of packets currently waiting in the buffer."""
        return len(self._packets)

    def is_full(self) -> bool:
        return len(self._packets) >= self.capacity

    def enqueue(self, pkt: Packet) -> bool:
        """Try to store `pkt` at the back of the queue.

        Returns:
            True if the packet was stored, False if it was dropped (buffer full).
        """
        if self.is_full():
            self.drops += 1
            return False
        self._packets.append(pkt)
        self.accepted += 1
        return True

    def dequeue(self) -> Optional[Packet]:
        """Remove and return the packet at the front, or None if empty."""
        if not self._packets:
            return None
        return self._packets.popleft()
