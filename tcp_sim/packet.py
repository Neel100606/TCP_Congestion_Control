"""Packet record used by the simulator.

A Packet only describes one packet. It has no behaviour: the queue, link and
sender decide what happens to it.
"""

from dataclasses import dataclass

# Every packet is the same size in this project (decision D2 in ROADMAP.md).
PACKET_SIZE_BYTES = 1500


@dataclass
class Packet:
    """One packet travelling from a sender to a receiver.

    Attributes:
        packet_id: unique number for this packet (used to match ACKs later).
        flow_id: which sender (flow) this packet belongs to.
        send_time_ms: simulated time (ms) when the sender transmitted it.
        size_bytes: packet size in bytes.
    """

    packet_id: int
    flow_id: int
    send_time_ms: int
    size_bytes: int = PACKET_SIZE_BYTES
