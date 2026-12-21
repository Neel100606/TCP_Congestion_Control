"""The simulator: one bottleneck, one or more flows (M1.5 and M1.10).

One call to step() is one 1 ms tick. The order inside a tick matters:

  1. Feedback due now reaches the senders (ACKs and loss notices).
  2. Packets that finish propagation reach the receiver; it sends ACKs back.
  3. The link serves packets from the queue; they start propagating.
  4. Each sender sends as many packets as its window allows.
  5. Record the queue length and cwnd, then advance the clock.

Loss handling (simplifications, documented on purpose):
  - Random loss and queue drops are both reported to the sender as a
    "loss" notice after 2 x one-way delay (about one RTT). Real TCP detects
    loss from duplicate ACKs or SACK, which is also about one RTT later.
  - ACKs and loss notices travel back with no queueing (pure delay).
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

from tcp_sim.clock import Clock
from tcp_sim.link import BottleneckLink, DelayLine, Feedback
from tcp_sim.loss import RandomLoss
from tcp_sim.packet import Packet
from tcp_sim.queue import DropTailQueue
from tcp_sim.sender import Sender


@dataclass
class LinkConfig:
    """The bottleneck's settings."""

    bandwidth_mbps: float = 10.0
    buffer_packets: int = 33  # about 1 BDP for 10 Mbps and 40 ms RTT
    loss_rate: float = 0.0    # random loss probability, 0 to 1
    seed: int = 0             # for reproducible random loss


@dataclass
class FlowStats:
    """Everything we record about one flow. Lists are in time order."""

    flow_id: int
    owd_ms: int                                   # one-way delay, each direction
    sent_times: List[int] = field(default_factory=list)
    ack_times: List[int] = field(default_factory=list)
    rtts: List[int] = field(default_factory=list)  # RTT of each ACK, aligned with ack_times
    loss_times: List[int] = field(default_factory=list)  # when loss notices arrived
    queue_drops: int = 0
    random_drops: int = 0
    cwnd_history: List[Tuple[int, float]] = field(default_factory=list)


class Simulator:
    """Runs the bottleneck, the flows and the reverse path."""

    def __init__(self, cfg: LinkConfig) -> None:
        self.cfg = cfg
        self.clock = Clock()
        self.queue = DropTailQueue(cfg.buffer_packets)
        self.link = BottleneckLink(cfg.bandwidth_mbps, self.queue)
        self.loss = RandomLoss(cfg.loss_rate, np.random.default_rng(cfg.seed))
        self._forward = DelayLine()   # packets travelling to the receiver
        self._feedback = DelayLine()  # ACKs and loss notices travelling back
        self.senders: Dict[int, Sender] = {}
        self.stats: Dict[int, FlowStats] = {}
        self.queue_history: List[int] = []  # queue length at every tick
        self._next_packet_id = 0

    @property
    def now_ms(self) -> int:
        return self.clock.now_ms

    def add_flow(self, cc, owd_ms: int, start_ms: int = 0) -> int:
        """Add a sender using congestion control `cc`. Returns its flow id."""
        if owd_ms < 1:
            raise ValueError("one-way delay must be at least 1 ms")
        flow_id = len(self.senders)
        self.senders[flow_id] = Sender(flow_id, cc, start_ms)
        self.stats[flow_id] = FlowStats(flow_id=flow_id, owd_ms=owd_ms)
        return flow_id

    def run(self, duration_ms: int) -> None:
        """Advance the simulation by `duration_ms` ticks."""
        for _ in range(duration_ms):
            self.step()

    def step(self) -> None:
        now = self.clock.now_ms

        # 1. Feedback reaches the senders.
        for fb in self._feedback.pop_due(now):
            self._handle_feedback(fb, now)

        # 2. Packets reach the receiver, which ACKs them.
        for pkt in self._forward.pop_due(now):
            owd = self.stats[pkt.flow_id].owd_ms
            self._feedback.push(now + owd,
                                Feedback("ack", pkt.flow_id, pkt.send_time_ms))

        # 3. The link serves the queue; served packets start propagating.
        for pkt in self.link.serve():
            owd = self.stats[pkt.flow_id].owd_ms
            self._forward.push(now + owd, pkt)

        # 4. Senders send what their windows allow.
        for flow_id, sender in self.senders.items():
            for _ in range(sender.packets_to_send(now)):
                pkt = Packet(packet_id=self._next_packet_id,
                             flow_id=flow_id, send_time_ms=now)
                self._next_packet_id += 1
                sender.on_sent()
                self.stats[flow_id].sent_times.append(now)
                self._inject(pkt, now)

        # 5. Record and advance time.
        for flow_id, sender in self.senders.items():
            self.stats[flow_id].cwnd_history.append((now, sender.cc.cwnd))
        self.queue_history.append(len(self.queue))
        self.clock.advance()

    def _inject(self, pkt: Packet, now: int) -> None:
        """A new packet enters the network: random loss first, then the queue."""
        st = self.stats[pkt.flow_id]
        if self.loss.should_drop():
            st.random_drops += 1
            self._schedule_loss_notice(pkt, now)
            return
        if not self.queue.enqueue(pkt):
            st.queue_drops += 1
            self._schedule_loss_notice(pkt, now)

    def _schedule_loss_notice(self, pkt: Packet, now: int) -> None:
        owd = self.stats[pkt.flow_id].owd_ms
        self._feedback.push(now + 2 * owd,  # about one RTT later
                            Feedback("loss", pkt.flow_id, pkt.send_time_ms))

    def _handle_feedback(self, fb: Feedback, now: int) -> None:
        rtt = self.senders[fb.flow_id].on_feedback(fb, now)
        st = self.stats[fb.flow_id]
        if fb.kind == "ack":
            st.ack_times.append(now)
            st.rtts.append(rtt)
        else:
            st.loss_times.append(now)
