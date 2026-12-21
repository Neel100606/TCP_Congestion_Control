"""Physical sanity checks for the simulator with a fixed window (M1.6).

Link: 10 Mbps, one-way delay 20 ms (base RTT 40 ms), buffer 33 packets.
BDP = 0.833 packets/ms x 40 ms = 33.3 packets, so the buffer is about 1 BDP.

Regimes for a fixed window W:
  (a) W < BDP:              link underused, RTT is the base RTT, no queue.
  (b) BDP < W < BDP+buffer: link full, queue = W - BDP, no loss after start-up.
  (c) W > BDP+buffer:       queue overflows, packets are dropped.

Each run warms up for 2 s, then measures for 10 s.
"""

from tcp_sim.cc.fixed import FixedWindow
from tcp_sim.metrics import window_summary
from tcp_sim.simulator import LinkConfig, Simulator

BW = 10.0
OWD = 20
BUFFER = 33
WARM_MS = 2000
END_MS = 12000


def run_fixed(window: float):
    sim = Simulator(LinkConfig(bandwidth_mbps=BW, buffer_packets=BUFFER, seed=1))
    sim.add_flow(FixedWindow(window), owd_ms=OWD)
    sim.run(END_MS)
    return sim


def test_a_window_below_bdp_gives_base_rtt_and_no_queue():
    sim = run_fixed(10)
    s = window_summary(sim.stats[0], WARM_MS, END_MS, BW)
    # Base RTT is 40 ms; one packet's sending time adds about 1 ms.
    assert 40 <= s["mean_rtt_ms"] <= 43
    assert s["loss_rate"] == 0.0
    # The queue sample is taken after senders act, so a packet that has just
    # arrived counts. Two packets at most, and almost always zero.
    queue_after_warmup = sim.queue_history[WARM_MS:]
    assert max(queue_after_warmup) <= 2
    assert sum(queue_after_warmup) / len(queue_after_warmup) < 0.5
    # Throughput = W / RTT: 10 packets per ~41 ms.
    expected = 10 / s["mean_rtt_ms"] * 1000 * 1500 * 8 / 1e6
    assert abs(s["throughput_mbps"] - expected) < 0.2


def test_b_window_between_bdp_and_bdp_plus_buffer_fills_link_with_queue():
    window = 43  # BDP (33.3) + 10
    sim = run_fixed(window)
    s = window_summary(sim.stats[0], WARM_MS, END_MS, BW)
    assert s["utilisation"] > 0.97
    # No drops once the start-up burst is over.
    assert s["loss_rate"] == 0.0
    queue_after_warmup = sim.queue_history[WARM_MS:]
    # Steady queue is about W - BDP = 9.7 packets.
    mean_queue = sum(queue_after_warmup) / len(queue_after_warmup)
    assert 7 <= mean_queue <= 12


def test_c_window_above_bdp_plus_buffer_causes_loss():
    sim = run_fixed(80)  # BDP + buffer = 66
    s = window_summary(sim.stats[0], WARM_MS, END_MS, BW)
    assert s["loss_rate"] > 0.0
    assert max(sim.queue_history) == BUFFER  # the buffer really is full
