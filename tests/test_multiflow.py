"""Two flows sharing one bottleneck (M1.10)."""

from tcp_sim.cc.reno import Reno
from tcp_sim.metrics import jain_index, window_summary
from tcp_sim.simulator import LinkConfig, Simulator


def test_two_identical_reno_flows_share_the_link_fairly():
    sim = Simulator(LinkConfig(bandwidth_mbps=10, buffer_packets=33, seed=5))
    sim.add_flow(Reno(), owd_ms=20)
    sim.add_flow(Reno(), owd_ms=20)
    sim.run(60_000)

    # Measure after the first 30 s, so start-up effects are excluded.
    shares = [window_summary(sim.stats[f], 30_000, 60_000, 10)["throughput_mbps"]
              for f in (0, 1)]
    assert jain_index(shares) > 0.95
    # Together they should use most of the link.
    assert sum(shares) > 0.9 * 10


def test_flows_share_one_queue():
    sim = Simulator(LinkConfig(bandwidth_mbps=10, buffer_packets=33, seed=5))
    sim.add_flow(Reno(), owd_ms=20)
    sim.add_flow(Reno(), owd_ms=20)
    sim.run(5_000)
    # Both flows' packets are counted in the same queue, which never exceeds 33.
    assert max(sim.queue_history) <= 33
    assert sim.stats[0].sent_times and sim.stats[1].sent_times
