"""Tests for tcp_sim.metrics (M1.9): hand-checked values."""

import math

import pytest

from tcp_sim.metrics import jain_index, percentile, throughput_mbps, window_summary
from tcp_sim.simulator import FlowStats


def test_throughput_of_1000_packets_in_1_second():
    # 1000 packets x 1500 bytes x 8 bits = 12 Mbit in 1 s.
    assert throughput_mbps(1000, 1000) == pytest.approx(12.0)


def test_throughput_over_zero_time_is_zero():
    assert throughput_mbps(10, 0) == 0.0


def test_p95_of_1_to_100():
    values = list(range(1, 101))
    assert percentile(values, 95) == pytest.approx(95.05)


def test_percentile_of_empty_list_is_nan():
    assert math.isnan(percentile([], 95))


def test_jain_index_equal_shares_is_one():
    assert jain_index([5, 5, 5]) == pytest.approx(1.0)


def test_jain_index_one_flow_takes_all_is_one_over_n():
    assert jain_index([1, 0]) == pytest.approx(0.5)
    assert jain_index([1, 0, 0, 0]) == pytest.approx(0.25)


def test_jain_index_for_3_and_1():
    # (3 + 1)^2 / (2 x (9 + 1)) = 16 / 20 = 0.8
    assert jain_index([3, 1]) == pytest.approx(0.8)


def test_jain_index_all_zero_is_one():
    assert jain_index([0, 0]) == 1.0


def test_window_summary_counts_and_delays():
    st = FlowStats(flow_id=0, owd_ms=20)
    # 4 packets sent at t=100..103, 3 acked with RTTs 40, 42, 50, 1 lost.
    st.sent_times = [100, 101, 102, 103]
    st.ack_times = [140, 143, 153]
    st.rtts = [40, 42, 50]
    st.loss_times = [150]
    s = window_summary(st, 0, 200, bandwidth_mbps=10)
    assert s["sent"] == 4
    assert s["delivered"] == 3
    assert s["lost"] == 1
    assert s["loss_rate"] == pytest.approx(0.25)
    assert s["mean_rtt_ms"] == pytest.approx((40 + 42 + 50) / 3)
    # Queue delay = RTT - base RTT (2 x 20 = 40 ms): 0, 2, 10.
    assert s["mean_queue_delay_ms"] == pytest.approx((0 + 2 + 10) / 3)
    assert s["throughput_mbps"] == pytest.approx(throughput_mbps(3, 200))
