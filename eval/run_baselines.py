"""Run Reno and Cubic over a small grid of links (M1.14).

Usage (from the project folder):
    python -m eval.run_baselines

Writes:
    experiments/baselines.csv
    experiments/baselines_utilisation_vs_queue_delay.png

Each run: 20 s of simulated time. Results are measured after a 5 s warm-up.
The grid is small (48 runs), so this takes well under a minute.
"""

import csv
import itertools
import os
from typing import Dict, List

from eval.plots import plot_utilisation_vs_queue_delay
from tcp_sim.cc.base import CongestionControl
from tcp_sim.cc.cubic import Cubic
from tcp_sim.cc.reno import Reno
from tcp_sim.link import packets_per_ms
from tcp_sim.metrics import window_summary
from tcp_sim.simulator import LinkConfig, Simulator

ALGORITHMS = {"reno": Reno, "cubic": Cubic}
BANDWIDTHS_MBPS = [10, 50]
ONE_WAY_DELAYS_MS = [10, 50]          # base RTT = 20 ms or 100 ms
BUFFERS_IN_BDP = [0.5, 1.0, 5.0]
LOSS_RATES = [0.0, 0.01]
SEED = 1
DURATION_MS = 20_000
WARMUP_MS = 5_000
OUT_DIR = "experiments"


def buffer_packets_for(bandwidth_mbps: float, owd_ms: int, buffer_bdp: float) -> int:
    """Buffer size in packets = (multiple of BDP) x BDP, at least 1 packet."""
    bdp_packets = packets_per_ms(bandwidth_mbps) * 2 * owd_ms
    return max(1, round(buffer_bdp * bdp_packets))


def run_one(name: str, bandwidth_mbps: float, owd_ms: int,
            buffer_bdp: float, loss_rate: float) -> Dict:
    buffer_pkts = buffer_packets_for(bandwidth_mbps, owd_ms, buffer_bdp)
    cfg = LinkConfig(bandwidth_mbps=bandwidth_mbps, buffer_packets=buffer_pkts,
                     loss_rate=loss_rate, seed=SEED)
    cc: CongestionControl = ALGORITHMS[name]()
    sim = Simulator(cfg)
    sim.add_flow(cc, owd_ms=owd_ms)
    sim.run(DURATION_MS)
    s = window_summary(sim.stats[0], WARMUP_MS, DURATION_MS, bandwidth_mbps)
    return {
        "cc": name,
        "bandwidth_mbps": bandwidth_mbps,
        "base_rtt_ms": 2 * owd_ms,
        "buffer_bdp": buffer_bdp,
        "buffer_packets": buffer_pkts,
        "loss_rate_setting": loss_rate,
        "throughput_mbps": round(s["throughput_mbps"], 3),
        "utilisation": round(s["utilisation"], 4),
        "mean_rtt_ms": round(s["mean_rtt_ms"], 2),
        "p95_rtt_ms": round(s["p95_rtt_ms"], 2),
        "mean_queue_delay_ms": round(s["mean_queue_delay_ms"], 2),
        "p95_queue_delay_ms": round(s["p95_queue_delay_ms"], 2),
        "measured_loss_rate": round(s["loss_rate"], 5),
    }


def main() -> List[Dict]:
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []
    grid = itertools.product(ALGORITHMS, BANDWIDTHS_MBPS, ONE_WAY_DELAYS_MS,
                             BUFFERS_IN_BDP, LOSS_RATES)
    for name, bw, owd, buf, loss in grid:
        rows.append(run_one(name, bw, owd, buf, loss))

    csv_path = os.path.join(OUT_DIR, "baselines.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    plot_path = os.path.join(OUT_DIR, "baselines_utilisation_vs_queue_delay.png")
    plot_utilisation_vs_queue_delay(rows, plot_path)

    print(f"{len(rows)} runs written to {csv_path}")
    print(f"plot written to {plot_path}")
    return rows


if __name__ == "__main__":
    main()
