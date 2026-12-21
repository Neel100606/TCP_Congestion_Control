"""Reward for one monitor interval (M1.13).

reward = w_t * (throughput / capacity)
       - w_d * (queue delay / base RTT)
       - w_l * loss rate

Each term is between 0 and 1 in normal use, so the weights say how much each
goal matters. Throughput is what we want. Queue delay and loss are costs.
Without the cost terms, the best policy is to keep the buffer full.
"""

from dataclasses import dataclass


@dataclass
class RewardWeights:
    throughput: float = 1.0
    delay: float = 0.5
    loss: float = 1.0


def compute_reward(throughput_mbps: float, capacity_mbps: float,
                   mean_rtt_ms: float, base_rtt_ms: float,
                   loss_rate: float, weights: RewardWeights) -> float:
    utilisation = throughput_mbps / capacity_mbps
    queue_delay = max(0.0, mean_rtt_ms - base_rtt_ms)
    delay_fraction = queue_delay / base_rtt_ms
    return (weights.throughput * utilisation
            - weights.delay * delay_fraction
            - weights.loss * loss_rate)
