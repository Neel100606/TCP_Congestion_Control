"""Gymnasium-style wrapper around the simulator (M1.11).

One step() = one monitor interval (MI), about one base RTT (decision D3).
The agent's action a is in [-1, 1]; the congestion window is multiplied by 2**a:
    new cwnd = old cwnd * 2**a     (so the multiplier is in [0.5, 2.0])

TcpEnv is a gymnasium.Env subclass: reset returns (obs, info) and step
returns (obs, reward, terminated, truncated, info).
"""

from dataclasses import dataclass, field, replace
from typing import Any, Dict, Optional, Tuple

import gymnasium
import numpy as np
from gymnasium import spaces

from tcp_sim.cc.fixed import FixedWindow
from tcp_sim.metrics import throughput_mbps
from tcp_sim.simulator import LinkConfig, Simulator
from rl_env.features import MonitorInterval, FeatureBuilder, NUM_FEATURES
from rl_env.reward import RewardWeights, compute_reward


# The action a in [-1, 1] is turned into a window multiplier 2**a, which is in
# [0.5, 2.0]. Going up by 2x and down by 2x are then equally likely to the
# policy, which is why the range is symmetric in log space.
ACTION_LOW = -1.0
ACTION_HIGH = 1.0


@dataclass
class EnvConfig:
    owd_ms: int = 20                 # one-way delay; base RTT = 2 x owd
    link: LinkConfig = field(default_factory=LinkConfig)
    episode_mis: int = 100           # monitor intervals per episode
    history_len: int = 10            # k in the brief
    initial_cwnd: float = 10.0
    min_cwnd: float = 2.0
    max_cwnd: float = 10_000.0
    weights: RewardWeights = field(default_factory=RewardWeights)


class TcpEnv(gymnasium.Env):
    metadata = {"render_modes": []}
    render_mode = None

    def __init__(self, cfg: Optional[EnvConfig] = None) -> None:
        self.cfg = cfg or EnvConfig()
        self.features = FeatureBuilder(self.cfg.history_len)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(self.cfg.history_len * NUM_FEATURES,), dtype=np.float32)
        # Symmetric action range [-1, 1] (PPO works best with this, Stage 2).
        self.action_space = spaces.Box(
            low=np.float32(ACTION_LOW), high=np.float32(ACTION_HIGH),
            shape=(1,), dtype=np.float32)
        self.sim: Optional[Simulator] = None
        self.cc: Optional[FixedWindow] = None
        self.mi_ticks = 2 * self.cfg.owd_ms
        self.mi_count = 0
        self.prev_action = 1.0

    @property
    def observation_size(self) -> int:
        return self.cfg.history_len * NUM_FEATURES

    def reset(self, seed: Optional[int] = None,
              options: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)  # sets up self.np_random (Gymnasium convention)
        link_seed = self.cfg.link.seed if seed is None else seed
        link = replace(self.cfg.link, seed=link_seed)
        self.sim = Simulator(link)
        self.cc = FixedWindow(self.cfg.initial_cwnd)
        self.sim.add_flow(self.cc, owd_ms=self.cfg.owd_ms)
        self.features.reset()
        self.mi_count = 0
        self.prev_action = 1.0
        return self.features.observation().astype(np.float32), {}

    def step(self, action) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        if self.sim is None or self.cc is None:
            raise RuntimeError("call reset() before step()")

        # 1. Apply the action to the congestion window.
        a = float(np.asarray(action, dtype=float).reshape(-1)[0])
        a = min(max(a, ACTION_LOW), ACTION_HIGH)
        mult = 2.0 ** a  # 0.5 to 2.0
        self.cc.cwnd = min(max(self.cc.cwnd * mult, self.cfg.min_cwnd),
                           self.cfg.max_cwnd)

        # 2. Run one monitor interval and count what happened in it.
        st = self.sim.stats[0]
        n_sent, n_acks, n_loss = len(st.sent_times), len(st.ack_times), len(st.loss_times)
        self.sim.run(self.mi_ticks)
        sent = len(st.sent_times) - n_sent
        delivered = len(st.ack_times) - n_acks
        lost = len(st.loss_times) - n_loss
        rtts = st.rtts[n_acks:]
        mean_rtt = float(np.mean(rtts)) if rtts else None

        # 3. Features (observation) and reward.
        mi = MonitorInterval(self.mi_ticks, sent, delivered, lost, mean_rtt)
        obs = self.features.update(mi, prev_action=a)
        base_rtt = float(2 * self.cfg.owd_ms)
        thr = throughput_mbps(delivered, self.mi_ticks)
        loss_rate = lost / sent if sent else 0.0
        reward = compute_reward(
            throughput_mbps=thr,
            capacity_mbps=self.cfg.link.bandwidth_mbps,
            mean_rtt_ms=mean_rtt if mean_rtt is not None else base_rtt,
            base_rtt_ms=base_rtt,
            loss_rate=loss_rate,
            weights=self.cfg.weights,
        )

        self.mi_count += 1
        self.prev_action = a
        truncated = self.mi_count >= self.cfg.episode_mis
        info = {
            "cwnd": self.cc.cwnd,
            "throughput_mbps": thr,
            "mean_rtt_ms": mean_rtt,
            "loss_rate": loss_rate,
            "queue_len": len(self.sim.queue),
        }
        return obs.astype(np.float32), reward, False, truncated, info
