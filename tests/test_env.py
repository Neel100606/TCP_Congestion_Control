"""Tests for the RL environment and its features (M1.11 and M1.12)."""

import numpy as np
import pytest

from rl_env.features import FeatureBuilder, MonitorInterval, NUM_FEATURES
from rl_env.tcp_env import EnvConfig, TcpEnv
from tcp_sim.simulator import LinkConfig


# ---- features (M1.12) -----------------------------------------------------

def mi(delivered, sent=None, lost=0, rtt=40.0, duration=40):
    return MonitorInterval(duration_ms=duration,
                           sent=delivered if sent is None else sent,
                           delivered=delivered, lost=lost, mean_rtt_ms=rtt)


def test_throughput_ratio_is_2_when_throughput_doubles():
    fb = FeatureBuilder(history_len=3)
    fb.update(mi(delivered=10), prev_action=1.0)
    obs = fb.update(mi(delivered=20), prev_action=1.0)
    last_row = obs[-NUM_FEATURES:]
    assert last_row[0] == pytest.approx(2.0)


def test_loss_rate_is_zero_without_loss():
    fb = FeatureBuilder(history_len=2)
    obs = fb.update(mi(delivered=10, sent=10, lost=0), prev_action=1.0)
    assert obs[-NUM_FEATURES:][3] == 0.0


def test_loss_rate_matches_lost_over_sent():
    fb = FeatureBuilder(history_len=2)
    obs = fb.update(mi(delivered=8, sent=10, lost=2), prev_action=1.0)
    assert obs[-NUM_FEATURES:][3] == pytest.approx(0.2)


def test_latency_ratio_is_one_at_the_lowest_rtt_and_grows_with_queueing():
    fb = FeatureBuilder(history_len=2)
    fb.update(mi(delivered=10, rtt=40.0), prev_action=1.0)
    obs = fb.update(mi(delivered=10, rtt=80.0), prev_action=1.0)
    assert obs[-NUM_FEATURES:][1] == pytest.approx(2.0)


def test_latency_gradient_is_positive_while_queue_builds():
    fb = FeatureBuilder(history_len=2)
    fb.update(mi(delivered=10, rtt=40.0), prev_action=1.0)
    obs = fb.update(mi(delivered=10, rtt=44.0), prev_action=1.0)
    assert obs[-NUM_FEATURES:][2] > 0


def test_history_keeps_only_the_last_k_intervals_oldest_first():
    fb = FeatureBuilder(history_len=2)
    fb.update(mi(delivered=10), prev_action=0.5)
    fb.update(mi(delivered=10), prev_action=0.7)
    obs = fb.update(mi(delivered=10), prev_action=0.9)
    assert obs.shape == (2 * NUM_FEATURES,)
    assert obs[NUM_FEATURES - 1] == pytest.approx(0.7)   # oldest kept row's action
    assert obs[-1] == pytest.approx(0.9)                  # newest row's action


# ---- environment (M1.11) --------------------------------------------------

def small_env(episode_mis=20):
    return TcpEnv(EnvConfig(owd_ms=20, link=LinkConfig(bandwidth_mbps=10, buffer_packets=33,
                                                       seed=0),
                            episode_mis=episode_mis, history_len=5))


def test_reset_returns_observation_of_the_right_shape():
    env = small_env()
    obs, info = env.reset(seed=1)
    assert obs.shape == (5 * NUM_FEATURES,)
    assert np.all(np.isfinite(obs))


def test_step_returns_the_five_gymnasium_values():
    env = small_env()
    env.reset(seed=1)
    out = env.step(np.array([1.0]))
    assert len(out) == 5
    obs, reward, terminated, truncated, info = out
    assert obs.shape == (5 * NUM_FEATURES,)
    assert isinstance(reward, float)
    assert terminated is False and truncated is False
    assert {"cwnd", "throughput_mbps", "loss_rate"} <= set(info)


def test_gymnasium_env_checker_passes():
    from gymnasium.utils.env_checker import check_env

    env = small_env(episode_mis=5)
    check_env(env)  # raises if the Gymnasium API is not followed


def test_observations_and_actions_match_the_declared_spaces():
    env = small_env(episode_mis=5)
    obs, _ = env.reset(seed=1)
    assert env.observation_space.contains(obs)
    action = env.action_space.sample()
    assert env.action_space.contains(action)
    obs, *_ = env.step(action)
    assert env.observation_space.contains(obs)


def test_step_before_reset_is_an_error():
    with pytest.raises(RuntimeError):
        small_env().step(1.0)


def test_action_is_clipped_to_the_allowed_range():
    env = small_env()
    env.reset(seed=1)
    before = env.cc.cwnd
    env.step(100.0)  # far above the top of [-1, 1]; clipped to 1, so 2**1 = 2
    assert env.cc.cwnd == pytest.approx(before * 2.0)


def test_action_maps_to_a_power_of_two_multiplier():
    env = small_env()
    env.reset(seed=1)
    before = env.cc.cwnd
    env.step(0.0)  # 2**0 = 1: window unchanged
    assert env.cc.cwnd == pytest.approx(before)
    env.reset(seed=1)
    env.step(-1.0)  # 2**-1 = 0.5: window halved
    assert env.cc.cwnd == pytest.approx(10.0 * 0.5)


def test_episode_ends_after_episode_mis_steps():
    env = small_env(episode_mis=3)
    env.reset(seed=1)
    results = [env.step(1.0)[3] for _ in range(3)]
    assert results == [False, False, True]


def test_random_actions_run_without_error():
    env = small_env(episode_mis=50)
    env.reset(seed=2)
    rng = np.random.default_rng(0)
    for _ in range(50):
        obs, reward, _, truncated, info = env.step(rng.uniform(-1.0, 1.0, size=1))
        assert np.all(np.isfinite(obs))
        assert np.isfinite(reward)
        assert env.cfg.min_cwnd <= info["cwnd"] <= env.cfg.max_cwnd


def test_same_seed_gives_the_same_episode():
    def run(seed):
        env = small_env(episode_mis=10)
        env.reset(seed=seed)
        return [env.step(1.0)[1] for _ in range(10)]

    assert run(4) == run(4)
