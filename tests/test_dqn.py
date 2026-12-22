"""Tests for agents.dqn (M2.3): the Bellman target, the target network, learning,
and a comparison with Stable-Baselines3 DQN on the same toy problem."""

import copy

import numpy as np
import pytest
import torch

from agents.dqn import DQNAgent, bellman_target
from agents.toy_envs import BANDIT_BEST_ACTION, BanditEnv


def test_bellman_target_by_hand():
    r = torch.tensor([1.0, 1.0])
    next_max = torch.tensor([5.0, 5.0])
    done = torch.tensor([0.0, 1.0])
    y = bellman_target(r, next_max, done, gamma=0.9)
    assert y[0].item() == pytest.approx(1.0 + 0.9 * 5.0)  # not done: add future
    assert y[1].item() == pytest.approx(1.0)               # done: no future


def test_target_network_is_not_trained_by_the_online_network():
    agent = DQNAgent(obs_dim=1, n_actions=5, learning_starts=10, batch_size=8,
                     target_sync_every=10_000, seed=0)
    before = copy.deepcopy(agent.target.state_dict())
    rng = np.random.default_rng(0)
    for _ in range(50):
        agent.store(np.zeros(1), int(rng.integers(5)), float(rng.normal()),
                    np.zeros(1), False)
    for _ in range(5):
        agent.learn()
    # The online network has changed, but the target has not (no sync yet).
    for k, v in agent.target.state_dict().items():
        assert torch.equal(v, before[k])


def test_target_is_copied_from_online_at_sync_time():
    agent = DQNAgent(obs_dim=1, n_actions=5, learning_starts=10, batch_size=8,
                     target_sync_every=3, seed=0)
    for _ in range(50):
        agent.store(np.zeros(1), 0, 1.0, np.zeros(1), False)
    for _ in range(3):
        agent.learn()
    for k, v in agent.target.state_dict().items():
        assert torch.equal(v, agent.q.state_dict()[k])


def test_epsilon_decays_from_start_to_end():
    agent = DQNAgent(obs_dim=1, n_actions=2, eps_start=1.0, eps_end=0.05,
                     eps_decay_steps=100)
    assert agent.epsilon() == pytest.approx(1.0)
    agent.steps = 50
    assert agent.epsilon() == pytest.approx(0.525)
    agent.steps = 1000
    assert agent.epsilon() == pytest.approx(0.05)


def train_dqn(seed: int, steps: int = 1500) -> DQNAgent:
    env = BanditEnv()
    agent = DQNAgent(obs_dim=1, n_actions=5, lr=1e-2, gamma=0.99, batch_size=32,
                     target_sync_every=50, eps_decay_steps=500,
                     learning_starts=50, seed=seed)
    obs, _ = env.reset(seed=seed)
    for _ in range(steps):
        a = agent.act(obs)
        next_obs, r, term, trunc, _ = env.step(a)
        agent.store(obs, a, r, next_obs, term or trunc)
        agent.learn()
        obs = next_obs
    return agent


def test_dqn_learns_the_best_bandit_action():
    agent = train_dqn(seed=0)
    greedy = agent.act(np.zeros(1), explore=False)
    assert greedy == BANDIT_BEST_ACTION


def test_dqn_matches_stable_baselines3_on_the_same_problem():
    from stable_baselines3 import DQN

    env = BanditEnv()
    sb3 = DQN("MlpPolicy", env, learning_rate=1e-2, buffer_size=10_000,
              learning_starts=50, batch_size=32, gamma=0.99,
              exploration_fraction=0.5, exploration_final_eps=0.05,
              target_update_interval=50, train_freq=1, seed=0, verbose=0)
    sb3.learn(total_timesteps=1500)
    sb3_action, _ = sb3.predict(np.zeros(1, dtype=np.float32), deterministic=True)

    ours = train_dqn(seed=0).act(np.zeros(1), explore=False)
    # Both implementations should agree on the best action.
    assert int(sb3_action) == BANDIT_BEST_ACTION
    assert ours == int(sb3_action)
