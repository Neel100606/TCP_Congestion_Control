"""Tests for agents.ppo (M2.4 and M2.5): GAE, clipped loss, learning, and a
comparison with Stable-Baselines3 PPO on the same toy problem."""

import math

import numpy as np
import pytest
import torch

from agents.ppo import PPOAgent, compute_gae, ppo_clip_loss
from agents.toy_envs import TARGET_BEST_ACTION, TargetEnv


# ---- GAE (M2.5) -------------------------------------------------------------

def test_gae_with_lambda_zero_is_one_step_td():
    # lam = 0: advantage = r + gamma V(s') - V(s), no accumulation.
    rewards = [1.0, 1.0, 1.0]
    values = [0.0, 0.0, 0.0]
    dones = [0.0, 0.0, 1.0]
    adv, _ = compute_gae(rewards, values, dones, last_value=0.0, gamma=0.5, lam=0.0)
    assert np.allclose(adv, [1.0, 1.0, 1.0])


def test_gae_with_lambda_one_and_gamma_one_is_full_return():
    # lam = 1, gamma = 1, zero values: advantage = sum of future rewards.
    rewards = [1.0, 1.0, 1.0]
    values = [0.0, 0.0, 0.0]
    dones = [0.0, 0.0, 1.0]
    adv, ret = compute_gae(rewards, values, dones, last_value=0.0, gamma=1.0, lam=1.0)
    assert np.allclose(adv, [3.0, 2.0, 1.0])
    assert np.allclose(ret, adv)


def test_gae_with_values_by_hand():
    # One step, not done, bootstrapped from last_value.
    adv, ret = compute_gae([2.0], [1.0], [0.0], last_value=4.0, gamma=0.5, lam=0.95)
    # delta = 2 + 0.5 * 4 - 1 = 3
    assert adv[0] == pytest.approx(3.0)
    assert ret[0] == pytest.approx(4.0)


def test_gae_does_not_leak_across_episode_boundaries():
    # Step 0 is terminal, so its advantage must not include step 1's reward.
    adv, _ = compute_gae([1.0, 100.0], [0.0, 0.0], [1.0, 0.0],
                         last_value=0.0, gamma=1.0, lam=1.0)
    assert adv[0] == pytest.approx(1.0)


# ---- clipped objective (M2.4) ----------------------------------------------

def loss_for(ratio: float, adv: float, eps: float = 0.2) -> float:
    logp_old = torch.tensor([0.0])
    logp_new = torch.tensor([math.log(ratio)])
    a = torch.tensor([adv])
    return ppo_clip_loss(logp_new, logp_old, a, eps).item()


def test_clipped_loss_positive_advantage_large_ratio_is_clipped():
    # ratio 1.5, A = 1, eps = 0.2: min(1.5, 1.2) = 1.2, so loss = -1.2.
    assert loss_for(1.5, 1.0) == pytest.approx(-1.2)


def test_clipped_loss_negative_advantage_large_ratio_is_not_clipped():
    # ratio 1.5, A = -1: min(-1.5, -1.2) = -1.5, so loss = 1.5.
    assert loss_for(1.5, -1.0) == pytest.approx(1.5)


def test_clipped_loss_small_ratio_with_positive_advantage_is_not_clipped():
    # ratio 0.5, A = 1: min(0.5, 0.8) = 0.5, so loss = -0.5.
    assert loss_for(0.5, 1.0) == pytest.approx(-0.5)


def test_ratio_inside_the_clip_range_is_unchanged():
    assert loss_for(1.1, 1.0) == pytest.approx(-1.1)


# ---- learning ---------------------------------------------------------------

def train_ppo(seed: int, total: int = 6000) -> PPOAgent:
    env = TargetEnv()
    agent = PPOAgent(obs_dim=1, act_dim=1, lr=3e-3, rollout_len=256,
                     epochs=10, minibatch_size=64, seed=seed)
    agent.train(env, total_steps=total, seed=seed)
    return agent


def policy_mean(agent: PPOAgent) -> float:
    with torch.no_grad():
        return float(agent.policy.mean(torch.zeros(1, 1)).item())


def test_ppo_learns_the_best_continuous_action():
    agent = train_ppo(seed=0)
    assert abs(policy_mean(agent) - TARGET_BEST_ACTION) < 0.1


def test_ppo_matches_stable_baselines3_on_the_same_problem():
    from stable_baselines3 import PPO

    env = TargetEnv()
    sb3 = PPO("MlpPolicy", env, n_steps=256, batch_size=64, n_epochs=10,
              learning_rate=3e-3, gamma=0.99, gae_lambda=0.95, seed=0, verbose=0)
    sb3.learn(total_timesteps=6000)
    sb3_action, _ = sb3.predict(np.zeros(1, dtype=np.float32), deterministic=True)

    ours = policy_mean(train_ppo(seed=0))
    assert abs(float(sb3_action[0]) - TARGET_BEST_ACTION) < 0.1
    assert abs(ours - float(sb3_action[0])) < 0.15
