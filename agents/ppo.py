"""Proximal Policy Optimisation (PPO), written from scratch (M2.4 and M2.5).

PPO is a policy-gradient method. It is used here for a continuous action:
the policy is a Gaussian with a learned mean and a learned (log) standard
deviation. The agent samples an action, and the environment gives a reward.

Two parts:
  - GAE (generalised advantage estimation, Schulman et al. 2016): how much
    better each action was than the value network expected. lambda trades
    bias against variance: 0 uses one-step TD, 1 uses full Monte Carlo returns.
  - Clipped objective (Schulman et al. 2017): the new policy may not move far
    from the old one. The probability ratio r is clipped to [1 - eps, 1 + eps].

Loss per mini-batch:
    L = -min(r A, clip(r, 1-eps, 1+eps) A) + vf_coef * value_error - ent_coef * entropy
"""

from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from agents.nets import as_tensor, mlp


def compute_gae(rewards, values, dones, last_value: float,
                gamma: float, lam: float):
    """Advantages and returns for one rollout (M2.5).

    rewards[t], values[t], dones[t] are for step t. last_value is V(s_T) for
    bootstrapping if the rollout did not end in a terminal state.
    Returns (advantages, returns) as NumPy arrays, with returns = advantages + values.
    """
    rewards = np.asarray(rewards, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    dones = np.asarray(dones, dtype=np.float64)
    n = len(rewards)
    advantages = np.zeros(n, dtype=np.float64)
    gae = 0.0
    next_value = float(last_value)
    for t in reversed(range(n)):
        not_done = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * not_done - values[t]
        gae = delta + gamma * lam * not_done * gae
        advantages[t] = gae
        next_value = values[t]
    returns = advantages + values
    return advantages, returns


def ppo_clip_loss(logp_new: torch.Tensor, logp_old: torch.Tensor,
                  advantages: torch.Tensor, clip_eps: float) -> torch.Tensor:
    """Clipped surrogate objective, returned as a loss to minimise (M2.4)."""
    ratio = torch.exp(logp_new - logp_old)
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
    return -torch.min(unclipped, clipped).mean()


class GaussianPolicy(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden=(64, 64)) -> None:
        super().__init__()
        self.mean = mlp(obs_dim, act_dim, hidden)
        self.log_std = nn.Parameter(torch.zeros(act_dim))  # state-independent std

    def dist(self, obs: torch.Tensor) -> Normal:
        return Normal(self.mean(obs), self.log_std.exp())


class PPOAgent:
    def __init__(self, obs_dim: int, act_dim: int, hidden=(64, 64),
                 lr: float = 3e-4, gamma: float = 0.99, lam: float = 0.95,
                 clip_eps: float = 0.2, epochs: int = 10,
                 minibatch_size: int = 64, ent_coef: float = 0.0,
                 vf_coef: float = 0.5, rollout_len: int = 256,
                 max_grad_norm: float = 0.5, seed: int = 0) -> None:
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.policy = GaussianPolicy(obs_dim, act_dim, hidden)
        self.value = mlp(obs_dim, 1, hidden)
        self.opt = torch.optim.Adam(
            list(self.policy.parameters()) + list(self.value.parameters()), lr=lr)
        self.gamma, self.lam = gamma, lam
        self.clip_eps = clip_eps
        self.epochs = epochs
        self.minibatch_size = minibatch_size
        self.ent_coef, self.vf_coef = ent_coef, vf_coef
        self.rollout_len = rollout_len
        self.max_grad_norm = max_grad_norm

    def act(self, obs) -> Dict[str, np.ndarray]:
        """Sample an action. Returns the raw sample (used for training), the
        clipped action (sent to the environment), its log-probability and value."""
        with torch.no_grad():
            obs_t = as_tensor(obs).reshape(1, -1)
            dist = self.policy.dist(obs_t)
            raw = dist.sample()
            logp = dist.log_prob(raw).sum(-1)
            value = self.value(obs_t).squeeze(-1)
        return {
            "raw": raw.squeeze(0).numpy(),
            "action": raw.clamp(-1.0, 1.0).squeeze(0).numpy(),
            "logp": float(logp.item()),
            "value": float(value.item()),
        }

    def value_of(self, obs) -> float:
        with torch.no_grad():
            return float(self.value(as_tensor(obs).reshape(1, -1)).item())

    def update(self, data: Dict[str, np.ndarray]) -> Dict[str, float]:
        """Several epochs of mini-batch updates on one rollout."""
        obs = as_tensor(data["obs"])
        raw = as_tensor(data["raw"])
        logp_old = as_tensor(data["logp"])
        adv = as_tensor(data["advantages"])
        ret = as_tensor(data["returns"])
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)  # normalise per rollout

        n = obs.shape[0]
        stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
        count = 0
        for _ in range(self.epochs):
            order = self.rng.permutation(n)
            for start in range(0, n, self.minibatch_size):
                idx = torch.as_tensor(order[start:start + self.minibatch_size])
                dist = self.policy.dist(obs[idx])
                logp_new = dist.log_prob(raw[idx]).sum(-1)
                entropy = dist.entropy().sum(-1).mean()
                policy_loss = ppo_clip_loss(logp_new, logp_old[idx], adv[idx],
                                            self.clip_eps)
                value_loss = F.mse_loss(self.value(obs[idx]).squeeze(-1), ret[idx])
                loss = policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy

                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.policy.parameters()) + list(self.value.parameters()),
                    self.max_grad_norm)
                self.opt.step()

                stats["policy_loss"] += float(policy_loss.item())
                stats["value_loss"] += float(value_loss.item())
                stats["entropy"] += float(entropy.item())
                count += 1
        return {k: v / count for k, v in stats.items()}

    def train(self, env, total_steps: int, seed: Optional[int] = None) -> List[float]:
        """Collect rollouts and update until total_steps environment steps.
        Returns the return of each finished episode."""
        obs, _ = env.reset(seed=seed)
        episode_return = 0.0
        episode_returns: List[float] = []
        steps = 0
        while steps < total_steps:
            buf = {"obs": [], "raw": [], "logp": [], "values": [],
                   "rewards": [], "dones": []}
            for _ in range(self.rollout_len):
                out = self.act(obs)
                next_obs, reward, terminated, truncated, _ = env.step(out["action"])
                done = bool(terminated or truncated)
                buf["obs"].append(np.asarray(obs, dtype=np.float32))
                buf["raw"].append(out["raw"])
                buf["logp"].append(out["logp"])
                buf["values"].append(out["value"])
                buf["rewards"].append(float(reward))
                buf["dones"].append(float(done))
                episode_return += float(reward)
                steps += 1
                obs = next_obs
                if done:
                    episode_returns.append(episode_return)
                    episode_return = 0.0
                    obs, _ = env.reset()
            last_value = 0.0 if buf["dones"][-1] else self.value_of(obs)
            adv, ret = compute_gae(buf["rewards"], buf["values"], buf["dones"],
                                   last_value, self.gamma, self.lam)
            self.update({
                "obs": np.stack(buf["obs"]),
                "raw": np.stack(buf["raw"]).reshape(len(buf["raw"]), -1),
                "logp": np.asarray(buf["logp"]),
                "advantages": adv,
                "returns": ret,
            })
        return episode_returns
