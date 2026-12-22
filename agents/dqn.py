"""Deep Q-Network (DQN), written from scratch (M2.3).

Idea: learn Q(s, a), the expected return of taking action a in state s and
acting well afterwards. The agent picks the action with the highest Q.

Three ingredients (Mnih et al. 2015):
  1. Epsilon-greedy exploration: sometimes pick a random action. Epsilon falls
     from 1.0 to 0.05 over the first part of training.
  2. Experience replay: learn from random past transitions (agents/replay.py).
  3. Target network: the Bellman target uses a separate, slowly updated copy of
     the network, so the target does not move with every gradient step.

Bellman target:  y = r + gamma * (1 - done) * max_a' Q_target(s', a')
Loss: Huber (smooth L1) between Q(s, a) and y. It is less sensitive to large
errors than squared error.
"""

import copy
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from agents.nets import as_tensor, mlp
from agents.replay import ReplayBuffer


def bellman_target(rewards: torch.Tensor, next_max_q: torch.Tensor,
                   dones: torch.Tensor, gamma: float) -> torch.Tensor:
    """y = r + gamma * (1 - done) * max Q(s'). Dones cut off the future."""
    return rewards + gamma * (1.0 - dones) * next_max_q


class DQNAgent:
    def __init__(self, obs_dim: int, n_actions: int, hidden=(64, 64),
                 lr: float = 1e-3, gamma: float = 0.99,
                 buffer_size: int = 10_000, batch_size: int = 64,
                 target_sync_every: int = 100,
                 eps_start: float = 1.0, eps_end: float = 0.05,
                 eps_decay_steps: int = 1000, learning_starts: int = 100,
                 seed: int = 0) -> None:
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.n_actions = n_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_sync_every = target_sync_every
        self.eps_start, self.eps_end = eps_start, eps_end
        self.eps_decay_steps = eps_decay_steps
        self.learning_starts = learning_starts

        self.q = mlp(obs_dim, n_actions, hidden)
        self.target = copy.deepcopy(self.q)
        for p in self.target.parameters():
            p.requires_grad_(False)  # the target is only copied, never trained
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_size, obs_dim, seed=seed)
        self.steps = 0          # environment steps taken so far
        self.learn_steps = 0    # gradient steps taken so far

    def epsilon(self) -> float:
        frac = min(1.0, self.steps / self.eps_decay_steps)
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def act(self, obs, explore: bool = True) -> int:
        if explore and self.rng.random() < self.epsilon():
            return int(self.rng.integers(self.n_actions))
        with torch.no_grad():
            q_values = self.q(as_tensor(obs).reshape(1, -1))
        return int(torch.argmax(q_values, dim=1).item())

    def store(self, obs, action: int, reward: float, next_obs, done: bool) -> None:
        self.buffer.add(obs, action, reward, next_obs, done)
        self.steps += 1

    def learn(self) -> Optional[float]:
        """One gradient step on a random mini-batch. Returns the loss, or None
        if there is not enough data yet."""
        if len(self.buffer) < max(self.learning_starts, self.batch_size):
            return None
        b = self.buffer.sample(self.batch_size)
        obs = as_tensor(b["obs"])
        actions = torch.as_tensor(b["actions"], dtype=torch.int64)
        rewards = as_tensor(b["rewards"])
        next_obs = as_tensor(b["next_obs"])
        dones = as_tensor(b["dones"])

        with torch.no_grad():
            next_max_q = self.target(next_obs).max(dim=1).values
            y = bellman_target(rewards, next_max_q, dones, self.gamma)
        q_sa = self.q(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
        loss = F.smooth_l1_loss(q_sa, y)

        self.opt.zero_grad()
        loss.backward()
        self.opt.step()

        self.learn_steps += 1
        if self.learn_steps % self.target_sync_every == 0:
            self.target.load_state_dict(self.q.state_dict())
        return float(loss.item())
