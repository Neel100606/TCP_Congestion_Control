"""Tiny environments with known answers, to check our agents (Stage 2).

These are not TCP. They are one-step problems, so we know the best action in
advance and can check that DQN and PPO find it.

BanditEnv:  5 discrete actions. Action 2 gives reward 1, all others 0.
TargetEnv:  one continuous action in [-1, 1]. Reward is -(a - 0.3)^2, so the
            best action is 0.3.
"""

import gymnasium
import numpy as np
from gymnasium import spaces

BANDIT_BEST_ACTION = 2
TARGET_BEST_ACTION = 0.3


class BanditEnv(gymnasium.Env):
    def __init__(self) -> None:
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.action_space = spaces.Discrete(5)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(1, dtype=np.float32), {}

    def step(self, action):
        reward = 1.0 if int(action) == BANDIT_BEST_ACTION else 0.0
        return np.zeros(1, dtype=np.float32), reward, True, False, {}


class TargetEnv(gymnasium.Env):
    def __init__(self) -> None:
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(1, dtype=np.float32), {}

    def step(self, action):
        a = float(np.asarray(action).reshape(-1)[0])
        reward = -(a - TARGET_BEST_ACTION) ** 2
        return np.zeros(1, dtype=np.float32), reward, True, False, {}
