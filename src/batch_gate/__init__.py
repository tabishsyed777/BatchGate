"""A finite-horizon deadline scheduling environment."""

import gymnasium as gym
from gymnasium import spaces

ENV_ID = "BatchGate-v0"


class BatchGate(gym.Env):
    """Choose a batch size before new jobs arrive. Jobs get two service windows."""

    metadata = {"render_modes": []}
    horizon = 16

    def __init__(self):
        super().__init__()
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Tuple((
            spaces.Discrete(4), spaces.Discrete(4),
            spaces.Discrete(self.horizon + 1),
        ))
        self.remaining = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.urgent, self.young = 1, 2
        self.remaining = self.horizon
        return self._observation(), {}

    def _observation(self):
        return self.urgent, self.young, self.remaining

    def step(self, action):
        if self.remaining == 0:
            raise gym.error.ResetNeeded("Call reset() before starting another shift")
        if not self.action_space.contains(action):
            raise ValueError(f"Expected action 0, 1 or 2, got {action!r}")
        action = int(action)
        capacity = (0, 2, 4)[action]
        cost = (0, 3, 5)[action]
        served_urgent = min(capacity, self.urgent)
        served_young = min(capacity - served_urgent, self.young)
        served = served_urgent + served_young
        expired = self.urgent - served_urgent
        arrivals = int(self.np_random.integers(0, 4))
        self.urgent, self.young = self.young - served_young, arrivals
        reward = 3 * served - cost - 5 * expired
        info = dict(arrivals=arrivals, served=served, expired=expired)
        self.remaining -= 1
        return self._observation(), float(reward), self.remaining == 0, False, info


gym.register(id=ENV_ID, entry_point="batch_gate:BatchGate")
