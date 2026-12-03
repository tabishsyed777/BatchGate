import gymnasium as gym
import pytest
from gymnasium.utils.env_checker import check_env

from batch_gate import ENV_ID, BatchGate


def test_gym_checker():
    check_env(gym.make(ENV_ID).unwrapped)


def test_reset_and_action_errors():
    env, replay = BatchGate(), BatchGate()
    with pytest.raises(gym.error.ResetNeeded):
        env.step(0)
    start = env.reset(seed=17)
    replay.reset(seed=17)
    for action in [-1, 3, 1.2]:
        with pytest.raises(ValueError):
            env.step(action)
    for tick in range(env.horizon):
        result = env.step(1)
        assert result == replay.step(1)
        obs, _, ended, cut, _ = result
        assert obs[-1] == env.horizon - tick - 1
        assert ended == (tick == env.horizon - 1)
        assert not cut
    with pytest.raises(gym.error.ResetNeeded):
        env.step(0)
    assert env.reset(seed=17) == start


def test_vectorized_rollout():
    vector = gym.vector.SyncVectorEnv([lambda: gym.make(ENV_ID)] * 3)
    try:
        vector.reset(seed=41)
        for _ in range(BatchGate.horizon):
            obs, rewards, ends, cuts, _ = vector.step([0, 1, 2])
            assert vector.observation_space.contains(obs)
            assert rewards.shape == (3,)
        assert ends.all() and not cuts.any()
    finally:
        vector.close()
