from random import Random

from batch_gate import BatchGate


def test_seed_replay_and_conservation():
    env, replay = BatchGate(), BatchGate()
    for seed in range(100):
        actions = Random(seed)
        obs, _ = env.reset(seed=seed)
        replay.reset(seed=seed)
        for _ in range(env.horizon):
            action = actions.randrange(3)
            result = env.step(action)
            assert result == replay.step(action)
            new, reward, _, _, info = result
            assert env.observation_space.contains(new)
            assert sum(obs[:2]) + info["arrivals"] == info["served"] + info["expired"] + sum(new[:2])
            assert info["served"] <= (0, 2, 4)[action]
            assert reward == 3 * info["served"] - (0, 3, 5)[action] - 5 * info["expired"]
            obs = new
