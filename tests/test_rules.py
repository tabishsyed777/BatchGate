import pytest

from batch_gate import BatchGate


@pytest.mark.parametrize("action", [0, 1, 2])
@pytest.mark.parametrize("seed", range(6))
def test_opening_transition(seed, action):
    env = BatchGate()
    env.reset(seed=seed)
    obs, reward, _, _, info = env.step(action)
    served = (0, 2, 3)[action]
    expired = int(action == 0)
    assert obs[:2] == ((2, 1, 0)[action], info["arrivals"])
    assert (info["served"], info["expired"]) == (served, expired)
    assert reward == 3 * served - (0, 3, 5)[action] - 5 * expired


def test_closing_jobs_have_no_continuation_value():
    env = BatchGate()
    env.reset(seed=23)
    for _ in range(env.horizon - 1):
        env.step(0)
    obs, reward, ended, cut, info = env.step(2)
    assert ended and not cut and obs[-1] == 0
    assert reward == 3 * info["served"] - 5 - 5 * info["expired"]
