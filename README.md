# BatchGate

A dispatcher can wait, run a small batch, or run a large batch. Waiting can improve utilization, but urgent jobs expire at the end of the slot.

## Run locally

From the extracted project directory, using Python 3.11 or later and uv:

```sh
uv sync --extra dev
uv run pytest -v
uv run coverage run --branch --source=batch_gate -m pytest -q
uv run coverage report -m
uv run python -m batch_gate.benchmark
```

## Use the environment

```python
import gymnasium as gym
import batch_gate

env = gym.make(batch_gate.ENV_ID)
obs, info = env.reset(seed=7)
env.action_space.seed(7)
while True:
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    if terminated or truncated:
        break
env.close()
```

## Transition rules

A shift lasts 16 slots. Observation is (urgent jobs, young jobs, slots left), initially (1, 2, 16). Actions 0, 1 and 2 provide capacities 0, 2 and 4 at costs 0, 3 and 5. Process urgent jobs first. Remaining urgent jobs expire and remaining young jobs become urgent. An independent uniform draw of 0 through 3 new jobs enters the young queue. Reward equals three times completed jobs minus dispatch cost and five times expired jobs. Remaining work at shift end has zero continuation value. Dispatch cost applies even to an empty batch.

The countdown is part of the state. Reaching zero is natural termination. Reset before the next action. The environment itself imposes no external time limit.

## Benchmark

The benchmark uses epsilon-greedy tabular Q-learning with learning rate 0.12, exploration probability 0.25, and undiscounted finite-horizon returns. Training uses 8,000 episodes (environment seeds 0–7,999, exploration seed 7). Each frozen policy sees the same 200 evaluation seeds, 20,000–20,199. The uniform random baseline uses a separate action generator. The dispatch rule runs a large batch for three or more jobs. Otherwise it uses a small batch for urgent work, a pair of jobs, or a final-slot singleton. Unseen states and tied Q-values default to the lowest maximizing action.

## Test layout

- `tests/test_rules.py` checks individual transitions, action choices, reward components and closing behavior.
- `tests/test_integration.py` checks registration, Gymnasium contracts, reset handling and vector rollouts.
- `tests/test_quality.py` checks 100 seeded shifts for conservation, valid observations and replay.
- `tests/test_benchmark.py` checks the training and evaluation pipeline for repeatability.

## Evaluation report

[Download the project report](reports/BatchGate_Report.pdf). The verification run passed 25 tests with 100% measured statement and branch coverage. [Per-test outcomes](reports/test-results.txt) and [held-out episode returns](reports/evaluation.csv) accompany the report.
