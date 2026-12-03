"""Train a tabular Q learner and compare frozen policies on paired seeds."""

from collections import defaultdict
from random import Random
from statistics import mean, stdev

from batch_gate import BatchGate


def best_action(values):
    return max(range(3), key=values.__getitem__)


def train(episodes=8000, seed=7):
    env = BatchGate()
    rng = Random(seed)
    table = defaultdict(lambda: [0.0] * 3)
    for episode in range(episodes):
        state, _ = env.reset(seed=episode)
        for _ in range(env.horizon):
            estimates = table[state]
            action = rng.randrange(3) if rng.random() < 0.25 else best_action(estimates)
            following, reward, ended, _, _ = env.step(action)
            target = reward if ended else reward + max(table[following])
            estimates[action] += 0.12 * (target - estimates[action])
            state = following
    return dict(table)


def evaluate(table, seeds=range(20000, 20200)):
    env = BatchGate()
    results = {"random": [], "rule": [], "learned": []}
    for seed in seeds:
        for policy, returns in results.items():
            state, _ = env.reset(seed=seed)
            rng = Random(seed + 100000)
            total = 0.0
            for _ in range(env.horizon):
                if policy == "random":
                    action = rng.randrange(3)
                elif policy == "rule":
                    jobs = state[0] + state[1]
                    action = 2 if jobs >= 3 else int(state[0] > 0 or jobs == 2 or
                                                     (jobs > 0 and state[-1] == 1))
                else:
                    action = best_action(table.get(state, (0.0, 0.0, 0.0)))
                state, reward, _, _, _ = env.step(action)
                total += reward
            returns.append(total)
    return results


if __name__ == "__main__":
    for name, scores in evaluate(train()).items():
        print(f"{name:8} mean={mean(scores):7.2f}   episode SD={stdev(scores):6.2f}")
