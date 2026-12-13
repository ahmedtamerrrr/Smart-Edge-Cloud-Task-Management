"""Single-core, n-class hyperexponential Model 3.

Keep model1_policies.py beside this file for the generic solvers.
State (s,j,r): j=0 only when idle; otherwise j is the active class 1..n.
As prescribed by the brief, draw the next queued task's class at service
start. Waiting-task classes are not tracked. Arrivals behind a busy CPU
do not change its class. The arriving class is not a routing observation.

Inherited assumptions: per-step discount, saturated cumulative cloud count,
per-step idle bonus, and per-time holding cost divided by gamma.
No multi-core operating penalty: this model has ONE processor.
"""

import argparse
from dataclasses import dataclass
import math

from model1_policies import Config as BaseConfig
from model1_policies import value_iteration, q_learning, evaluate_policy


@dataclass(frozen=True)
class Config(BaseConfig):
    n: int = 2
    alpha: tuple = (0.7, 0.3)  # Class probabilities; sum must be 1.
    mu: tuple = (4.0, 1.0)  # Service rates, NOT service durations.
    training_steps: int = 4_000_000
    # Inherited scalar service_rate is unused: use mu instead.


class Simulator:
    def __init__(self, config):
        self.c = config
        c = config
        if not isinstance(c.n, int) or c.n < 2:
            raise ValueError("n must be an integer >= 2")
        if len(c.alpha) != c.n or len(c.mu) != c.n:
            raise ValueError("alpha and mu must each contain exactly n values")
        if any(not math.isfinite(p) or p < 0 for p in c.alpha):
            raise ValueError("Class probabilities must be finite and nonnegative")
        if not math.isclose(sum(c.alpha), 1.0, abs_tol=1e-9, rel_tol=0):
            raise ValueError("Class probabilities must sum to 1")
        if any(not math.isfinite(rate) or rate <= 0 for rate in c.mu):
            raise ValueError("Each service rate must be finite and positive")
        if not isinstance(c.capacity, int) or c.capacity < 1:
            raise ValueError("capacity must be an integer >= 1")
        if not isinstance(c.r_max, int) or c.r_max < 0:
            raise ValueError("r_max must be a nonnegative integer")
        if not math.isfinite(c.arrival_rate) or c.arrival_rate <= 0:
            raise ValueError("arrival_rate must be finite and positive")
        if not 0 < c.discount < 1 or c.tolerance <= 0 or c.training_steps < 1:
            raise ValueError("Require 0<discount<1, tolerance>0, training_steps>=1")
        self.rate = c.arrival_rate + max(c.mu)
        self.pa = c.arrival_rate / self.rate
        self.states = [(0, 0, r) for r in range(c.r_max+1)] + [
            (s, j, r) for s in range(1, c.capacity+1)
            for j in range(1, c.n+1) for r in range(c.r_max+1)]

    def base_reward(self, state):
        s, _, _ = state
        c = self.c
        return (c.idle_bonus if s == 0 else 0) - (c.c1*s+c.c2*s*s)/self.rate

    def arrival_options(self, state, action):
        """Conditional arrival outcomes: probability, next state, event reward."""
        s, j, r = state
        c = self.c
        if action == "E":
            if s == c.capacity:
                return [(1.0, state, -c.overflow_cost)]
            if s == 0:
                return [(p, (1, k, r), c.edge_reward-c.wakeup_cost)
                        for k, p in enumerate(c.alpha, 1)]
            return [(1.0, (s+1, j, r), c.edge_reward)]
        if action == "C":
            return [(1.0, (s, j, min(r+1, c.r_max)),
                     c.cloud_reward-c.cloud_reduction*r)]
        if action == "D":
            return [(1.0, state, -c.drop_cost)]
        raise ValueError("Action must be E, C, or D")

    def transitions(self, state, action):
        s, j, r = state
        base = self.base_reward(state)
        result = [(self.pa*p, nxt, base+reward)
                  for p, nxt, reward in self.arrival_options(state, action)]
        pd = self.c.mu[j-1]/self.rate if s > 0 else 0.0
        if s == 1:
            result.append((pd, (0, 0, r), base))
        elif s > 1:
            result.extend((pd*p, (s-1, k, r), base)
                          for k, p in enumerate(self.c.alpha, 1))
        result.append((max(0.0, 1-self.pa-pd), state, base))
        return result

    def draw_class(self, rng):
        return rng.choices(range(1, self.c.n+1), weights=self.c.alpha, k=1)[0]

    def step(self, state, action, rng):
        """Simulator supplies samples, not probabilities, to Q-learning."""
        s, j, r = state
        base = self.base_reward(state)
        event = rng.random()
        if event < self.pa:
            if action == "E" and s == 0:
                return (1, self.draw_class(rng), r), base+self.c.edge_reward-self.c.wakeup_cost
            _, nxt, reward = self.arrival_options(state, action)[0]
            return nxt, base+reward
        pd = self.c.mu[j-1]/self.rate if s > 0 else 0.0
        if event < self.pa+pd:
            if s == 1:
                return (0, 0, r), base
            return (s-1, self.draw_class(rng), r), base
        return state, base


def print_policy(title, policy, c):
    print("\n"+title)
    print("Idle column: s=0, j=0. Other columns: s=tasks, j=active class.")
    columns = [(0, 0)] + [(s, j) for s in range(1, c.capacity+1)
                         for j in range(1, c.n+1)]
    print(" r | " + " ".join(f"{'idle' if s == 0 else f's{s}/j{j}':>8}" for s, j in columns))
    for r in range(c.r_max+1):
        print(f"{r:2} | " + " ".join(f"{policy[s,j,r]:>8}" for s, j in columns))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=2)
    parser.add_argument("--alpha", type=float, nargs="+", default=[0.7, 0.3])
    parser.add_argument("--mu", type=float, nargs="+", default=[4.0, 1.0])
    parser.add_argument("--capacity", type=int, default=3)
    parser.add_argument("--r-max", type=int, default=20)
    parser.add_argument("--arrival-rate", type=float, default=2.0)
    parser.add_argument("--steps", type=int, default=4_000_000)
    parser.add_argument("--discount", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    c = Config(n=args.n, alpha=tuple(args.alpha), mu=tuple(args.mu),
               capacity=args.capacity, r_max=args.r_max, arrival_rate=args.arrival_rate,
               training_steps=args.steps, discount=args.discount, seed=args.seed)
    try:
        env = Simulator(c)
    except ValueError as error:
        parser.error(str(error))
    print("MODEL 3 | ONE processor | E=Edge C=Cloud D=Drop", flush=True)
    print(f"n={c.n}, K={c.capacity}, R_max={c.r_max}, states={len(env.states)}")
    for j, (p, mu) in enumerate(zip(c.alpha, c.mu), 1):
        print(f"Class {j}: probability={p:g}, service rate={mu:g}, mean duration={1/mu:g}")
    print(f"Uniformization rate = arrival + max(mu) = {env.rate:g}")
    print("Assumptions: saturated cumulative r; per-step discount; class drawn at service start.")
    _, vi_policy, iterations = value_iteration(env)
    print(f"Value Iteration converged in {iterations} iterations.", flush=True)
    print(f"Training Q-learning on {c.training_steps:,} samples...", flush=True)
    _, q_policy = q_learning(env.states, env.step, c.discount, c.training_steps, c.seed)
    print_policy("Value Iteration policy", vi_policy, c)
    print_policy("Q-learning policy (approximate)", q_policy, c)
    vi_values, q_values = evaluate_policy(env, vi_policy), evaluate_policy(env, q_policy)
    initial = (0, 0, 0)
    agreement = sum(vi_policy[x] == q_policy[x] for x in env.states)
    print(f"\nPolicy agreement: {agreement}/{len(env.states)} states")
    print(f"Expected discounted score from idle: VI={vi_values[initial]:.4f}, Q={q_values[initial]:.4f}")
    print(f"Worst state value loss: {max(vi_values[x]-q_values[x] for x in env.states):.4f}")
    print("Finite Q-learning training does not guarantee the optimal policy.")
    print("Cross-model physical-time comparisons require consistent discount/reward time conventions.")


if __name__ == "__main__":
    main()
