"""Single-core, n-class hyperexponential Model 3.

Uses project_support.py; run independently of the other models; accepts arbitrary n >= 2.
State (s,j,r): j=0 only when idle; otherwise j is the active class 1..n.
As prescribed by the brief, draw the next queued task's class at service
start. Waiting-task classes are not tracked. Arrivals behind a busy CPU
do not change its class. The arriving class is not a routing observation.

Inherited assumptions: per-step discount, saturated cumulative cloud count,
per-step idle bonus, and per-time holding cost divided by gamma.
No multi-core operating penalty: this model has ONE processor.
"""

from dataclasses import dataclass

import random
from project_support import validate_config, run_model

ACTIONS = ("E", "C", "D")

@dataclass(frozen=True)
class BaseConfig:
    capacity: int = 6
    r_max: int = 5
    arrival_rate: float = 2.0
    service_rate: float = 3.0
    edge_reward: float = 5.0
    cloud_reward: float = 6.0
    cloud_reduction: float = 2.5
    drop_cost: float = 3.0
    overflow_cost: float = 12.0
    wakeup_cost: float = 2.0
    idle_bonus: float = 0.5
    c1: float = 0.8
    c2: float = 0.2
    discount: float = 0.9
    tolerance: float = 0.001  # The brief's 10e-4.
    training_steps: int = 2_000_000
    seed: int = 7


def best_action(values):
    return max(ACTIONS, key=values.__getitem__)


def action_values(env, state, values):
    return {a: sum(p*(reward + env.c.discount*values[nxt])
                   for p, nxt, reward in env.transitions(state, a))
            for a in ACTIONS}


def value_iteration(env):
    values = dict.fromkeys(env.states, 0.0)
    for iteration in range(1, 100_001):
        updated = {x: max(action_values(env, x, values).values()) for x in env.states}
        delta = max(abs(updated[x]-values[x]) for x in env.states)
        values = updated
        if delta < env.c.tolerance:
            policy = {x: best_action(action_values(env, x, values)) for x in env.states}
            return values, policy, iteration
    raise RuntimeError("Value Iteration did not converge")


def q_learning(states, sample_step, discount, steps, seed):
    """No access to rates, transition probabilities, or Value Iteration.

    Exploring starts: sample a state/action uniformly for every update.
    This deliberately trains rare states too; sample_step is a simulator.
    Q(x,a) <- Q(x,a) + lr * [reward + discount*max Q(next,.) - Q(x,a)].
    """
    rng = random.Random(seed)
    q = {x: dict.fromkeys(ACTIONS, 0.0) for x in states}
    visits = {x: dict.fromkeys(ACTIONS, 0) for x in states}
    for _ in range(steps):
        state, action = rng.choice(states), rng.choice(ACTIONS)
        nxt, reward = sample_step(state, action, rng)
        visits[state][action] += 1
        learning_rate = visits[state][action] ** -0.6
        target = reward + discount*max(q[nxt].values())
        q[state][action] += learning_rate*(target-q[state][action])
    return q, {x: best_action(q[x]) for x in states}







@dataclass(frozen=True)
class Config(BaseConfig):
    n: int = 2
    alpha: tuple = (0.8, 0.2)  # Class probabilities; sum must be 1.
    mu: tuple = (4.0, 1.0)  # Service rates, NOT service durations.
    training_steps: int = 60_000_000
    # Inherited scalar service_rate is unused: use mu instead.


class Simulator:
    def __init__(self, config):
        self.c = config
        c = config
        validate_config(c, multiclass=True)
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
    run_model(globals(), 3)


if __name__ == "__main__":
    main()
