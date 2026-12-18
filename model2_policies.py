"""Model 2: m identical cores sharing one finite-capacity edge queue.

Run: python model2_policies.py
Uses project_support.py; run independently of the other models; shared Model 1 baseline values are below; core-specific values are practice settings.
All rewards and the capped-r / discounted-objective assumptions carry over.
Core energy is per uniformized step as specified in the project brief.
Wake-up is charged only for admission into a completely empty system.
"""

from dataclasses import dataclass

import random
from project_support import validate_config, run_model

ACTIONS = ("E", "C", "D")

@dataclass(frozen=True)
class SingleCoreConfig:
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


class SingleCoreSimulator:
    def __init__(self, config):
        self.c = config
        validate_config(config)
        self.states = [(s, r) for s in range(config.capacity + 1)
                       for r in range(config.r_max + 1)]
        self.rate = config.arrival_rate + config.service_rate
        self.p_arrival = config.arrival_rate / self.rate

    def base_reward(self, state):
        s, _ = state
        c = self.c
        return (c.idle_bonus if s == 0 else 0.0) - (c.c1*s + c.c2*s*s)/self.rate

    def arrival(self, state, action):
        s, r = state
        c = self.c
        if action == "E":
            if s == c.capacity:
                return state, -c.overflow_cost
            return (s+1, r), c.edge_reward - (c.wakeup_cost if s == 0 else 0)
        if action == "C":
            return (s, min(r+1, c.r_max)), c.cloud_reward - c.cloud_reduction*r
        if action == "D":
            return state, -c.drop_cost
        raise ValueError(action)

    def transitions(self, state, action):
        """Known model for Value Iteration only: (probability, next, reward)."""
        s, r = state
        base = self.base_reward(state)
        next_state, reward = self.arrival(state, action)
        return [(self.p_arrival, next_state, base+reward),
                (1-self.p_arrival, (max(s-1, 0), r), base)]

    def step(self, state, action, rng):
        """Sample experience; rates are internal, not given to Q-learning."""
        base = self.base_reward(state)
        if rng.random() < self.p_arrival:
            next_state, reward = self.arrival(state, action)
            return next_state, base+reward
        s, r = state
        return (max(s-1, 0), r), base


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




def print_policy(title, policy, c):
    print("\n"+title)
    print("r\\s | " + " ".join(f"{s:>3}" for s in range(c.capacity+1)))
    for r in range(c.r_max+1):
        print(f"{r:>3} | " + " ".join(f"{policy[s,r]:>3}" for s in range(c.capacity+1)))


@dataclass(frozen=True)
class Config(SingleCoreConfig):
    cores: int = 2
    core_cost: float = 0.5  # Unlisted in baseline sheet; reproduces its 42 reference decisions.


class Simulator(SingleCoreSimulator):
    def __init__(self, config):
        super().__init__(config)
        self.rate = config.arrival_rate + config.cores * config.service_rate
        self.p_arrival = config.arrival_rate / self.rate

    def busy_cores(self, state):
        return min(state[0], self.c.cores)

    def probabilities(self, state):
        p_departure = self.busy_cores(state) * self.c.service_rate / self.rate
        p_dummy = max(0.0, 1.0 - self.p_arrival - p_departure)
        return self.p_arrival, p_departure, p_dummy

    def base_reward(self, state):
        # Parent calculates idle bonus minus holding rate / gamma.
        # The brief calls core energy a PER-STEP cost, so do not divide it.
        return super().base_reward(state) - self.c.core_cost * self.busy_cores(state)

    def transitions(self, state, action):
        s, r = state
        pa, pd, dummy = self.probabilities(state)
        base = self.base_reward(state)
        nxt, reward = self.arrival(state, action)
        return [(pa, nxt, base + reward),
                (pd, (max(s-1, 0), r), base),
                (dummy, state, base)]

    def step(self, state, action, rng):
        pa, pd, _ = self.probabilities(state)
        event = rng.random()
        base = self.base_reward(state)
        if event < pa:
            nxt, reward = self.arrival(state, action)
            return nxt, base + reward
        if event < pa + pd:
            s, r = state
            return (s-1, r), base
        return state, base  # Fictitious event: no arrival or completion.


def main():
    run_model(globals(), 2)


if __name__ == "__main__":
    main()
