"""Model 1: discounted Value Iteration and model-free Q-learning.

Run: python model1_policies.py
No external packages needed. Config contains all instructor baseline parameters for Model 1.
This file runs independently of Models 2 and 3.

ASSUMPTIONS requiring instructor confirmation:
* Infinite-horizon discounted reward, discount per uniformized step
  (Model 1 baseline discount 0.9 is specified by the instructor).
* r is a SATURATED cumulative count: min(total offloaded, r_max).
  Cloud remains available at r_max and its reward stops decreasing there.
* Idle bonus uses pre-event occupancy and is per step; holding is per time.
An action specifies the routing choice IF the next event is an arrival.
Departures/dummy events ignore it and receive no admission reward.
"""

from dataclasses import dataclass
import random

ACTIONS = ("E", "C", "D")


@dataclass(frozen=True)
class Config:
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


class Simulator:
    def __init__(self, config):
        self.c = config
        assert config.capacity >= 1 and config.r_max >= 0
        assert config.arrival_rate > 0 and config.service_rate > 0
        assert 0 < config.discount < 1 and config.tolerance > 0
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


def evaluate_policy(env, policy):
    """Calculate expected discounted values, without simulation noise."""
    values = dict.fromkeys(env.states, 0.0)
    for _ in range(100_000):
        updated = {x: sum(p*(reward+env.c.discount*values[nxt])
                          for p, nxt, reward in env.transitions(x, policy[x]))
                   for x in env.states}
        delta = max(abs(updated[x]-values[x]) for x in env.states)
        values = updated
        if delta < 1e-9:
            return values
    raise RuntimeError("Policy evaluation did not converge")


def print_policy(title, policy, c):
    print("\n"+title)
    print("r\\s | " + " ".join(f"{s:>3}" for s in range(c.capacity+1)))
    for r in range(c.r_max+1):
        print(f"{r:>3} | " + " ".join(f"{policy[s,r]:>3}" for s in range(c.capacity+1)))


def main():
    c = Config()
    env = Simulator(c)
    print("MODEL 1 | E=Edge, C=Cloud, D=Drop")
    print(f"K={c.capacity}, R_max={c.r_max}, discount={c.discount}")
    print("Using instructor's Model 1 baseline parameters.")
    print("ASSUMPTION: cloud counter saturates at R_max; cloud remains available.")
    _, vi_policy, iterations = value_iteration(env)
    print(f"Value Iteration converged in {iterations} iterations.")
    print(f"Training Q-learning with {c.training_steps:,} sampled experiences...")
    _, q_policy = q_learning(env.states, env.step, c.discount, c.training_steps, c.seed)
    print_policy("Value Iteration policy (numerical optimum for this model)", vi_policy, c)
    print_policy("Q-learning policy (learned approximation)", q_policy, c)
    agreement = sum(vi_policy[x] == q_policy[x] for x in env.states)
    vi_values = evaluate_policy(env, vi_policy)
    q_values = evaluate_policy(env, q_policy)
    print(f"\nPolicy agreement: {agreement}/{len(env.states)} states")
    print(f"Expected discounted score from (0,0): VI={vi_values[0,0]:.4f}, Q={q_values[0,0]:.4f}")
    print(f"Worst state value loss of learned policy: {max(vi_values[x]-q_values[x] for x in env.states):.4f}")
    print("Q-learning is approximate; agreement is not guaranteed after finite training.")


if __name__ == "__main__":
    main()
