"""Model 2: m identical cores sharing one finite-capacity edge queue.

Run: python model2_policies.py
Keep model1_policies.py in the same folder; its solvers are reused.
All rewards and the capped-r / discounted-objective assumptions carry over.
Core energy is per uniformized step as specified in the project brief.
Wake-up is charged only for admission into a completely empty system.
"""

from dataclasses import dataclass

from model1_policies import (
    Config as SingleCoreConfig,
    Simulator as SingleCoreSimulator,
    evaluate_policy,
    print_policy,
    q_learning,
    value_iteration,
)


@dataclass(frozen=True)
class Config(SingleCoreConfig):
    cores: int = 2
    core_cost: float = 0.5  # Practice cost per busy core per step.


class Simulator(SingleCoreSimulator):
    def __init__(self, config):
        if not isinstance(config.cores, int) or not 1 <= config.cores <= config.capacity:
            raise ValueError("cores must be an integer between 1 and capacity")
        if config.core_cost < 0:
            raise ValueError("core_cost must be nonnegative")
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
    c = Config()
    env = Simulator(c)
    print("MODEL 2 | E=Edge, C=Cloud, D=Drop")
    print(f"K={c.capacity}, cores={c.cores}, service rate per core={c.service_rate}")
    print(f"R_max={c.r_max}, discount per step={c.discount}, core cost per step={c.core_cost}")
    print("ASSUMPTION: cloud counter saturates at R_max; cloud remains available.")
    print(f"Uniformization rate = {env.rate:g}")
    print("\nTasks | Busy cores | Arrival probability | Departure | Dummy")
    for s in range(c.capacity+1):
        pa, pd, dummy = env.probabilities((s, 0))
        print(f"{s:5} | {env.busy_cores((s,0)):10} | {pa:19.3f} | {pd:9.3f} | {dummy:.3f}")

    _, vi_policy, iterations = value_iteration(env)
    print(f"\nValue Iteration converged in {iterations} iterations.")
    print(f"Training Q-learning with {c.training_steps:,} samples...")
    _, q_policy = q_learning(env.states, env.step, c.discount, c.training_steps, c.seed)
    print_policy("Value Iteration policy", vi_policy, c)
    print_policy("Q-learning policy (approximate)", q_policy, c)
    vi_values = evaluate_policy(env, vi_policy)
    q_values = evaluate_policy(env, q_policy)
    same = sum(vi_policy[x] == q_policy[x] for x in env.states)
    print(f"\nPolicy agreement: {same}/{len(env.states)} states")
    print(f"Expected discounted score from (0,0): VI={vi_values[0,0]:.4f}, Q={q_values[0,0]:.4f}")
    print(f"Worst state value loss of learned policy: {max(vi_values[x]-q_values[x] for x in env.states):.4f}")
    print("Finite Q-learning training does not guarantee an optimal policy.")
    print("Scores use a per-step discount; different uniformization rates change the time horizon.")
    print("Compare physical-time performance across models only with a consistent time convention.")


if __name__ == "__main__":
    main()
