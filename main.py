"""Step 2: single-core simulation with rewards and penalties.

Run: python main.py
Practice parameters only; the routing rule does not optimize the score yet.
"""

import random


def arrival_outcome(action, s, r, capacity):
    """Return new edge count, cloud count, event score, and explanation.

    r is a cumulative cloud count in this introductory finite simulation.
    The final finite-state model will need an explicit R_max boundary rule.
    """
    edge_reward = 10.0
    cloud_base_reward = 5.0
    cloud_reduction = 0.5
    drop_penalty = 3.0
    overflow_penalty = 20.0
    wakeup_penalty = 4.0

    if action == "E":
        if s == capacity:
            return s, r, -overflow_penalty, "EDGE attempted while full: overflow -20"
        wakeup = wakeup_penalty if s == 0 else 0.0
        return s + 1, r, edge_reward - wakeup, f"EDGE +10, wake-up -{wakeup:g}"
    if action == "C":
        # Calculate reward using tasks ALREADY offloaded, then increment r.
        reward = cloud_base_reward - cloud_reduction * r
        return s, r + 1, reward, f"CLOUD +5 - 0.5*{r} = {reward:+g}"
    if action == "D":
        return s, r, -drop_penalty, "DROP -3"
    raise ValueError("Action must be E, C, or D")


def simulate():
    capacity = 3  # Total tasks, including the one being processed.
    arrival_rate = 2.0
    service_rate = 3.0
    number_of_steps = 20
    rng = random.Random(7)

    # Holding cost is per unit time; idle bonus is per uniformized step.
    c1, c2 = 1.0, 0.5
    idle_bonus = 1.0
    event_rate = arrival_rate + service_rate
    arrival_probability = arrival_rate / event_rate

    edge_tasks = cloud_tasks = completed_tasks = dropped_tasks = 0
    time = total_score = 0.0
    total_event_score = total_holding_cost = total_idle_bonus = 0.0

    print(f"Single-core simulation | capacity K = {capacity}")
    print("Practice rule: Edge if space, otherwise Cloud.\n")
    for step in range(1, number_of_steps + 1):
        time += rng.expovariate(event_rate)
        before = edge_tasks
        # Use occupancy BEFORE the event. Divide the per-time holding rate
        # by the uniformization rate to get its expected cost per step.
        holding_cost = (c1 * before + c2 * before**2) / event_rate
        idle = idle_bonus if before == 0 else 0.0
        event_score = 0.0

        if rng.random() < arrival_probability:
            # Later, the optimizing algorithm will select this action.
            action = "E" if edge_tasks < capacity else "C"
            edge_tasks, cloud_tasks, event_score, event = arrival_outcome(
                action, edge_tasks, cloud_tasks, capacity
            )
            dropped_tasks += action == "D"
        elif edge_tasks > 0:
            edge_tasks -= 1
            completed_tasks += 1
            event = "Task finishes (no extra service reward)"
        else:
            event = "Dummy event: nothing changes"

        step_score = event_score + idle - holding_cost
        total_score += step_score
        total_event_score += event_score
        total_holding_cost += holding_cost
        total_idle_bonus += idle
        print(f"Step {step:2} | time {time:5.2f} | edge {before}->{edge_tasks} | {event}")
        print(f"  Event {event_score:+.2f} + idle {idle:.2f} - holding {holding_cost:.2f}"
              f" = step {step_score:+.2f} | total {total_score:+.2f}")

    print("\nResults")
    print(f"Tasks still at edge: {edge_tasks}")
    print(f"Tasks completed at edge: {completed_tasks}")
    print(f"Tasks sent to cloud: {cloud_tasks}")
    print(f"Tasks deliberately dropped: {dropped_tasks}")
    print(f"Event rewards/penalties: {total_event_score:+.2f}")
    print(f"Idle bonuses: {total_idle_bonus:+.2f}")
    print(f"Holding costs: -{total_holding_cost:.2f}")
    print(f"TOTAL SCORE: {total_score:+.2f}")


if __name__ == "__main__":
    simulate()
