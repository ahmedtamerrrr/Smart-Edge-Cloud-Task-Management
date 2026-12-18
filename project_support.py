"""Shared input validation, command-line interface, and result reporting.

Only Python's standard library is required. Model dynamics remain in each model.
"""
import argparse
import json
import math
import sys
from contextlib import redirect_stdout
from dataclasses import asdict, fields
from pathlib import Path


def finite(name, value, minimum=None, strict=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if minimum is not None and (value <= minimum if strict else value < minimum):
        raise ValueError(f"{name} must be {'greater than' if strict else 'at least'} {minimum}")


def integer(name, value, minimum=None):
    if type(value) is not int or (minimum is not None and value < minimum):
        raise ValueError(f"{name} must be an integer" + (f" >= {minimum}" if minimum is not None else ""))


def validate_config(c, multiclass=False):
    integer('capacity', c.capacity, 1)
    integer('r_max', c.r_max, 0)
    integer('training_steps', c.training_steps, 1)
    integer('seed', c.seed)
    finite('arrival_rate', c.arrival_rate, 0, True)
    if not multiclass:
        finite('service_rate', c.service_rate, 0, True)
    finite('discount', c.discount, 0, True)
    if c.discount >= 1:
        raise ValueError('discount must be less than 1')
    finite('tolerance', c.tolerance, 0, True)
    for name in ('edge_reward', 'cloud_reward', 'cloud_reduction', 'overflow_cost',
                 'wakeup_cost', 'idle_bonus', 'c1', 'c2'):
        finite(name, getattr(c, name), 0)
    finite('drop_cost', c.drop_cost, 0, True)
    if multiclass:
        integer('n', c.n, 2)
        if not isinstance(c.alpha, (tuple, list)) or not isinstance(c.mu, (tuple, list)):
            raise ValueError('alpha and mu must be vectors')
        if len(c.alpha) != c.n or len(c.mu) != c.n:
            raise ValueError('alpha and mu must each contain exactly n values')
        for p in c.alpha:
            finite('class probability', p, 0)
        if not math.isclose(sum(c.alpha), 1, abs_tol=1e-12, rel_tol=0):
            raise ValueError('class probabilities must sum to 1')
        for rate in c.mu:
            finite('class service rate', rate, 0, True)
    if hasattr(c, 'cores'):
        integer('cores', c.cores, 1)
        if c.cores > c.capacity:
            raise ValueError('cores must not exceed capacity')
        finite('core_cost', c.core_cost, 0)
    gamma = c.arrival_rate + (max(c.mu) if multiclass else getattr(c, 'cores', 1)*c.service_rate)
    finite('uniformization rate', gamma, 0, True)
    # Reject finite inputs whose derived reward arithmetic would overflow.
    for name, value in [('holding cost', c.c1*c.capacity+c.c2*c.capacity*c.capacity),
                        ('cloud reward at cap', c.cloud_reward-c.cloud_reduction*c.r_max),
                        ('total core cost', getattr(c, 'core_cost', 0)*getattr(c, 'cores', 1))]:
        finite(name, value)


def run_model(namespace, number):
    Config, Simulator = namespace['Config'], namespace['Simulator']
    defaults = Config()
    parser = argparse.ArgumentParser(description=f'Model {number}: uniformized discounted MDP and Q-learning')
    for field in fields(defaults):
        name, default = field.name, getattr(defaults, field.name)
        if number == 3 and name == 'service_rate':
            continue  # Model 3 uses the vector --mu instead.
        flag = '--steps' if name == 'training_steps' else '--'+name.replace('_', '-')
        kwargs = dict(dest=name, default=default, help=f'default: {default}')
        if name in ('alpha', 'mu'):
            kwargs.update(type=float, nargs='+')
        else:
            kwargs['type'] = int if type(default) is int else float
        parser.add_argument(flag, **kwargs)
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parent/'results',
                        help='Result folder; each run replaces modelN_results.txt (default: results beside the scripts)')
    args = vars(parser.parse_args())
    output = args.pop('output_dir')
    for name in ('alpha', 'mu'):
        if name in args:
            args[name] = tuple(args[name])
    try:
        c = Config(**args)
        env = Simulator(c)
    except (ValueError, OverflowError) as error:
        parser.error(str(error))
    output.mkdir(parents=True, exist_ok=True)
    target = output/f'model{number}_results.txt'
    # Opening in write mode removes this model's old output before training starts.
    with target.open('w', encoding='utf-8') as stream:
        with redirect_stdout(ResultOutput(sys.stdout, stream)):
            print(f'Results file: {target.resolve()}', flush=True)
            try:
                solve_and_report(namespace, number, c, env)
            except BaseException:
                print('\nRun did not complete; the output above belongs to this interrupted or failed run.', flush=True)
                raise


class ResultOutput:
    """Show the same output in the terminal and the model's current result file."""
    def __init__(self, terminal, stream):
        self.terminal = terminal
        self.stream = stream

    def write(self, text):
        self.terminal.write(text)
        self.stream.write(text)
        self.stream.flush()
        return len(text)

    def flush(self):
        self.terminal.flush()
        self.stream.flush()


def solve_and_report(namespace, number, c, env):
    print(f'MODEL {number} | E=Edge, C=Cloud, D=Drop', flush=True)
    print('Configuration:', json.dumps(asdict(c), sort_keys=True))
    print(f'Uniformization rate={env.rate:g}; states={len(env.states)}')
    print('Convention: pre-event costs; per-step discount; saturated cloud counter; cloud remains available at cap.')
    vi_values, vi_policy, iterations = namespace['value_iteration'](env)
    print(f'Value Iteration converged in {iterations} iterations.', flush=True)
    print(f'Training Q-learning on {c.training_steps:,} samples...', flush=True)
    q, q_policy = namespace['q_learning'](env.states, env.step, c.discount, c.training_steps, c.seed)
    namespace['print_policy']('Value Iteration policy', vi_policy, c)
    namespace['print_policy']('Q-learning policy (approximate)', q_policy, c)
    print('\nFull state values: VI estimate of V*, learned max Q')
    for state in env.states:
        print(f'{state}: {vi_values[state]:.6f}  {max(q[state].values()):.6f}')
    metrics = dict(iterations=iterations, training_steps=c.training_steps,
                   states=len(env.states),
                   agreement=sum(vi_policy[s] == q_policy[s] for s in env.states))
    print('\nMetrics:', json.dumps(metrics, indent=2))
    print('Finite Q-learning training does not guarantee exact policy agreement.')
    print('Cross-model physical-time comparisons require consistent discount/reward time conventions.')
