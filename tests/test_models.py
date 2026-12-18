"""Independent baseline regressions and mathematical consistency checks."""
import collections
import importlib
import json
import math
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace

MODULES = [importlib.import_module(f'model{i}_policies') for i in (1, 2, 3)]
ROOT = Path(__file__).resolve().parents[1]


class ModelTests(unittest.TestCase):
    def test_doctor_policies(self):
        # Transcribed from the PDF images: rows s, columns r.
        references = [
            ['CCEEEE', 'EEEEEE', 'CEEEEE', 'CCEEEE', 'CCEEEE', 'CCEEEE', 'CCCCDD'],
            ['CCEEEE', 'CEEEEE', 'CEEEEE', 'CEEEEE', 'CEEEEE', 'CCEEEE', 'CCCCDD'],
        ]
        for m, rows in zip(MODULES, references):
            env = m.Simulator(m.Config())
            values, policy, _ = m.value_iteration(env)
            self.assertEqual([''.join(policy[s,r] for r in range(6)) for s in range(7)], rows)
            residual = max(abs(max(m.action_values(env,s,values).values())-values[s]) for s in env.states)
            self.assertLess(residual, env.c.tolerance)

    def test_invalid_inputs(self):
        cases = [dict(arrival_rate=float('inf')), dict(discount=float('nan')),
                 dict(tolerance=float('nan')), dict(tolerance=0), dict(training_steps=0),
                 dict(training_steps=1.5), dict(capacity=True), dict(r_max=-1),
                 dict(c1=float('nan')), dict(drop_cost=0), dict(wakeup_cost=-1),
                 dict(seed=2.5), dict(cloud_reduction=float('inf'))]
        for m in MODULES:
            for change in cases:
                with self.subTest(model=m.__name__, change=change):
                    with self.assertRaises(ValueError):
                        m.Simulator(replace(m.Config(), **change))
        for change in [dict(core_cost=float('nan')), dict(cores=True), dict(cores=7)]:
            with self.assertRaises(ValueError):
                MODULES[1].Simulator(replace(MODULES[1].Config(), **change))
        for change in [dict(n=True), dict(n=1), dict(alpha=(0.5,0.4)),
                       dict(mu=(1,float('inf'))), dict(alpha=(1,)), dict(mu=(0,1))]:
            with self.assertRaises(ValueError):
                MODULES[2].Simulator(replace(MODULES[2].Config(), **change))

    def test_transitions_and_samples(self):
        for m in MODULES:
            env = m.Simulator(m.Config(capacity=2, r_max=1))
            states = set(env.states)
            rng = random.Random(31415)
            for s in env.states:
                for a in m.ACTIONS:
                    branches = env.transitions(s,a)
                    self.assertAlmostEqual(sum(p for p,_,_ in branches), 1, places=12)
                    expected = collections.defaultdict(float)
                    for p,nxt,reward in branches:
                        self.assertGreaterEqual(p,0)
                        self.assertIn(nxt,states)
                        self.assertTrue(math.isfinite(reward))
                        expected[nxt,reward] += p
                    observed = collections.Counter(env.step(s,a,rng) for _ in range(12000))
                    self.assertTrue(set(observed).issubset(expected))
                    for event,probability in expected.items():
                        self.assertLess(abs(observed[event]/12000-probability),0.025)

    def test_rewards_and_boundaries(self):
        for m in MODULES:
            env = m.Simulator(m.Config())
            idle = (0,0,0) if m is MODULES[2] else (0,0)
            full = (6,1,5) if m is MODULES[2] else (6,5)
            outcomes = env.arrival_options(idle,'E') if m is MODULES[2] else [(1,*env.arrival(idle,'E'))]
            self.assertTrue(all(reward==3 for _,_,reward in outcomes))
            self.assertEqual(env.base_reward(idle),0.5)
            outcomes = env.arrival_options(full,'E') if m is MODULES[2] else [(1,*env.arrival(full,'E'))]
            self.assertEqual(outcomes,[(1,full,-12)])
            outcomes = env.arrival_options(full,'C') if m is MODULES[2] else [(1,*env.arrival(full,'C'))]
            self.assertEqual(outcomes,[(1,full,-6.5)])
        env = MODULES[1].Simulator(MODULES[1].Config())
        self.assertAlmostEqual(env.base_reward((2,0)), -(0.8*2+0.2*4)/8-1)

    def test_equivalent_models(self):
        a,b,c = MODULES
        v,p,_ = a.value_iteration(a.Simulator(a.Config()))
        w,q,_ = b.value_iteration(b.Simulator(b.Config(cores=1, core_cost=0)))
        u,t,_ = c.value_iteration(c.Simulator(c.Config(n=3,alpha=(0.2,0.3,0.5),mu=(3,3,3))))
        self.assertEqual(p,q)
        for state in v:
            self.assertAlmostEqual(v[state],w[state],places=10)
        for s,j,r in u:
            self.assertAlmostEqual(v[s,r],u[s,j,r],places=10)
            self.assertEqual(p[s,r],t[s,j,r])

    def test_minimal_boundaries(self):
        for m in MODULES:
            env = m.Simulator(m.Config(capacity=1,r_max=0,**({'cores':1} if m is MODULES[1] else {})))
            for s in env.states:
                for a in m.ACTIONS:
                    self.assertAlmostEqual(sum(p for p,_,_ in env.transitions(s,a)),1)
                    self.assertTrue(all(nxt in env.states for _,nxt,_ in env.transitions(s,a)))
            m.value_iteration(env)

    def test_q_learning_on_known_small_problem(self):
        # Deterministic rewards; the unique optimal action is C.
        for m in MODULES:
            q,policy=m.q_learning([(0,0)],lambda s,a,rng:(s,{'E':0,'C':2,'D':-1}[a]),0.5,30000,7)
            self.assertEqual(policy[(0,0)],'C')
            self.assertAlmostEqual(q[(0,0)]['C'],4,places=4)

    def test_cli_exports_and_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            for number in (1,2,3):
                script=str(ROOT/f'model{number}_policies.py')
                extra=['--n','3','--alpha','0.2','0.3','0.5','--mu','4','2','1'] if number==3 else []
                result=subprocess.run([sys.executable,'-B',script,'--steps','500','--edge-reward','4.5',
                                       '--output-dir',directory]+extra,capture_output=True,text=True)
                self.assertEqual(result.returncode,0,result.stderr)
                target=Path(directory)/f'model{number}_results.txt'
                saved=target.read_text(encoding='utf-8')
                self.assertEqual(saved,result.stdout)
                self.assertIn('"edge_reward": 4.5',saved)
                self.assertIn('"states": '+str(114 if number==3 else 42),saved)
                self.assertIn('Full state values:',saved)
                self.assertIn('Q-learning policy',saved)
                self.assertNotIn('evaluated',saved.lower())
                self.assertNotIn('policy_loss',saved)
                self.assertIn('VI estimate of V*, learned max Q',saved)
                target.write_text('OLD RUN MUST BE REPLACED',encoding='utf-8')
                again=subprocess.run([sys.executable,'-B',script,'--steps','1',
                                      '--output-dir',directory]+extra,capture_output=True,text=True)
                self.assertEqual(again.returncode,0,again.stderr)
                self.assertEqual(target.read_text(encoding='utf-8'),again.stdout)
                self.assertNotIn('OLD RUN',target.read_text(encoding='utf-8'))
                self.assertEqual(len(list(Path(directory).iterdir())),number)
                bad=subprocess.run([sys.executable,'-B','-O',script,'--tolerance','nan'],capture_output=True,text=True)
                self.assertEqual(bad.returncode,2)
                self.assertIn('finite',bad.stderr)

    def test_default_result_folder(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            scripts=root/'scripts'
            scripts.mkdir()
            for name in ('model1_policies.py','project_support.py'):
                shutil.copyfile(ROOT/name,scripts/name)
            result=subprocess.run([sys.executable,'-B',str(scripts/'model1_policies.py'),'--steps','1'],
                                  cwd=root,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            target=scripts/'results'/'model1_results.txt'
            self.assertEqual(target.read_text(encoding='utf-8'),result.stdout)
            self.assertFalse((root/'results').exists())

    def test_required_outputs_only(self):
        for module in MODULES:
            self.assertFalse(hasattr(module,'evaluate_policy'))


if __name__ == '__main__':
    unittest.main()
