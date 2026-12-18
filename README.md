# Edge-to-cloud task offloading

NETW 709 Performance Modeling project. The three models choose Edge (E), Cloud
(C) or Drop (D) for incoming tasks using value iteration and Q-learning.

## Files to keep

```text
performance/
  model1_policies.py       Single-core model
  model2_policies.py       Multi-core model
  model3_policies.py       Multi-class model
  project_support.py      Required shared input, validation and output helpers
  README.md               These instructions
  deliverables/
    final_report.pdf      Final six-page report
    final_presentation.pptx  Final 10-slide presentation, editable in PowerPoint
    mathematical_formulation.md  Complete transitions and boundary equations
  results/
    model1_results.txt    Latest complete Model 1 output
    model2_results.txt    Latest complete Model 2 output
    model3_results.txt    Latest complete Model 3 output
  tests/
    test_models.py        Regression and consistency checks
```

## Run

Use Python 3.10 or newer. The model code uses only Python's standard library,
so no package installation is needed. Keep all four Python files together.
In a terminal opened in this folder:

```powershell
python model1_policies.py
python model2_policies.py
python model3_policies.py
```

Each run prints its configuration, policy tables, VI values, learned maximum
Q-values, iteration counts and action agreement. It automatically overwrites
only that model's results/modelN_results.txt file. Invalid input preserves the
previous result; interrupted runs are marked incomplete. Default output paths
are relative to the scripts, so running from an editor also saves here.

Save source edits before running. Command-line settings override defaults:

```powershell
python model1_policies.py --steps 2000000 --seed 7
python model2_policies.py --cores 2 --core-cost 0.5
python model3_policies.py --n 2 --alpha 0.8 0.2 --mu 4 1 --steps 60000000 --seed 7
python model3_policies.py --help
```

All reward and penalty weights, arrival/service rates, capacities and solver
settings are adjustable. Model 3 uses the mu vector, not the inherited scalar
service_rate. Its class probabilities must sum to one.

## Current results

| Model | Q-learning updates | Seed | VI sweeps | Action agreement |
|---|---:|---:|---:|---:|
| 1 | 2,000,000 | 7 | 70 | 42/42 |
| 2 | 2,000,000 | 7 | 65 | 42/42 |
| 3, alpha=(0.8,0.2), mu=(4,1) | 60,000,000 | 7 | 65 | 78/78 |

Models 1 and 2 match the instructor's supplied policies. Model 3 compares its
learned policy with its own VI solution. Finite Q-learning training does not
guarantee full agreement for other seeds or configurations. Model 3's default
training budget can take several minutes.

The cloud counter saturates at R_max and cloud remains available. Model 2 uses
a cost of 0.5 per busy core per step. These documented assumptions cover values
the instructor left unspecified. Discounting is per uniformized step, so raw
scores across models do not represent identical physical-time horizons.

## Checks

```powershell
python -B -m unittest discover -s tests -v
```

The checks cover the doctor policies, event probabilities, boundary rewards,
simulated transitions, equivalent-model reductions, parameter validation and
automatic result-file replacement. They do not overwrite the saved results.

Open the final report and presentation from deliverables. The presentation is
the short project overview, not the earlier detailed code walkthrough.
