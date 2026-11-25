# Research notes: from educational model to the published ActiveDT prototype

## Separation of implementations

The repository's three hidden states (Healthy, Degraded, Damaged), actions (Wait, Inspect, Repair), and two synthetic three-outcome observation modalities are **our teaching abstraction**, not the published model. Results from `src/active_dt_tutorial` cannot be reported as reproduction results for the original paper.

## Source-grounded mapping (original GitHub code)

The original [`main.py`](https://github.com/MatteoTorzy/activeDT/blob/main/main.py) constructs a `GetModel`, `PhysicalAsset`, `DigitalAsset` and `ActiveInfLoop`. Its action names are `do_nothing`, `maintenance_action`, `restrict_operations`, `read`. It loads pretrained Keras classifiers/regressors and data products (including `confusion_digital_estimate.npy` and `epistemic_policy_load_4`), and calls `simulate(n_steps=60, n_obs=1, prediction=True)`.

The original [`src/generative_model.py`](https://github.com/MatteoTorzy/activeDT/blob/main/src/generative_model.py) creates PyMDP `A, B, C, D` arrays for **three hidden state factors** (damage location, damage level, and an epistemic/non-epistemic switch) and **two observation modalities** (digital damage state estimation and action observation). Controlled transitions are factorized, including a transition on the epistemic switch for `read`. The preference array `C` includes both damage severity and action-observation costs. This is materially different from our toy physical/diagnostic likelihood construction.

The original [`src/active_inference_loop.py`](https://github.com/MatteoTorzy/activeDT/blob/main/src/active_inference_loop.py) calls `agent.infer_states(obs_idx)`, `agent.infer_policies()`, and `agent.sample_action()`, calculates first-action marginals across the policy posterior, and executes the selected action in the physical-asset simulator. The repository also computes an oracle-like ground-truth comparison.

## Next source-level checks before claiming reproduction

- Inspect all branches of `digital_asset.py` and the PyMDP version/API used.
- Confirm exact policy enumeration, parameter-learning update and objective enabled by `info_gain=True`.
- Establish deterministic fixture(s), preprocessing, availability and licensing of the original model/data archives.
- Match published figures and metrics with an execution record, dependency lockfile, hashes, seeds and environment details.
- Compare the paper's mathematical definitions to the implemented PyMDP `infer_policies` behavior for the pinned version.

## Research questions

1. How does model mismatch affect epistemic actions and policy selection?
2. How should a runtime DT distinguish observation-quality interventions from physical interventions?
3. Can uncertainty and credibility gates improve safe continual updating without suppressing useful exploration?
4. How can trajectory information gain be approximated tractably under longer horizons?

These are research directions, **not** claims established by the tutorial experiments.
