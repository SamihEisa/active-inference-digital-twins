# Active Inference for Digital Twins

A progressively developed **research study repository**: mathematical foundations, reproducible toy implementations, and a source-grounded guide to the [ActiveDT](https://github.com/MatteoTorzy/activeDT) prototype.

## Scope and status

- **Tutorials 1–8:** structured notes in `tutorials/`, from DBNs and POMDPs through Bayesian filtering, variational and expected free energy, factorized observations, trajectory information gain, and an ActiveDT source-code map.
- **Executable examples:** dependency-light NumPy implementation in `src/active_dt_tutorial/`.
- **Tests:** `python -m pytest -q` checks matrix convention, posterior normalization, VFE identity, mutual information, and multi-step entropy inequalities.
- **Research notebook:** `docs/research_notes.md` documents differences between our teaching model and the original paper.

**Important:** The three-state Healthy/Degraded/Damaged model is a *teaching example*, not a reproduction of Torzoni et al.'s bridge-damage simulations. We do **not** claim the original prototype has been reproduced, or that its supplied datasets/models have been run. Source code references in Tutorial 8 were inspected directly.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m pytest -q
python -m active_dt_tutorial.demo
```

Python 3.10+; NumPy and SciPy for the toy calculations. The original prototype has additional requirements (PyMDP, TensorFlow and its datasets), and is intentionally not vendored here.

## Reading sequence

| No. | Topic | Key capability |
|---|---|---|
| [01](tutorials/01_dbn_vs_pomdp.md) | DBN vs POMDP | Distinguish dynamics from decision problems |
| [02](tutorials/02_bayesian_filtering.md) | Bayesian filtering | Predict–observe–update |
| [03](tutorials/03_policies.md) | Planning and policies | Enumerate and compare fixed sequences |
| [04](tutorials/04_vfe_efe.md) | VFE and EFE | Derive variational identities and limitations |
| [05](tutorials/05_numerical_experiments.md) | EFE experiments | Inspect accuracy–risk tradeoffs |
| [06](tutorials/06_factorized_modalities.md) | Factorized observations | Separate physical and diagnostic channels |
| [07](tutorials/07_multistep.md) | Multi-step information gain | Compare trajectory IG and summed marginals |
| [08](tutorials/08_original_activedt.md) | Original ActiveDT code | Map toy concepts to source and identify gaps |

See [notation](docs/notation.md), [troubleshooting](docs/troubleshooting.md), [research notes](docs/research_notes.md), and [references](docs/references.md).

## Reproducibility

The toy code uses **column-stochastic** transition and likelihood matrices: `B[next_state, current_state]`, `A[observation, state]`. Every stochastic column sums to one. Logs use natural logarithms (nats). Zero probabilities are valid, with `0 log 0 := 0`.

## Citation and attribution

This is an independent educational study repository, not an official distribution of ActiveDT. The original study is cited in [references](docs/references.md). The source code in this repository is a fresh, small teaching implementation.
