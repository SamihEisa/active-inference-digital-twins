# Tutorial 8 — Mapping the lessons to the original ActiveDT prototype

**Learning goal:** locate the paper's concepts in the public source code and construct an honest reproduction plan.

## 1. Study versus reproduction

The earlier tutorials build a simplified **three-state teaching model** with actions Wait, Inspect and Repair. It is *not* an implementation of the original bridge experiment in Torzoni et al. (2026). The original implementation has factorized hidden states, learned damage-state estimators, PyMDP inference and a physical-asset simulation. Treat its experimental results as **not reproduced** until the original dependencies, datasets, models, and reported outputs have been run and checked.

**References:** [Original repository](https://github.com/MatteoTorzy/activeDT) and [paper DOI](https://doi.org/10.1016/j.engappai.2026.114519).

## 2. What `main.py` actually sets up

The entry point imports `GetModel`, `PhysicalAsset`, `DigitalAsset`, `ActiveInfLoop`. It loads TensorFlow/Keras classifiers and regressors, statistics and a confusion matrix, plus precomputed length-four policies. Its four actions are:

```python
possible_actions = np.array([
    "do_nothing",
    "maintenance_action",
    "restrict_operations",
    "read",
])
```

It constructs an active-inference agent via `GetModel.get_model(...)`, a separate ground-truth agent, the simulated physical asset, and the digital asset. It then calls `active_bridge.simulate(n_steps=60, n_obs=1, prediction=True)`.

The data/models are **not present in this study repo**; obtaining and verifying them is part of the reproduction work.

## 3. Generative model

The original `src/generative_model.py` builds `A\), \(B\), \(C\), and \(D\) arrays:

| Array | Meaning in PyMDP | Source-level observation |
|---|---|---|
| \(A\) | Outcome likelihoods | Two modalities: digital-state estimate and observed action |
| \(B\) | Factorized controlled transitions | Damage location, damage level, epistemic-mode switch |
| \(C\) | Preferences over outcomes | Penalties for damage severity and action-related outcomes |
| \(D\) | Initial state priors | Includes a one-hot initial prior for damage level |

In the code, `A[0]` incorporates an empirical classifier confusion matrix, while an epistemic switch controls observation uncertainty. `B[1]` describes damage-level deterioration/recovery under the four actions. `B[2]` switches epistemic mode for the `read` action. The preference `C[1]` gives action-related utility values; this is a crucial difference from the toy model's explicit action-cost dictionary.

**Careful notation:** the original code stores PyMDP object arrays whose dimensions depend on *multiple hidden factors*, rather than a single \(3\times3\) matrix. Do not simply substitute the toy matrices into its code and expect equivalent behavior.

## 4. Runtime loop

The public `src/active_inference_loop.py` calls

```python
qs = digital_asset.agent.infer_states(obs_idx)
q_pi, efe = digital_asset.agent.infer_policies()
action = digital_asset.agent.sample_action()
```

It also sums policy posterior masses for each first action, monitors the resulting action probabilities, and compares estimated results to a ground-truth/oracle-like agent. The actual controller–asset coupling includes neural prediction of damage state and simulation of the chosen physical intervention.

## 5. Transition learning and uncertainty

The original project uses `pymdp` for posterior inference and learning. A *generic* illustrative Dirichlet transition update is

\[
\widehat{b}_{:,:,a}
\leftarrow b_{:,:,a}
+\eta\;Q(S_t)\otimes Q(S_{t-1}),
\]

followed by column normalization to get a transition expectation. The outer-product expression is a **mean-field approximation**, not automatically the exact posterior expected transition-count matrix in a coupled smoothing model. Establish how the original code's PyMDP version computes updates before claiming alignment.

## 6. Reproduction checklist

- [ ] Obtain and check the original repository commit and license.
- [ ] Check required Python, PyMDP, TensorFlow and Keras versions.
- [ ] Obtain all datasets, trained classifier/regressor artifacts, confusion matrix, and saved policies.
- [ ] Pin seeds and save environment plus data/model hashes.
- [ ] Run original `main.py` without modifying source logic.
- [ ] Match trajectories, intervention counts, belief histories and figures to the published results.
- [ ] Evaluate sensitivity to model mismatch, sensing noise and preference specification.
- [ ] Separately compare the teaching model and original model without equating their metrics.

## 7. Research extension to explore

The main research question is not whether active inference can select an intervention in a toy environment. It is how a digital twin can combine **continuous Bayesian updates**, **credibility-aware evidence**, and **runtime VVUQ gates** when model mismatch or uncertain sensing could cause risky interventions.

Possible next experiment: keep the original simulated physical process, introduce controlled observation bias or drift, and compare (i) the original decision policy, (ii) a conservative uncertainty-gated planner, and (iii) an information-seeking planner. Define quantitative safety, calibration, responsiveness, and intervention-cost metrics *before* evaluating.

See [research notes](../docs/research_notes.md) for distinctions that must be maintained.
