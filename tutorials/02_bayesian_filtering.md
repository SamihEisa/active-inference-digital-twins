# Tutorial 2 — Bayesian filtering with controlled dynamics

**Learning goal:** implement a predict–update loop for a digital twin with hidden states.

## 1. State prediction

Given the current posterior \(b_t\) and chosen action \(a_t\):

\[
b_{t+1}^{-}(s')=\sum_s B^{a_t}_{s',s}b_t(s).
\]

With column-vector conventions this is \(b^-_{t+1}=B^{a_t}b_t\).

## 2. Incorporate an observation

When the next diagnostic observation is \(o\):

\[
b_{t+1}(s')=\frac{A^{a_t}_{o,s'}b_{t+1}^{-}(s')}
{\sum_r A^{a_t}_{o,r}b_{t+1}^{-}(r)}.
\]

The denominator is the *evidence* \(P(o\mid b_t,a_t)\). If it is zero, the assumed model assigns the observation zero probability; do not silently divide by zero.

## 3. Run the example

```python
import numpy as np
from active_dt_tutorial import default_model, bayesian_update

m = default_model()
prior = np.array([0.20, 0.60, 0.20])
# "Inspect" uses a higher-quality diagnostic observation model.
predicted, posterior = bayesian_update(
    prior, m.B["Inspect"], m.A_diagnostic["Inspect"], observation=0
)
print("Prior:", prior)
print("Predicted:", predicted)
print("Posterior after Healthy-like reading:", posterior)
assert np.isclose(posterior.sum(), 1)
```

The **prediction** represents the effect of the action and physical dynamics; the **update** reflects an actual observed diagnostic outcome. Confusing these two steps is a common digital-twin synchronization error.

## 4. Action-dependent sensing

Two actions can yield identical predicted physical beliefs but different posteriors, because they use different likelihoods. Here `B["Wait"] == B["Inspect"]` while `A_diagnostic["Wait"] != A_diagnostic["Inspect"]`.

Try observing index 2 (Damaged-like) instead of 0 and compare.

## 5. Statistical assumptions

- The three states are exhaustive and mutually exclusive.
- Transition matrices are column-stochastic.
- The sensor likelihood used in the update is calibrated for the actual sensing action.
- The model is discrete, Markov, and not yet learned online.

**Exercise:** simulate 30 steps, sampling actual next states and diagnostic observations. Plot state accuracy and belief entropy; try introducing a wrong observation matrix to study model mismatch.
