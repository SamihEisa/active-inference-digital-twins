# Troubleshooting the tutorial notebooks and scripts

These issues arose during the iterative tutorial development.

## 1. KL divergence dimension mismatch

**Symptom:** shapes of `p` and `q` differ or broadcasting gives nonsense.

**Fix:** check `p.shape == q.shape` *before* masking. Apply the same mask (`p > 0`) to both arrays, and return infinity if `q` has zero mass where `p` is positive. See `inference.kl_divergence`.

## 2. `assert np.all(B[action] > 0)` fails

**Cause:** valid transitions can have probability **zero** (e.g., an impossible recovery under Wait).

**Fix:** assert `>= 0` and check each **column** sums to one. Zero probabilities are legitimate; do not add epsilon merely to placate an invalid assertion.

## 3. `KeyError: 'Repair'`

**Cause:** action listed in `ACTIONS` but absent from `B` or another action-indexed dictionary.

**Fix:** ensure all three `B` keys—`Wait`, `Inspect`, `Repair`—exist. Re-run the defining cell or restart the kernel after editing a notebook.

## 4. `TypeError: 'set' object is not subscriptable`

**Cause:** `ACTIONS = {"Wait", "Inspect", "Repair"}` creates an unordered set.

**Fix:** use an ordered tuple: `ACTIONS = ("Wait", "Inspect", "Repair")`; then `ACTIONS[int(np.argmax(q_action))]` works.

## 5. Expected free energy equals the wrong quantity

Check whether the objective uses: normalized outcome preferences; physical outcomes versus diagnostic observations; one-step versus trajectory information gain; action costs; and exact expected free energy versus the explicitly named **EFE-inspired** objective.

## 6. Multi-step runtime grows quickly

With three states, two modalities of three observations each, and horizon four, there are \(9^4=6561\) observation sequences per open-loop policy, and \(3^4=81\) policies. The forward recursion avoids hidden-state trajectory enumeration but *does not* avoid exponential observation-sequence growth. Start with horizon 1–3 when debugging.
