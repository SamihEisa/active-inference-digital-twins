# Tutorial 6 — Factorized generative models for digital twins

**Learning goal:** distinguish physical consequences from diagnostic evidence in a multi-modal generative model.

## 1. Why one outcome channel is insufficient

A twin may generate two very different outcomes:

- **Physical outcome** \(O^p\): Safe, Warning, Unsafe.
- **Diagnostic outcome** \(O^d\): Healthy-like, Degraded-like, Damaged-like.

The diagnostic may be inaccurate or obtained only when an action gathers data; the physical outcome expresses actual operating risk. Preferring *Healthy-like readings* makes the agent want reassuring reports, not necessarily correct diagnoses.

## 2. Factorization

Assume conditional independence of the two outcomes **given the future state and action**:

\[
Q(s',o^p,o^d\mid b,a)
=(B^ab)_{s'}A^p_{o^p,s'}A^{d,a}_{o^d,s'}.
\]

Each column of \(A^p\), \(A^{d,a}\), and \(B^a\) sums to one. In the toy model we *observe both modalities* after every action, with `Inspect` yielding sharper diagnostics. Real applications may need explicit missing observations or sampling policies.

## 3. Preference and epistemic terms

Place preferences only on physical outcomes, \(P_{\rm pref}(O^p)\), while retaining both modalities in the expected information gain. Define a practical score

\[
J(a)=
-\mathbb E\ln P_{\rm pref}(O^p)
-\lambda I(S';O^p,O^d\mid a)
+c(a).
\]

This is an **EFE-inspired design choice**; assigning physical-only preferences without a joint preferred-outcome distribution does not automatically recover a canonical EFE identity.

The exact **joint** information gain is

\[
I(S';O^p,O^d)
=H(O^p,O^d)-H(O^p,O^d\mid S').
\]

Under conditional independence,

\[
H(O^p,O^d\mid S')
=H(O^p\mid S')+H(O^d\mid S').
\]

But **generally**
\(I(S';O^p,O^d)\ne I(S';O^p)+I(S';O^d)\)!
The latter double-counts redundant evidence.

## 4. Run the factorized example

```python
import numpy as np
from active_dt_tutorial import default_model
from active_dt_tutorial.planning import one_step_metrics, information_gain

m = default_model()
b = np.array([.2,.6,.2])
for a in ("Wait","Inspect","Repair"):
    q = m.B[a] @ b
    joint = m.likelihood(a)
    print(a, "joint likelihood shape", joint.shape,
          "I(S;Op,Od)", round(information_gain(q,joint),4),
          "score", round(one_step_metrics(m,b,a)["objective"],4))
```

Compare `Inspect` to `Wait`: physical transition is identical but the diagnostic channel differs. Compare `Repair` to `Wait`: repair changes the physical transition and carries a larger cost.

## 5. Connections to medical digital twins

In a gait-monitoring digital twin, a *physical* mobility outcome (e.g., decline in functional walking) should not be conflated with an *observation* outcome (e.g., a noisy IMU classification). Better diagnostic quality is epistemically helpful even when it confirms a concerning state. This is a conceptual analogy, not a clinical validation.

**Exercises:** suppress one modality and recalculate IG; increase sensor noise; model missing diagnostic readings; contrast independent sensors with perfectly redundant sensors.
