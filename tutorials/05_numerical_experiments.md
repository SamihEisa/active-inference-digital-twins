# Tutorial 5 — Numerical EFE experiments and sensitivity analysis

**Learning goal:** check both EFE decompositions numerically and test how sensing quality and outcome preferences change a choice.

## 1. A canonical one-modality example

Consider a predicted hidden-state distribution \(q(s)\), observation matrix \(A_{o,s}\), and strictly positive normalized outcome preferences \(C_o=P_{\rm pref}(o)\).

Define \(q(o)=Aq(s)\). Then compute

\[
G=-\sum_o q(o)\ln C_o-\left[H(q(o))-\sum_s q(s)H(A_{:,s})\right].
\]

The risk-plus-ambiguity expression is

\[
G=D_{\rm KL}(q(o)\Vert C)+\sum_s q(s)H(A_{:,s}).
\]

These must match numerically (up to floating-point error) under the specified assumptions.

```python
import numpy as np
from active_dt_tutorial import entropy, kl_divergence

q_s = np.array([.2,.6,.2])
A = np.array([[.90,.05,.02],[.08,.90,.08],[.02,.05,.90]])
pref = np.array([.90,.09,.01])
q_o = A @ q_s
ig = entropy(q_o) - sum(q_s[s] * entropy(A[:,s]) for s in range(3))
G_prag_epi = -q_o @ np.log(pref) - ig
G_risk_amb = kl_divergence(q_o,pref) + sum(q_s[s]*entropy(A[:,s]) for s in range(3))
print("Pragmatic-epistemic:", G_prag_epi)
print("Risk+ambiguity:", G_risk_amb)
assert np.isclose(G_prag_epi, G_risk_amb)
```

## 2. Observation accuracy parameter

Construct an increasingly accurate three-state diagnostic likelihood:

\[
A(\alpha)=\alpha I+(1-\alpha)\frac{\mathbf 1\mathbf 1^\top}{3},
\quad 0\le\alpha\le1.
\]

```python
for alpha in (0.0, .25, .5, .75, 1.0):
    A_alpha = alpha*np.eye(3) + (1-alpha)*np.ones((3,3))/3
    q_o = A_alpha @ q_s
    ig = entropy(q_o) - sum(q_s[s]*entropy(A_alpha[:,s]) for s in range(3))
    print(f"alpha={alpha:.2f}  I(S;O)={ig:.5f}")
```

At \(\alpha=0\), measurements carry no state information. At \(\alpha=1\), the observation reveals the hidden state perfectly and information gain equals \(H(S)\).

## 3. Preference sensitivity

Repeat the canonical EFE calculation with \(C=(.90,.09,.01)\), \((.5,.3,.2)\) and \((1/3,1/3,1/3)\). Note that preferences over a diagnostic readout produce *diagnostic-label* utility, not necessarily *asset-health* utility.

## 4. Compare actions in the toy DT

```python
import numpy as np
from active_dt_tutorial import default_model
from active_dt_tutorial.planning import one_step_metrics
model = default_model()
belief = np.array([.2,.6,.2])
for action in ("Wait","Inspect","Repair"):
    m = one_step_metrics(model, belief, action)
    print(action, "preference=", round(m["preference_cost"],3),
          "IG=", round(m["information_gain"],3),
          "cost=",m["action_cost"],
          "J=", round(m["objective"],3))
```

**Important:** this last comparison uses the two-modality EFE-inspired objective from Tutorial 6, not the exact single-modality EFE used in the first example.

**Exercise:** vary inspection action cost between zero and one; identify conditions under which inspection becomes less appealing despite higher epistemic value.
