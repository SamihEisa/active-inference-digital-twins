# Tutorial 1 — Dynamic Bayesian Networks and POMDPs

**Learning goal:** distinguish probabilistic temporal modeling from sequential decision-making under uncertainty.

## 1. Dynamic Bayesian network (DBN)

A DBN describes how a hidden state evolves and generates measurements:

\[
P(s_{0:T},o_{1:T})=P(s_0)\prod_{t=1}^T P(s_t\mid s_{t-1})P(o_t\mid s_t).
\]

For a three-level deterioration model, let \(S_t\) be Healthy, Degraded or Damaged. A sensor reports one of three diagnostic outcomes. A DBN can infer damage states; on its own it does **not** prescribe a maintenance intervention.

## 2. Partially observable Markov decision process (POMDP)

A POMDP adds actions, action-dependent transitions, and a reward or cost objective:

\[
P(s_{t+1}\mid s_t,a_t)=B^{a_t}_{s_{t+1},s_t},\quad
P(o_{t+1}\mid s_{t+1},a_t)=A^{a_t}_{o_{t+1},s_{t+1}}.
\]

The agent cannot directly observe \(S_t\), so it maintains a *belief* \(b_t(s)\). A policy determines which action to take based on available information. In a classical POMDP, a general policy maps beliefs or observation histories to actions. In our later tutorials, a **fixed action sequence** is an *open-loop plan*, not a fully observation-contingent policy.

## 3. Graphical interpretation

```text
DBN:
S(t) ------> S(t+1) ------> S(t+2)
 |             |               |
 v             v               v
O(t)          O(t+1)          O(t+2)

Controlled model:
S(t) --[action a(t)]--> S(t+1)
                          |
                          v
                       O(t+1)
                          |
                          v
                    updated belief
                          |
                          v
                     next action
```

## 4. Why this matters for digital twins

A digital twin uses observations to synchronize its internal estimate with a changing physical asset. A DBN is a reasonable representation for state estimation; a POMDP becomes useful when the twin decides to **inspect**, **repair**, or **wait**. In active inference, preferred future observations and epistemic value are encoded in a generative planning objective rather than conventional reward alone.

## 5. Try it

```python
import numpy as np
from active_dt_tutorial import default_model
model = default_model()
b = np.array([0.2, 0.6, 0.2])
for action in ("Wait", "Inspect", "Repair"):
    print(action, model.B[action] @ b)
```

Compare how waiting and repairing change the *predicted physical state*; inspection in the toy model changes the diagnostic precision, not the state transition.

**Exercise:** replace `B["Inspect"]` with a transition that modestly increases deterioration (inspection downtime or physical disturbance). Discuss the modeling justification and resulting ethical/safety considerations.
