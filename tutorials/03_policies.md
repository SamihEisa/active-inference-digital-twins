# Tutorial 3 — Actions, policies, and multi-step evaluation

**Learning goal:** understand the distinction between a single decision, an open-loop plan and an observation-contingent policy.

## 1. Decision problem

Our toy actions are `Wait`, `Inspect` and `Repair`. Each has a controlled transition matrix \(B^a\), a diagnostic likelihood \(A^{d,a}\), and a cost \(c(a)\).

An **open-loop plan** with horizon \(H\) is \(\pi=(a_t,\ldots,a_{t+H-1})\). It commits to a sequence *without reacting to intermediate readings*. With three possible actions and \(H=4\), it has \(3^4=81\) candidate sequences.

A fully contingent policy is instead \(a_t=\pi(b_t)\) or a function of observation history. We do not solve that more expensive problem in this first module.

## 2. Belief rollouts

Given \(b_t\), predict \(b_{t+k}=B^{a_{t+k-1}}b_{t+k-1}\) under each candidate plan. With no simulated observation update, this is a **predictive marginal** rollout rather than a single realized trajectory.

## 3. Stagewise teaching objective

We evaluate a plan by

\[
J_{\rm stage}(\pi)=\sum_{k=1}^H
\big[
-\mathbb E\log P_{\rm pref}(O_k^p)
-\lambda I(S_k;O_k^p,O_k^d)
+c(a_{k-1})
\big].
\]

Here \(\lambda=1\) by default. This is an **EFE-inspired** score and not an assertion that the expression equals canonical EFE for a particular normalized joint preference model. The physical observation \(O^p\) carries preference; both physical and diagnostic observations contribute information.

## 4. Enumerate plans and compute a policy posterior

```python
import numpy as np
from active_dt_tutorial import default_model, enumerate_policies, policy_posterior

model = default_model()
belief = np.array([.20, .60, .20])
results = enumerate_policies(model, belief, horizon=4)
assert len(results) == 81
best = min(results, key=lambda row: row["objective"])
q_policy, first_actions = policy_posterior(results, precision=4.0)
print("Best fixed sequence:", best["policy"])
print("Posterior over first actions:", first_actions)
```

Policy probabilities follow the Gibbs/softmax choice \(Q(\pi)\propto \exp[-\gamma J(\pi)]\). The first-action posterior **sums** the probabilities of all plans beginning with each action. This avoids mistaking the single best whole sequence for the entire decision distribution.

## 5. How to upgrade to closed-loop planning

After executing only the first chosen action, receive the next observation, perform Bayesian filtering, and replan. This is **receding-horizon control**; it is responsive to data but still uses open-loop rollouts within each planning step. A fully observation-contingent tree explicitly branches on future readings.

**Exercise:** compare horizons 1, 2, 3, 4 and precision values 0.5, 1, 4 and 12. Explain why higher precision makes the action posterior more concentrated.
