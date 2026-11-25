# Tutorial 7 — Multi-step active inference with factorized observations

**Learning goal:** compare the sum of marginal one-step information gains with the information gained about the **entire hidden-state trajectory** under a fixed action sequence.

## 1. The horizon-four problem

With three actions and a planning horizon of four, there are \(3^4=81\) open-loop plans. Two three-outcome observation modalities combine into \(9\) possible joint outcomes each step. Hence there are \(9^4=6561\) possible observation sequences for a given plan.

Let \(S_{1:H}\) denote the future hidden-state trajectory, and \(O_{1:H}=(O^p_{1:H},O^d_{1:H})\) the outcomes. An alternative sequence-level objective is

\[
J_{\rm trajectory}(\pi)=
\sum_{k=1}^H
\left[-\mathbb E\ln P_{\rm pref}(O^p_k)+c(a_{k-1})\right]
-I(S_{1:H};O_{1:H}\mid\pi).
\]

It is still a deliberately defined **EFE-inspired** objective. It values the *joint* information in the entire observation history rather than counting the same information repeatedly.

## 2. Marginal versus trajectory epistemic value

The simple stagewise heuristic uses

\[
\sum_{k=1}^H I(S_k;O_k\mid\pi).
\]

This quantity can double-count recurring information about correlated states. The trajectory expression is

\[
I(S_{1:H};O_{1:H}\mid\pi)
=H(O_{1:H}\mid\pi)-H(O_{1:H}\mid S_{1:H},\pi).
\]

Because emissions are independent across time *conditional on the full state trajectory*,

\[
H(O_{1:H}\mid S_{1:H},\pi)
=\sum_{k=1}^H\mathbb E_{Q(S_k\mid\pi)}
\left[H(O_k\mid S_k,a_{k-1})\right].
\]

And because physical and diagnostic modalities are conditionally independent given each state, the emission entropy at step \(k\) is the sum of their conditional entropies.

For this model, trajectory IG cannot exceed the sum of contemporaneous marginal information gains; the test suite checks this inequality on several sequences. The inequality follows by the chain rule and conditional-independence structure, not from a universal property of arbitrary random variables.

## 3. Forward recursion for observation sequence entropy

Instead of enumerating all state paths, track \(\alpha_k(h_k,s_k)=P(h_k,s_k\mid\pi)\), where \(h_k\) is the observation prefix. Initialize \(\alpha_0(\varnothing,s_0)=b_0(s_0)\), and for each candidate outcome \(o_k\):

\[
\alpha_k(h_{k-1},o_k,s_k)=
P(o_k\mid s_k,a_{k-1})
\sum_{s_{k-1}}B^{a_{k-1}}_{s_k,s_{k-1}}
\alpha_{k-1}(h_{k-1},s_{k-1}).
\]

After step \(H\), sum over \(s_H\) to obtain \(P(o_{1:H}\mid\pi)\). Its entropy is computed directly. This is exact for the toy model, but the number of observation prefixes still increases exponentially with horizon.

## 4. Run and validate

```python
import numpy as np
from active_dt_tutorial import default_model, enumerate_policies
from active_dt_tutorial.planning import (
    one_step_metrics, trajectory_information_gain, policy_posterior
)

m = default_model()
b = np.array([.20,.60,.20])
for a in ("Wait", "Inspect", "Repair"):
    marginal = one_step_metrics(m,b,a)["information_gain"]
    trajectory = trajectory_information_gain(m,(a,),b)
    assert np.isclose(marginal, trajectory, atol=1e-9)

policy = ("Inspect", "Wait", "Repair", "Inspect")
rows = enumerate_policies(m,b,horizon=4)
stage = next(r for r in rows if r["policy"] == policy)
trajectory_ig = trajectory_information_gain(m,policy,b)
print("Sum of marginal IG:", stage["epistemic"])
print("Trajectory IG:", trajectory_ig)
assert trajectory_ig >= -1e-9
assert trajectory_ig <= stage["epistemic"] + 1e-9

q_policy, action_probs = policy_posterior(rows, precision=4)
print("First-action probabilities:", action_probs)
```

## 5. Compare different objectives explicitly

The code's `enumerate_policies` computes \(J_{\rm stage}\). To obtain the trajectory score for each plan, replace *only its epistemic component*:

```python
traj_scored = [
    (r["pragmatic"] + r["cost"] -
     trajectory_information_gain(m, r["policy"], b), r["policy"])
    for r in rows
]
print("Best trajectory-score plan:", min(traj_scored))
```

Do not label the resulting number exact canonical expected free energy without deriving a complete preference-augmented trajectory generative model.

## 6. What is missing for full active inference?

The open-loop plans do not branch on future readings. A practical controller can choose the first action, observe, update its belief using Tutorial 2, then replan; this is receding-horizon planning. **Observation-contingent** future policies require a richer policy tree or a dynamic program over beliefs.

**Exercises:** test horizons 1–4; calculate IG when observations are almost deterministic; explore a truncated prefix-beam approximation for horizons beyond four.
