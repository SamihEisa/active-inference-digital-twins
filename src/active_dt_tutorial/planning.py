"""One-step and finite-horizon objectives for a factorized toy model.

The stagewise objective is EFE-inspired: preference penalty - information gain
+ action cost. It is NOT necessarily canonical expected free energy.
"""
import itertools
import numpy as np
from scipy.special import softmax
from .model import ACTIONS
from .inference import entropy

def information_gain(predicted_belief, joint_likelihood):
    """I(S;O) = H(O) - sum_s Q(s) H(O|s)."""
    q = np.asarray(predicted_belief)
    L = joint_likelihood
    return entropy(L @ q) - float(sum(q[s] * entropy(L[:, s]) for s in range(len(q))))

def one_step_metrics(model, belief, action):
    q = model.B[action] @ np.asarray(belief)
    physical = model.A_physical @ q
    pragmatic = float(-np.dot(physical, np.log(model.preferences)))
    epistemic = information_gain(q, model.likelihood(action))
    return {"belief": q, "preference_cost": pragmatic,
            "information_gain": epistemic, "action_cost": model.action_costs[action],
            "objective": pragmatic - epistemic + model.action_costs[action]}

def evaluate_policy(model, belief, policy, epistemic_weight=1.0):
    """Open-loop policy with unconditioned predicted beliefs; sums marginal IG."""
    b = np.asarray(belief, dtype=float).copy()
    rows = []
    for a in policy:
        r = one_step_metrics(model, b, a)
        rows.append(r)
        b = r["belief"]
    return {
        "policy": tuple(policy),
        "objective": sum(r["preference_cost"] - epistemic_weight*r["information_gain"] + r["action_cost"] for r in rows),
        "pragmatic": sum(r["preference_cost"] for r in rows),
        "epistemic": sum(r["information_gain"] for r in rows),
        "cost": sum(r["action_cost"] for r in rows),
        "steps": rows
    }

def enumerate_policies(model, belief, horizon=4, epistemic_weight=1.0):
    return [evaluate_policy(model, belief, p, epistemic_weight)
            for p in itertools.product(ACTIONS, repeat=horizon)]

def observation_sequence_entropy(model, policy, belief):
    """Exact forward recursion over observed prefixes, not hidden trajectories."""
    alpha = np.asarray(belief, dtype=float).reshape(1, -1)
    for action in policy:
        predicted = alpha @ model.B[action].T
        L = model.likelihood(action)  # (9,3)
        alpha = (predicted[:, None, :] * L[None, :, :]).reshape(-1, 3)
    probs = alpha.sum(axis=1)
    if not np.isclose(probs.sum(), 1.0, atol=1e-9):
        raise ValueError("Forward recursion lost probability mass")
    return entropy(probs)

def trajectory_information_gain(model, policy, belief):
    """I(S_{1:H};O_{1:H}), under conditionally independent emissions given states."""
    b = np.asarray(belief, dtype=float).copy()
    conditional_entropy = 0.0
    for a in policy:
        b = model.B[a] @ b
        L = model.likelihood(a)
        conditional_entropy += float(sum(b[s] * entropy(L[:, s]) for s in range(len(b))))
    return observation_sequence_entropy(model, policy, belief) - conditional_entropy

def policy_posterior(evaluations, precision=4.):
    """Gibbs posterior Q(pi) proportional to exp(-precision * objective)."""
    if not evaluations:
        raise ValueError("No policies")
    q = softmax(-precision * np.array([r["objective"] for r in evaluations]))
    first_action = {a: float(sum(q[i] for i, r in enumerate(evaluations)
                                 if r["policy"][0] == a)) for a in ACTIONS}
    return q, first_action
