"""Probability utilities and exact discrete Bayesian/variational calculations."""
import numpy as np

def entropy(p):
    p = np.asarray(p, dtype=float)
    if np.any(p < 0):
        raise ValueError("Negative probability")
    positive = p > 0
    return float(-np.sum(p[positive] * np.log(p[positive])))

def kl_divergence(p, q):
    """KL(p||q) with a shape check and infinity for unsupported events."""
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    if p.shape != q.shape:
        raise ValueError(f"Shape mismatch: p={p.shape}, q={q.shape}")
    if np.any(p < 0) or np.any(q < 0):
        raise ValueError("Negative probability")
    positive = p > 0
    if np.any(q[positive] == 0):
        return float("inf")
    return float(np.sum(p[positive] * np.log(p[positive] / q[positive])))

def bayesian_update(prior, transition, likelihood, observation):
    """One prediction and one observation update; columns are conditional distributions."""
    prior = np.asarray(prior, dtype=float)
    predicted = transition @ prior
    weights = likelihood[int(observation), :] * predicted
    evidence = float(weights.sum())
    if evidence <= 0:
        raise ValueError("Impossible observation under the model")
    return predicted, weights / evidence

def variational_free_energy(q, prior, likelihood_observed):
    """F(q) = sum_s q(s) log(q(s)/[P(o|s)P(s)])."""
    q, prior = np.asarray(q, dtype=float), np.asarray(prior, dtype=float)
    likelihood_observed = np.asarray(likelihood_observed, dtype=float)
    joint = prior * likelihood_observed
    if q.shape != joint.shape:
        raise ValueError("Mismatched distributions")
    mask = q > 0
    if np.any(joint[mask] <= 0):
        return float("inf")
    return float(np.sum(q[mask] * np.log(q[mask] / joint[mask])))
