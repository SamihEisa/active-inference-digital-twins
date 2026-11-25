import numpy as np
import pytest
from active_dt_tutorial import default_model, entropy, kl_divergence, bayesian_update, variational_free_energy

def test_model_column_stochastic_and_valid_zeroes():
    m = default_model()
    m.validate()
    assert m.B["Wait"][0, 1] == 0

def test_kl_shape_mismatch_is_explicit():
    with pytest.raises(ValueError, match="Shape mismatch"):
        kl_divergence(np.array([.5,.5]), np.array([.2,.3,.5]))

def test_kl_zero_support_infinite():
    assert np.isinf(kl_divergence([1.,0.], [0.,1.]))

def test_bayesian_posterior_normalized():
    m = default_model()
    pred, post = bayesian_update(np.array([.2,.6,.2]),m.B["Inspect"],m.A_diagnostic["Inspect"],0)
    assert np.isclose(pred.sum(), 1.)
    assert np.isclose(post.sum(), 1.)

def test_variational_free_energy_identity():
    prior = np.array([.2,.5,.3])
    like = np.array([.9,.4,.1])
    evidence = np.dot(prior, like)
    posterior = prior*like/evidence
    q = np.array([.5,.4,.1])
    F = variational_free_energy(q, prior, like)
    assert np.isclose(F, kl_divergence(q, posterior) - np.log(evidence))

def test_entropy_zero_entries():
    assert np.isclose(entropy([1.,0.,0.]),0.)
