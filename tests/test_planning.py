import numpy as np
from active_dt_tutorial import default_model
from active_dt_tutorial.planning import (
    information_gain, one_step_metrics, enumerate_policies,
    trajectory_information_gain, policy_posterior
)

def test_one_step_information_gain_and_joint_likelihood():
    m = default_model()
    b = np.array([.2,.6,.2])
    L = m.likelihood("Inspect")
    assert L.shape == (9,3)
    assert np.allclose(L.sum(axis=0),1.)
    ig = information_gain(m.B["Inspect"]@b,L)
    assert ig >= -1e-12

def test_one_step_trajectory_equivalence():
    m = default_model()
    b = np.array([.2,.6,.2])
    for a in ("Wait","Inspect","Repair"):
        expected = one_step_metrics(m,b,a)["information_gain"]
        actual = trajectory_information_gain(m,(a,),b)
        assert np.isclose(expected, actual, atol=1e-9)

def test_trajectory_ig_bounded_by_sum_marginals():
    m = default_model()
    b = np.array([.2,.6,.2])
    for p in [("Wait","Inspect"),("Inspect","Inspect"),("Repair","Wait","Inspect")]:
        scores = enumerate_policies(m,b,horizon=len(p))
        row = next(r for r in scores if r["policy"] == p)
        ig = trajectory_information_gain(m,p,b)
        assert ig >= -1e-9
        assert ig <= row["epistemic"] + 1e-9

def test_policy_probabilities():
    m = default_model()
    scores = enumerate_policies(m,np.array([.2,.6,.2]),horizon=3)
    assert len(scores) == 27
    q, actions = policy_posterior(scores)
    assert np.isclose(q.sum(),1.)
    assert np.isclose(sum(actions.values()),1.)
