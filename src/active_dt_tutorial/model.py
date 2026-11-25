"""Three-state teaching model (NOT the original ActiveDT bridge model)."""
from dataclasses import dataclass
import numpy as np

STATES = ("Healthy", "Degraded", "Damaged")
ACTIONS = ("Wait", "Inspect", "Repair")

@dataclass
class ToyModel:
    """B[a][next,current]; A_physical[obs,state]; A_diagnostic[a][obs,state]."""
    B: dict
    A_physical: np.ndarray
    A_diagnostic: dict
    preferences: np.ndarray
    action_costs: dict

    def validate(self):
        for name, mat in [*[(f"B/{a}", self.B[a]) for a in ACTIONS],
                          ("A_physical", self.A_physical),
                          *[(f"A_diagnostic/{a}", self.A_diagnostic[a]) for a in ACTIONS]]:
            assert mat.shape == (3, 3), (name, mat.shape)
            assert np.all(np.isfinite(mat)) and np.all(mat >= 0), name
            assert np.allclose(mat.sum(axis=0), 1), name
        assert self.preferences.shape == (3,)
        assert np.all(self.preferences > 0) and np.isclose(self.preferences.sum(), 1)
        assert set(self.action_costs) == set(ACTIONS)

    def likelihood(self, action):
        """Nine joint observation outcomes (physical, diagnostic), conditionally independent."""
        return np.einsum("ps,ds->pds", self.A_physical,
                         self.A_diagnostic[action]).reshape(9, 3)


def default_model():
    B_wait = np.array([[.95, 0., 0.], [.05, .90, 0.], [0., .10, 1.]])
    B_repair = np.array([[.99, .80, .30], [.01, .19, .60], [0., .01, .10]])
    A_physical = np.array([[.95, .20, .02], [.04, .70, .18], [.01, .10, .80]])
    A_routine = np.array([[.80, .35, .10], [.15, .50, .30], [.05, .15, .60]])
    A_inspect = np.array([[.90, .05, .02], [.08, .90, .08], [.02, .05, .90]])
    model = ToyModel(
        B={"Wait": B_wait, "Inspect": B_wait.copy(), "Repair": B_repair},
        A_physical=A_physical,
        A_diagnostic={"Wait": A_routine, "Inspect": A_inspect, "Repair": A_routine},
        preferences=np.array([.90, .09, .01]),
        action_costs={"Wait": 0., "Inspect": .15, "Repair": .50},
    )
    model.validate()
    return model
