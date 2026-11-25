"""Run with: python -m active_dt_tutorial.demo"""
import numpy as np
from .model import ACTIONS, default_model
from .planning import enumerate_policies, policy_posterior, trajectory_information_gain

def main():
    model = default_model()
    belief = np.array([.20, .60, .20])
    evaluations = enumerate_policies(model, belief, horizon=4)
    best = min(evaluations, key=lambda x: x["objective"])
    q_policy, q_action = policy_posterior(evaluations)
    print("Open-loop policies:", len(evaluations))
    print("Best stagewise policy:", best["policy"], "J =", round(best["objective"], 4))
    print("First-action posterior:", {a: round(q_action[a], 4) for a in ACTIONS})
    print("Trajectory IG for best policy:",
          round(trajectory_information_gain(model, best["policy"], belief), 4))
    print("These are educational results, not original ActiveDT outputs.")

if __name__ == "__main__":
    main()
