"""Extract training pairs from real CommonRoad _T-1 scenarios.

Plan:
- Iterate over every dynamic vehicle in a _T-1 scenario, treating it as Ego (removing it from obstacles).
- Roll out candidate lattice trajectories at each step and filter infeasible candidates.
- Label the feasible candidate with minimum ADE against the true future 2.0 s human trajectory.
- Save normalized feature tensors and valid masks into data/processed/*.npz.
"""
