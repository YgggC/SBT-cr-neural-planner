"""Hard safety filter executed before neural trajectory scoring.

TODO:
- Reject candidate trajectories with oriented-polygon collision against predicted obstacles.
- Reject wrong-way / off-road / solid-line crossing candidates.
- Reject physically infeasible lateral acceleration (|a_lat| > hard_lat_accel).
- Provide a smooth in-lane emergency braking fallback when no candidate is feasible.
"""
