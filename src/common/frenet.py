"""Smooth Frenet projection helper with interpolated heading and curvature.

TODO:
- Interpolate heading continuously along segments (eliminates piecewise-constant yaw jitter).
- Estimate local road curvature kappa(s) for curvature-aware speed limiting.
- Compute arc-length scaling factor (1 - kappa * d) when converting between s and world distance.
"""
