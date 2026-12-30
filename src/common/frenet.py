"""Smooth Frenet projection helper with interpolated heading and curvature."""

from typing import Optional, Tuple
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import savgol_filter


def wrap_angle(angle: np.ndarray) -> np.ndarray:
    """Wrap angle(s) in radians into [-pi, pi]."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


class SmoothFrenet:
    """
    Uniformly resampled, spline-smoothed Frenet reference line.

    Provides:
    - Continuous heading interpolation (no piecewise-constant yaw jitter)
    - Smoothed local road curvature kappa(s) for curvature-aware speed limiting
    - Arc-length scaling factor (1 - kappa * d) for exact Frenet <-> Cartesian transforms
    - Fast local-window search via s_hint for long highway reference paths
    """

    def __init__(
        self,
        reference_path: np.ndarray,
        resample_ds: float = 1.5,
        smooth_window: int = 9,
    ):
        pts = np.asarray(reference_path, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 2:
            raise ValueError(f"reference_path must have shape (N>=2, 2), got {pts.shape}")

        # Remove consecutive near-duplicate points
        diffs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        keep = np.concatenate(([True], diffs > 1e-3))
        pts = pts[keep]
        if len(pts) < 2:
            raise ValueError("reference_path collapses to fewer than 2 unique points")

        raw_s = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))))
        total_len = float(raw_s[-1])
        if total_len < 1e-2:
            raise ValueError("reference_path is too short")

        # Resample uniformly at resample_ds
        n_samples = max(4, int(np.ceil(total_len / resample_ds)) + 1)
        s_uniform = np.linspace(0.0, total_len, n_samples)

        if len(pts) >= 4:
            cs_x = CubicSpline(raw_s, pts[:, 0], bc_type="natural")
            cs_y = CubicSpline(raw_s, pts[:, 1], bc_type="natural")
            x_u = cs_x(s_uniform)
            y_u = cs_y(s_uniform)
        else:
            x_u = np.interp(s_uniform, raw_s, pts[:, 0])
            y_u = np.interp(s_uniform, raw_s, pts[:, 1])

        # Light Savitzky-Golay smoothing removes lanelet stitching kinks
        win = min(smooth_window, len(s_uniform) if len(s_uniform) % 2 == 1 else len(s_uniform) - 1)
        if win >= 5:
            x_u = savgol_filter(x_u, win, 3)
            y_u = savgol_filter(y_u, win, 3)

        self.pts = np.stack([x_u, y_u], axis=1)
        self.s = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(self.pts, axis=0), axis=1))))
        self.total_length = float(self.s[-1])
        self.ds = float(np.median(np.diff(self.s))) if len(self.s) > 1 else resample_ds

        # Smooth derivatives for continuous heading and curvature
        if len(self.s) >= 4:
            self._cs_x = CubicSpline(self.s, self.pts[:, 0], bc_type="natural")
            self._cs_y = CubicSpline(self.s, self.pts[:, 1], bc_type="natural")
            dx = self._cs_x(self.s, 1)
            dy = self._cs_y(self.s, 1)
            ddx = self._cs_x(self.s, 2)
            ddy = self._cs_y(self.s, 2)
        else:
            self._cs_x = None
            self._cs_y = None
            dx = np.gradient(self.pts[:, 0], self.s)
            dy = np.gradient(self.pts[:, 1], self.s)
            ddx = np.gradient(dx, self.s)
            ddy = np.gradient(dy, self.s)

        denom = np.maximum(dx * dx + dy * dy, 1e-9)
        self.yaw = np.unwrap(np.arctan2(dy, dx))
        self.kappa = (dx * ddy - dy * ddx) / np.power(denom, 1.5)
        self.kappa = np.clip(self.kappa, -0.5, 0.5)
        if win >= 5:
            self.kappa = savgol_filter(self.kappa, win, 2)
        self.tangent = np.stack([np.cos(self.yaw), np.sin(self.yaw)], axis=1)
        self.normal = np.stack([-np.sin(self.yaw), np.cos(self.yaw)], axis=1)

    def interpolate(self, s_query: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Return interpolated (xy, yaw, kappa, normal) at arc-length s_query.
        Values outside [0, total_length] are linearly extrapolated along end tangents.
        """
        s_arr = np.asarray(s_query, dtype=np.float64)
        scalar = s_arr.ndim == 0
        s_flat = np.atleast_1d(s_arr)

        s_clamped = np.clip(s_flat, 0.0, self.total_length)
        if self._cs_x is not None:
            x = self._cs_x(s_clamped)
            y = self._cs_y(s_clamped)
        else:
            x = np.interp(s_clamped, self.s, self.pts[:, 0])
            y = np.interp(s_clamped, self.s, self.pts[:, 1])

        yaw = np.interp(s_clamped, self.s, self.yaw)
        kappa = np.interp(s_clamped, self.s, self.kappa)

        # Linear extrapolation beyond ends
        low = s_flat < 0.0
        high = s_flat > self.total_length
        if np.any(low):
            x[low] = self.pts[0, 0] + s_flat[low] * np.cos(self.yaw[0])
            y[low] = self.pts[0, 1] + s_flat[low] * np.sin(self.yaw[0])
            yaw[low] = self.yaw[0]
            kappa[low] = 0.0
        if np.any(high):
            ds_h = s_flat[high] - self.total_length
            x[high] = self.pts[-1, 0] + ds_h * np.cos(self.yaw[-1])
            y[high] = self.pts[-1, 1] + ds_h * np.sin(self.yaw[-1])
            yaw[high] = self.yaw[-1]
            kappa[high] = 0.0

        xy = np.stack([x, y], axis=-1)
        normal = np.stack([-np.sin(yaw), np.cos(yaw)], axis=-1)
        if scalar:
            return xy[0], float(yaw[0]), float(kappa[0]), normal[0]
        return xy, yaw, kappa, normal

    def cartesian_to_frenet(
        self,
        xy: np.ndarray,
        s_hint: Optional[float] = None,
        window: float = 80.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Project Cartesian point(s) (..., 2) onto the reference line.
        Returns (s, d) with signed lateral offset d > 0 to the left of the reference path.
        """
        arr = np.asarray(xy, dtype=np.float64)
        single = arr.ndim == 1
        pts = np.atleast_2d(arr)

        if s_hint is not None and self.total_length > 2.0 * window:
            lo = max(0, int(np.searchsorted(self.s, s_hint - window)) - 1)
            hi = min(len(self.s), int(np.searchsorted(self.s, s_hint + window)) + 2)
            if hi - lo < 2:
                lo, hi = 0, len(self.s)
        else:
            lo, hi = 0, len(self.s)

        ref_pts = self.pts[lo:hi]
        # Nearest vertex in window (vectorized with chunking to bound memory)
        out_s = np.empty(len(pts), dtype=np.float64)
        out_d = np.empty(len(pts), dtype=np.float64)

        chunk = 256
        for i in range(0, len(pts), chunk):
            p = pts[i : i + chunk]  # (C, 2)
            diff = p[:, None, :] - ref_pts[None, :, :]  # (C, W, 2)
            dist2 = diff[..., 0] ** 2 + diff[..., 1] ** 2
            idx_local = np.argmin(dist2, axis=1)
            idx = lo + idx_local

            # Local segment projection onto interpolated tangent
            base_s = self.s[idx]
            vec = p - self.pts[idx]
            tang = self.tangent[idx]
            proj = vec[:, 0] * tang[:, 0] + vec[:, 1] * tang[:, 1]
            s_est = base_s + proj

            # One refinement pass using continuous spline interpolation
            ref_xy, ref_yaw, _, ref_n = self.interpolate(s_est)
            vec2 = p - ref_xy
            proj2 = vec2[:, 0] * np.cos(ref_yaw) + vec2[:, 1] * np.sin(ref_yaw)
            s_final = s_est + proj2
            ref_xy2, _, _, ref_n2 = self.interpolate(s_final)
            vec3 = p - ref_xy2
            d_final = vec3[:, 0] * ref_n2[:, 0] + vec3[:, 1] * ref_n2[:, 1]

            out_s[i : i + chunk] = s_final
            out_d[i : i + chunk] = d_final

        if single:
            return float(out_s[0]), float(out_d[0])
        return out_s, out_d

    def frenet_to_cartesian(
        self,
        s: np.ndarray,
        d: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Convert Frenet (s, d) arrays to (x, y, ref_yaw, kappa)."""
        s_arr = np.asarray(s, dtype=np.float64)
        d_arr = np.asarray(d, dtype=np.float64)
        xy, yaw, kappa, normal = self.interpolate(s_arr)
        x = xy[..., 0] + d_arr * normal[..., 0]
        y = xy[..., 1] + d_arr * normal[..., 1]
        return x, y, yaw, kappa

    def world_state_to_frenet(
        self,
        x: float,
        y: float,
        yaw: float,
        v: float,
        a: float = 0.0,
        s_hint: Optional[float] = None,
    ) -> Tuple[float, float, float, float, float, float]:
        """
        Convert a Cartesian vehicle state to Frenet (s, s_d, s_dd, d, d_d, d_dd).
        Uses arc-length scaling factor (1 - kappa * d).
        """
        s, d = self.cartesian_to_frenet(np.array([x, y]), s_hint=s_hint)
        _, ref_yaw, kappa, _ = self.interpolate(s)
        d_theta = float(wrap_angle(yaw - ref_yaw))
        one_minus_kd = max(1.0 - kappa * d, 0.25)

        cos_dt = float(np.cos(d_theta))
        sin_dt = float(np.sin(d_theta))
        s_d = max(0.0, (v * cos_dt) / one_minus_kd)
        d_d = v * sin_dt
        s_dd = (a * cos_dt) / one_minus_kd
        d_dd = a * sin_dt
        return float(s), float(s_d), float(s_dd), float(d), float(d_d), float(d_dd)

    def curvature_speed_limit(
        self,
        s: np.ndarray,
        max_lat_accel: float = 4.0,
        v_max: float = 35.0,
    ) -> np.ndarray:
        """Comfort-aware curvature speed limit sqrt(max_lat_accel / |kappa|)."""
        _, _, kappa, _ = self.interpolate(s)
        k_abs = np.maximum(np.abs(kappa), 1e-4)
        v_curv = np.sqrt(max_lat_accel / k_abs)
        return np.minimum(v_curv, v_max)
