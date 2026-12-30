"""Core unit tests for Frenet projection, lattice generation, safety shield, and scorers."""

import numpy as np
import torch

from src.common.frenet import SmoothFrenet
from src.common.lattice import FrenetLatticeGenerator, NUM_FEATURES
from src.common.safety_shield import ObstacleBox, SafetyShield, extrapolate_boxes_cv
from src.models.mlp_scorer import MLPTrajectoryScorer
from src.models.scene_encoder import AttentionTrajectoryScorer


def _make_straight_frenet(length: float = 120.0) -> SmoothFrenet:
    xs = np.linspace(0.0, length, 60)
    ys = np.zeros_like(xs)
    return SmoothFrenet(np.stack([xs, ys], axis=1), resample_ds=1.5, smooth_window=9)


def test_smooth_frenet_circle_curvature_and_roundtrip():
    radius = 50.0
    theta = np.linspace(0.0, np.pi / 2.0, 80)
    pts = np.stack([radius * np.cos(theta), radius * np.sin(theta)], axis=1)
    frenet = SmoothFrenet(pts, resample_ds=1.5, smooth_window=9)

    s_mid = np.array([frenet.total_length * 0.5])
    _, _, kappa, _ = frenet.interpolate(s_mid)
    assert abs(float(kappa[0]) - 1.0 / radius) < 0.005

    x, y, _, _ = frenet.frenet_to_cartesian(np.array([25.0]), np.array([2.2]))
    s_rec, d_rec = frenet.cartesian_to_frenet(np.array([float(x[0]), float(y[0])]))
    assert abs(s_rec - 25.0) < 0.05
    assert abs(d_rec - 2.2) < 0.05


def test_side_by_side_clearance_and_t0_velocity_features():
    frenet = _make_straight_frenet()
    gen = FrenetLatticeGenerator(dt=0.1, horizon_steps=20, max_candidates=60)
    batch = gen.generate(
        s0=10.0, s0_d=20.0, s0_dd=0.0,
        d0=0.0, d0_d=0.0, d0_dd=0.0,
        desired_v=20.0, frenet=frenet, map_ctx=None,
    )

    # Side vehicle in adjacent lane at d = +3.5 m moving at same speed 20 m/s
    obs_side = [
        [
            ObstacleBox(
                obstacle_id=1,
                cx=10.0 + 20.0 * (k * 0.1),
                cy=3.5,
                yaw=0.0,
                half_len=2.25,
                half_wid=0.9,
                radius=float(np.hypot(2.25, 0.9)),
                is_dynamic=True,
                v=20.0,
            )
        ]
        for k in range(21)
    ]
    feats_side = gen.extract_features(batch, 20.0, frenet, None, obs_side, s_hint=10.0)
    assert feats_side.shape[1] == NUM_FEATURES
    assert np.all(np.isfinite(feats_side))
    # Straight d=0 candidates should see ~1.7m lateral gap (3.5 - 0.9 - 0.9), NOT 0.0!
    d0_mask = np.abs(batch.d_targets) < 0.1
    assert np.all(feats_side[d0_mask, 12] > 1.5)

    # Fast closing front vehicle only present at t=0..1 to verify t=0 velocity is used
    obs_front = [
        [
            ObstacleBox(
                obstacle_id=2,
                cx=25.0 + 5.0 * (k * 0.1),
                cy=0.0,
                yaw=0.0,
                half_len=2.25,
                half_wid=0.9,
                radius=float(np.hypot(2.25, 0.9)),
                is_dynamic=True,
                v=5.0,
            )
        ]
        for k in range(21)
    ]
    feats_front = gen.extract_features(batch, 20.0, frenet, None, obs_front, s_hint=10.0)
    # Gap at t=0 is 15 - 2.25 - 2.25 = 10.5 m, closing = 20 - 5 = 15 m/s -> TTC ~ 0.7s
    assert np.min(feats_front[d0_mask, 13]) < 1.2


def test_safety_shield_and_fallback_selection():
    frenet = _make_straight_frenet()
    gen = FrenetLatticeGenerator(dt=0.1, horizon_steps=20, max_candidates=60)
    shield = SafetyShield(ego_length=4.5, ego_width=1.8, hard_lat_accel=8.0)

    batch = gen.generate(
        s0=10.0, s0_d=10.0, s0_dd=0.0,
        d0=0.0, d0_d=0.0, d0_dd=0.0,
        desired_v=15.0, frenet=frenet, map_ctx=None,
    )
    # Wall of obstacles blocking early steps on all lanes
    wall = [
        [
            ObstacleBox(
                obstacle_id=10 + lane_idx,
                cx=18.0,
                cy=float(lane_y),
                yaw=0.0,
                half_len=2.25,
                half_wid=1.5,
                radius=2.7,
                is_dynamic=False,
                v=0.0,
            )
            for lane_idx, lane_y in enumerate([-3.5, 0.0, 3.5])
        ]
        for _ in range(21)
    ]
    feasible, reasons = shield.check_candidates(
        batch.x, batch.y, batch.yaw, batch.d, batch.s,
        batch.a_lon, batch.a_lat, frenet, None, wall,
    )
    lu_idx = shield.select_least_unsafe_candidate(
        batch.x, batch.y, batch.yaw, batch.v, reasons, wall
    )
    assert lu_idx is not None
    # Least unsafe should pick a slow/braking candidate to delay collision
    assert batch.v_targets[lu_idx] <= 5.0


def test_cv_extrapolation_and_models():
    b0 = ObstacleBox(1, 0.0, 0.0, 0.0, 2.0, 1.0, 2.2, True, v=10.0)
    seq = extrapolate_boxes_cv([b0], horizon_steps=10, dt=0.1)
    assert len(seq) == 11
    assert abs(seq[10][0].cx - 10.0) < 1e-6

    x = torch.randn(4, 60, 24)
    mask = torch.zeros(4, 60, dtype=torch.bool)
    mask[:, :12] = True
    for model in [
        MLPTrajectoryScorer(input_dim=24, hidden_dim=64, num_layers=3),
        AttentionTrajectoryScorer(input_dim=24, hidden_dim=64, num_layers=2, num_heads=4),
    ]:
        out = model(x, mask)
        assert out.shape == (4, 60)
        assert torch.all(torch.isfinite(out))
        assert torch.all(out[:, 12:] < -1e6)
