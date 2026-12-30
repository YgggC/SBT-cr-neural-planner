"""CommonRoad lanelet_network helper queries and route-aligned reference path builder."""

from collections import deque
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from commonroad.scenario.lanelet import Lanelet, LaneletNetwork
from .frenet import SmoothFrenet, wrap_angle


class MapContext:
    """
    Lightweight, cached query wrapper over a CommonRoad LaneletNetwork aligned
    to a SmoothFrenet reference path.
    """

    def __init__(
        self,
        lanelet_network: LaneletNetwork,
        frenet: SmoothFrenet,
        sample_ds: float = 4.0,
        default_lane_width: float = 3.5,
        default_speed_limit: float = 33.3,
    ):
        self.lanelet_network = lanelet_network
        self.frenet = frenet
        self.default_lane_width = default_lane_width
        self.default_speed_limit = default_speed_limit
        self._sample_ds = sample_ds

        # Pre-sample corridor bounds, lane centers, and speed limits along s
        n = max(2, int(np.ceil(frenet.total_length / sample_ds)) + 1)
        self._s_grid = np.linspace(0.0, frenet.total_length, n)
        self._d_left_bound = np.full(n, 0.5 * default_lane_width, dtype=np.float64)
        self._d_right_bound = np.full(n, -0.5 * default_lane_width, dtype=np.float64)
        self._lane_width = np.full(n, default_lane_width, dtype=np.float64)
        self._left_adj_d = np.full(n, np.nan, dtype=np.float64)
        self._right_adj_d = np.full(n, np.nan, dtype=np.float64)
        self._speed_limit = np.full(n, default_speed_limit, dtype=np.float64)
        self._ref_lanelet_ids: List[Optional[int]] = [None] * n
        self._lane_end_dist: Dict[int, float] = {}

        self._precompute()

    def _lanelet_heading_at_point(self, ll: Lanelet, pt: np.ndarray) -> float:
        cl = ll.center_vertices
        dists = np.linalg.norm(cl - pt[None, :], axis=1)
        idx = int(np.argmin(dists))
        i0 = max(0, idx - 1)
        i1 = min(len(cl) - 1, idx + 1)
        if i1 == i0:
            return 0.0
        dv = cl[i1] - cl[i0]
        return float(np.arctan2(dv[1], dv[0]))

    def _best_lanelet(self, pt: np.ndarray, yaw: float) -> Optional[Lanelet]:
        ids = self.lanelet_network.find_lanelet_by_position([pt])[0]
        if not ids:
            return None
        best_ll = None
        best_err = 1e9
        for lid in ids:
            ll = self.lanelet_network.find_lanelet_by_id(lid)
            if ll is None:
                continue
            lyaw = self._lanelet_heading_at_point(ll, pt)
            err = abs(float(wrap_angle(yaw - lyaw)))
            if err < best_err:
                best_err = err
                best_ll = ll
        return best_ll

    def _lateral_offset_of_vertex(self, vertex_xy: np.ndarray, ref_xy: np.ndarray, normal: np.ndarray) -> float:
        return float((vertex_xy[0] - ref_xy[0]) * normal[0] + (vertex_xy[1] - ref_xy[1]) * normal[1])

    def _nearest_vertex_offset(self, poly: np.ndarray, ref_xy: np.ndarray, normal: np.ndarray) -> float:
        idx = int(np.argmin(np.linalg.norm(poly - ref_xy[None, :], axis=1)))
        return self._lateral_offset_of_vertex(poly[idx], ref_xy, normal)

    def _walk_same_dir_chain(self, start_ll: Lanelet, side: str) -> List[Lanelet]:
        """Follow adj_left_same_direction or adj_right_same_direction chain."""
        out: List[Lanelet] = []
        visited = {start_ll.lanelet_id}
        curr = start_ll
        for _ in range(8):
            if side == "left":
                same_dir = getattr(curr, "adj_left_same_direction", False)
                nxt_id = curr.adj_left
            else:
                same_dir = getattr(curr, "adj_right_same_direction", False)
                nxt_id = curr.adj_right
            if not same_dir or nxt_id is None or nxt_id in visited:
                break
            nxt = self.lanelet_network.find_lanelet_by_id(nxt_id)
            if nxt is None:
                break
            visited.add(nxt_id)
            out.append(nxt)
            curr = nxt
        return out

    def _precompute(self) -> None:
        xy_grid, yaw_grid, _, normal_grid = self.frenet.interpolate(self._s_grid)

        for i in range(len(self._s_grid)):
            pt = xy_grid[i]
            yaw = float(yaw_grid[i])
            nrm = normal_grid[i]
            ll = self._best_lanelet(pt, yaw)
            if ll is None:
                continue
            self._ref_lanelet_ids[i] = ll.lanelet_id

            # Lane width and current lane bounds
            d_left = self._nearest_vertex_offset(ll.left_vertices, pt, nrm)
            d_right = self._nearest_vertex_offset(ll.right_vertices, pt, nrm)
            if d_left < d_right:
                d_left, d_right = d_right, d_left
            self._lane_width[i] = max(2.2, d_left - d_right)

            # Expand corridor across legal same-direction adjacent lanelets
            left_chain = self._walk_same_dir_chain(ll, "left")
            right_chain = self._walk_same_dir_chain(ll, "right")
            if left_chain:
                outer_l = left_chain[-1]
                dl = max(
                    self._nearest_vertex_offset(outer_l.left_vertices, pt, nrm),
                    self._nearest_vertex_offset(outer_l.right_vertices, pt, nrm),
                )
                d_left = max(d_left, dl)
                # Adjacent lane center
                c_l = self._nearest_vertex_offset(left_chain[0].center_vertices, pt, nrm)
                self._left_adj_d[i] = c_l
            if right_chain:
                outer_r = right_chain[-1]
                dr = min(
                    self._nearest_vertex_offset(outer_r.left_vertices, pt, nrm),
                    self._nearest_vertex_offset(outer_r.right_vertices, pt, nrm),
                )
                d_right = min(d_right, dr)
                c_r = self._nearest_vertex_offset(right_chain[0].center_vertices, pt, nrm)
                self._right_adj_d[i] = c_r

            # Guard against degenerate projection at sharp intersections
            d_left = max(d_left, 0.5 * self._lane_width[i])
            d_right = min(d_right, -0.5 * self._lane_width[i])
            self._d_left_bound[i] = min(d_left, 20.0)
            self._d_right_bound[i] = max(d_right, -20.0)

        # Slightly dilate bounds in intersection / unmatched gaps using neighbor interpolation
        for i in range(len(self._s_grid)):
            if self._ref_lanelet_ids[i] is None:
                if i > 0:
                    self._d_left_bound[i] = max(self._d_left_bound[i], self._d_left_bound[i - 1])
                    self._d_right_bound[i] = min(self._d_right_bound[i], self._d_right_bound[i - 1])

    def corridor_bounds(self, s: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (d_right_bound, d_left_bound) along s (same shape as s)."""
        s_arr = np.asarray(s, dtype=np.float64)
        dr = np.interp(s_arr, self._s_grid, self._d_right_bound)
        dl = np.interp(s_arr, self._s_grid, self._d_left_bound)
        return dr, dl

    def lane_width_at(self, s: float) -> float:
        return float(np.interp(s, self._s_grid, self._lane_width))

    def speed_limit_at(self, s: float) -> float:
        return float(np.interp(s, self._s_grid, self._speed_limit))

    def legal_lane_targets(self, s: float, d_curr: float, max_lanes: int = 1) -> List[float]:
        """
        Return legal same-direction target lateral offsets relative to the reference path
        at arc-length s (always includes 0.0 and legal left/right adjacent lanes).
        """
        idx = int(np.clip(np.searchsorted(self._s_grid, s), 0, len(self._s_grid) - 1))
        targets: List[float] = [0.0]

        xy, yaw, _, nrm = self.frenet.interpolate(s)
        pt = xy + d_curr * nrm
        ll = self._best_lanelet(pt, yaw)
        if ll is not None:
            # Always add current lane center
            curr_c = self._nearest_vertex_offset(ll.center_vertices, xy, nrm)
            if abs(curr_c) < 12.0:
                targets.append(curr_c)
            for nxt in self._walk_same_dir_chain(ll, "left")[:max_lanes]:
                c = self._nearest_vertex_offset(nxt.center_vertices, xy, nrm)
                if abs(c) < 12.0:
                    targets.append(c)
            for nxt in self._walk_same_dir_chain(ll, "right")[:max_lanes]:
                c = self._nearest_vertex_offset(nxt.center_vertices, xy, nrm)
                if abs(c) < 12.0:
                    targets.append(c)
        else:
            if not np.isnan(self._left_adj_d[idx]):
                targets.append(float(self._left_adj_d[idx]))
            if not np.isnan(self._right_adj_d[idx]):
                targets.append(float(self._right_adj_d[idx]))

        # Deduplicate within 0.6m
        dedup: List[float] = []
        for t in sorted(targets):
            if not dedup or abs(t - dedup[-1]) > 0.6:
                dedup.append(float(t))
        return dedup

    def lane_end_distance(self, s: float, d: float, lookahead: float = 80.0) -> float:
        """
        Approximate distance until the current lanelet chain terminates (no successor).
        Returns `lookahead` if the lane continues beyond the lookahead horizon.
        """
        xy, yaw, _, nrm = self.frenet.interpolate(s)
        pt = xy + d * nrm
        ll = self._best_lanelet(pt, yaw)
        if ll is None:
            return lookahead

        # Remaining distance on current lanelet
        cl = ll.center_vertices
        idx = int(np.argmin(np.linalg.norm(cl - pt[None, :], axis=1)))
        if idx >= len(cl) - 1:
            rem = 0.0
        else:
            rem = float(np.sum(np.linalg.norm(np.diff(cl[idx:], axis=0), axis=1)))

        if rem >= lookahead:
            return lookahead

        # BFS forward up to lookahead
        queue = deque([(ll, rem)])
        visited = {ll.lanelet_id}
        best_dist = rem
        while queue:
            curr, dist = queue.popleft()
            if dist >= lookahead:
                return lookahead
            succs = getattr(curr, "successor", None) or []
            if not succs:
                best_dist = max(best_dist, dist)
                continue
            for sid in succs:
                if sid in visited:
                    continue
                sll = self.lanelet_network.find_lanelet_by_id(sid)
                if sll is None:
                    continue
                visited.add(sid)
                scl = sll.center_vertices
                slen = float(np.sum(np.linalg.norm(np.diff(scl, axis=0), axis=1)))
                next_d = dist + slen
                if next_d >= lookahead:
                    return lookahead
                best_dist = max(best_dist, next_d)
                queue.append((sll, next_d))
        return float(min(best_dist, lookahead))


def _shortest_lanelet_bridge(
    lanelet_network: LaneletNetwork,
    src_id: int,
    dst_id: int,
    max_depth: int = 8,
) -> Optional[List[int]]:
    """Find shortest successor path from src_id to dst_id (inclusive)."""
    if src_id == dst_id:
        return [src_id]
    q = deque([(src_id, [src_id])])
    visited = {src_id}
    while q:
        cid, path = q.popleft()
        if len(path) > max_depth:
            continue
        ll = lanelet_network.find_lanelet_by_id(cid)
        if ll is None:
            continue
        for sid in getattr(ll, "successor", None) or []:
            if sid == dst_id:
                return path + [sid]
            if sid not in visited:
                visited.add(sid)
                q.append((sid, path + [sid]))
    return None


def extract_reference_path_for_trajectory(
    lanelet_network: LaneletNetwork,
    xy_seq: np.ndarray,
    yaw_seq: np.ndarray,
    extend_front: float = 40.0,
) -> Optional[np.ndarray]:
    """
    Build a smooth route-aligned centerline reference path for a pseudo-ego trajectory.

    Matches the trajectory against lanelets (preferring heading alignment), bridges gaps
    along successor edges, and appends one downstream successor chain so Frenet queries
    remain valid across the entire rollout horizon.
    """
    if len(xy_seq) < 2:
        return None

    def pick_lanelet(pt: np.ndarray, yaw: float) -> Optional[int]:
        ids = lanelet_network.find_lanelet_by_position([pt])[0]
        if not ids:
            return None
        best_id = None
        best_err = 1e9
        for lid in ids:
            ll = lanelet_network.find_lanelet_by_id(lid)
            if ll is None:
                continue
            cl = ll.center_vertices
            idx = int(np.argmin(np.linalg.norm(cl - pt[None, :], axis=1)))
            i0 = max(0, idx - 1)
            i1 = min(len(cl) - 1, idx + 1)
            if i1 == i0:
                continue
            dv = cl[i1] - cl[i0]
            lyaw = float(np.arctan2(dv[1], dv[0]))
            err = abs(float(wrap_angle(yaw - lyaw)))
            if err < best_err:
                best_err = err
                best_id = lid
        return best_id if best_err < np.deg2rad(80.0) else None

    step = max(1, len(xy_seq) // 25)
    seq_ids: List[int] = []
    for i in range(0, len(xy_seq), step):
        lid = pick_lanelet(xy_seq[i], float(yaw_seq[i]))
        if lid is not None and (not seq_ids or seq_ids[-1] != lid):
            seq_ids.append(lid)
    last_lid = pick_lanelet(xy_seq[-1], float(yaw_seq[-1]))
    if last_lid is not None and (not seq_ids or seq_ids[-1] != last_lid):
        seq_ids.append(last_lid)

    if not seq_ids:
        # Fallback: use the trajectory itself as a smooth path (if sufficiently long)
        length = float(np.sum(np.linalg.norm(np.diff(xy_seq, axis=0), axis=1)))
        return xy_seq.copy() if length >= 15.0 else None

    # Bridge non-adjacent lanelet transitions via successor BFS
    chained: List[int] = [seq_ids[0]]
    for nxt in seq_ids[1:]:
        bridge = _shortest_lanelet_bridge(lanelet_network, chained[-1], nxt, max_depth=6)
        if bridge is not None:
            chained.extend(bridge[1:])
        else:
            # Allow direct lateral lane change without dropping the reference chain
            chained.append(nxt)

    # Extend downstream along first successor so lookahead stays on-lane
    ext_len = 0.0
    curr_id = chained[-1]
    seen = set(chained)
    while ext_len < extend_front:
        ll = lanelet_network.find_lanelet_by_id(curr_id)
        if ll is None:
            break
        succs = getattr(ll, "successor", None) or []
        nxt = next((sid for sid in succs if sid not in seen), None)
        if nxt is None:
            break
        nll = lanelet_network.find_lanelet_by_id(nxt)
        if nll is None:
            break
        chained.append(nxt)
        seen.add(nxt)
        curr_id = nxt
        ext_len += float(np.sum(np.linalg.norm(np.diff(nll.center_vertices, axis=0), axis=1)))

    # Concatenate centerlines, avoiding jumps when lane changes occur
    pts_list: List[np.ndarray] = []
    for lid in chained:
        ll = lanelet_network.find_lanelet_by_id(lid)
        if ll is None:
            continue
        cl = np.asarray(ll.center_vertices, dtype=np.float64)
        if not pts_list:
            pts_list.append(cl)
        else:
            prev_end = pts_list[-1][-1]
            # Only append points forward of previous end
            dist = np.linalg.norm(cl - prev_end[None, :], axis=1)
            j_min = int(np.argmin(dist))
            if dist[j_min] < 6.0:
                rem = cl[min(j_min + 1, len(cl) - 1) :]
                if len(rem) > 0:
                    pts_list.append(rem)
            else:
                pts_list.append(cl)

    if not pts_list:
        return None
    ref = np.vstack(pts_list)
    if len(ref) < 3:
        return None
    # Verify reference path spans enough length
    total = float(np.sum(np.linalg.norm(np.diff(ref, axis=0), axis=1)))
    if total < 12.0:
        return None
    return ref
