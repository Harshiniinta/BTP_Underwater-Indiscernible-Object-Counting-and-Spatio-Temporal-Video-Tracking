#!/usr/bin/env python3
"""
stage4_tracker.py
=================
Stage 4 of the Post-Midsem 4-Stage Pipeline:
  1. 4D Linear Kalman Filter: x_k = [x, y, v_x, v_y]^T
  2. Multi-Cue Hungarian Assignment Cost:
     - Euclidean Motion Proximity
     - STNNet K-Nearest-Neighbor Local School Topology Consistency
     - Velocity Direction Consistency
  3. Two-Stage BYTE Association (D_high >= 0.50, D_low in [0.15, 0.50))
  4. 4-State Track Lifecycle (Tentative -> Confirmed -> Buffered -> Deleted)
     and Cumulative Unique Fish Population Counter (N_unique).
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


class KalmanCentroidTrack:
    """
    Single-fish trajectory governed by a 4D Linear Kalman Filter:
        state x = [x, y, vx, vy]^T
        measurement z = [x, y]^T
    """
    _next_id = 1

    def __init__(self, x, y, score, frame_idx, min_hits=3, max_age=30):
        self.track_id = KalmanCentroidTrack._next_id
        KalmanCentroidTrack._next_id += 1

        self.min_hits = min_hits
        self.max_age = max_age

        # 4D state vector [x, y, vx, vy]^T
        self.x = np.array([float(x), float(y), 0.0, 0.0], dtype=np.float64)

        # State transition matrix F (dt = 1 frame)
        self.F = np.array([
            [1.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)

        # Measurement matrix H
        self.H = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ], dtype=np.float64)

        # State covariance P (high initial velocity uncertainty)
        self.P = np.diag([10.0, 10.0, 250.0, 250.0]).astype(np.float64)
        # Process noise covariance Q
        self.Q = np.diag([4.0, 4.0, 25.0, 25.0]).astype(np.float64)
        # Measurement noise covariance R
        self.R = np.diag([9.0, 9.0]).astype(np.float64)

        self.score = float(score)
        self.hits = 1
        self.age = 1
        self.time_since_update = 0
        self.start_frame = frame_idx
        self.last_frame = frame_idx

        # 4-State Lifecycle: 'Tentative' -> 'Confirmed' -> 'Buffered' -> 'Deleted'
        self.state = "Confirmed" if self.hits >= self.min_hits else "Tentative"
        self.counted_unique = (self.state == "Confirmed")
        self.unique_id = None

        # Store trajectory history [(frame_idx, x, y, score, state)]
        self.history = [(frame_idx, float(x), float(y), float(score), self.state)]
        # Local K-NN topology vector from last frame
        self.knn_vectors = np.zeros((3, 2), dtype=np.float32)

    def predict(self):
        """Kalman Predict Step: x_{k|k-1} = F x_{k-1}, P_{k|k-1} = F P_{k-1} F^T + Q"""
        # Dampen velocity slightly during prolonged coral occlusion
        if self.time_since_update > 0:
            self.x[2] *= 0.85
            self.x[3] *= 0.85
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.age += 1
        self.time_since_update += 1
        if self.state == "Confirmed" and self.time_since_update > 0:
            self.state = "Buffered"
        return self.x[:2].copy()

    def update(self, z_xy, score, frame_idx, knn_vec=None):
        """Kalman Update Step with LMDS centroid measurement z_k = [x_d, y_d]^T"""
        z = np.array([float(z_xy[0]), float(z_xy[1])], dtype=np.float64)
        y_res = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y_res
        I = np.eye(4, dtype=np.float64)
        self.P = (I - K @ self.H) @ self.P

        self.score = float(score)
        self.hits += 1
        self.time_since_update = 0
        self.last_frame = frame_idx
        if knn_vec is not None:
            self.knn_vectors = knn_vec.copy()

        newly_confirmed = False
        if self.state in ("Tentative", "Buffered") and self.hits >= self.min_hits:
            self.state = "Confirmed"
            if not self.counted_unique:
                self.counted_unique = True
                newly_confirmed = True
        elif self.state == "Buffered":
            self.state = "Confirmed"

        self.history.append((frame_idx, float(self.x[0]), float(self.x[1]), float(score), self.state))
        return newly_confirmed

    def mark_missed(self):
        if self.state == "Tentative" and self.time_since_update >= 2:
            self.state = "Deleted"
        elif self.time_since_update > self.max_age:
            self.state = "Deleted"
        elif self.state == "Confirmed" and self.time_since_update > 0:
            self.state = "Buffered"

    @property
    def pos(self):
        return self.x[:2]

    @property
    def vel(self):
        return self.x[2:4]


def compute_knn_topology_vectors(points_xy, k=3, norm_scale=200.0):
    """
    STNNet Local School Topology Descriptor:
    For each point i in points_xy (N, 2), computes the relative displacement vectors
    Delta p_{i, 1..k} to its K nearest neighbors in the school, normalized by norm_scale.
    """
    n = len(points_xy)
    knn_vecs = np.zeros((n, k, 2), dtype=np.float32)
    if n <= 1:
        return knn_vecs

    diff = points_xy[:, None, :2] - points_xy[None, :, :2]  # (N, N, 2)
    dists = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(dists, np.inf)

    for i in range(n):
        nn_idx = np.argsort(dists[i])[: min(k, n - 1)]
        for j_pos, nbr in enumerate(nn_idx):
            knn_vecs[i, j_pos] = (points_xy[nbr, :2] - points_xy[i, :2]) / float(norm_scale)
    return knn_vecs


class ByteTrackFishCounter:
    """
    Stage 4 Multi-Fish Tracker & Unique Population Counter combining:
      - 4D Linear Kalman Filter
      - Multi-Cue Cost Matrix (Motion + STNNet Topology + Velocity Direction)
      - Two-Stage BYTE Association (D_high and D_low)
      - 4-State Track Lifecycle & Unique Counting Rule
    """
    def __init__(
        self,
        min_hits=4,
        max_age=25,
        d_max=65.0,
        w_motion=0.65,
        w_topo=0.20,
        w_dir=0.15,
        match_thresh_high=0.85,
        match_thresh_low=0.95,
    ):
        KalmanCentroidTrack._next_id = 1
        self.min_hits = min_hits
        self.max_age = max_age
        self.d_max = float(d_max)
        self.w_motion = float(w_motion)
        self.w_topo = float(w_topo)
        self.w_dir = float(w_dir)
        self.match_thresh_high = float(match_thresh_high)
        self.match_thresh_low = float(match_thresh_low)

        self.tracks = []
        self.deleted_tracks = []
        self.cumulative_unique_count = 0
        self.naive_frame_sum = 0

    def _compute_cost_matrix(self, dets_xy, dets_knn, candidate_tracks):
        """
        Computes Eq. (5) Multi-Cue Hungarian Assignment Cost C(d_i, t_j):
          C = w_motion * (||p_d - p_hat_t|| / D_max)
            + w_topo   * (1/K) sum_k ||Delta p_{d,k}^(t) - Delta p_{t,k}^(t-1)||
            + w_dir    * C_dir(d_i, t_j)
        """
        n_dets = len(dets_xy)
        n_trks = len(candidate_tracks)
        if n_dets == 0 or n_trks == 0:
            return np.zeros((n_dets, n_trks), dtype=np.float32)

        cost_matrix = np.full((n_dets, n_trks), 1e6, dtype=np.float32)

        for i in range(n_dets):
            p_d = dets_xy[i, :2]
            knn_d = dets_knn[i]
            for j, trk in enumerate(candidate_tracks):
                p_hat = trk.pos
                euclid_dist = float(np.linalg.norm(p_d - p_hat))
                # Hard spatial gating (relaxed slightly for buffered tracks)
                gate = self.d_max * (1.0 + 0.04 * min(trk.time_since_update, 15))
                if euclid_dist > gate:
                    continue

                c_motion = euclid_dist / self.d_max

                # STNNet local school topology cost
                c_topo = float(np.mean(np.linalg.norm(knn_d - trk.knn_vectors, axis=-1)))
                c_topo = min(c_topo, 1.5)

                # Velocity direction consistency cost
                vel = trk.vel
                speed = float(np.linalg.norm(vel))
                if speed > 1.5 and len(trk.history) >= 2:
                    prev_pos = np.array(trk.history[-1][1:3], dtype=np.float64)
                    disp = p_d - prev_pos
                    disp_norm = float(np.linalg.norm(disp))
                    if disp_norm > 1e-3:
                        cos_sim = float(np.dot(vel, disp) / (speed * disp_norm))
                        c_dir = 0.5 * (1.0 - np.clip(cos_sim, -1.0, 1.0))
                    else:
                        c_dir = 0.0
                else:
                    c_dir = 0.0

                cost_matrix[i, j] = (
                    self.w_motion * c_motion
                    + self.w_topo * c_topo
                    + self.w_dir * c_dir
                )
        return cost_matrix

    def _associate(self, dets, dets_knn, candidate_tracks, thresh):
        if len(dets) == 0 or len(candidate_tracks) == 0:
            return [], list(range(len(dets))), list(range(len(candidate_tracks)))

        cost = self._compute_cost_matrix(dets[:, :2], dets_knn, candidate_tracks)
        row_ind, col_ind = linear_sum_assignment(cost)

        matches = []
        unmatched_dets = set(range(len(dets)))
        unmatched_trks = set(range(len(candidate_tracks)))

        for r, c in zip(row_ind, col_ind):
            if cost[r, c] <= thresh:
                matches.append((r, c))
                unmatched_dets.discard(r)
                unmatched_trks.discard(c)

        return matches, sorted(list(unmatched_dets)), sorted(list(unmatched_trks))

    def step(self, d_high, d_low, frame_idx):
        """
        Executes one frame of Stage 4 (Kalman Predict -> 1st BYTE Assoc -> 2nd BYTE Assoc -> Lifecycle).
        Args:
            d_high: np.ndarray (N_high, 3) [x, y, s] with s >= 0.50
            d_low:  np.ndarray (N_low, 3)  [x, y, s] with 0.15 <= s < 0.50
            frame_idx: int
        """
        self.naive_frame_sum += len(d_high)

        # 1. Kalman Predict across all active tracks
        for trk in self.tracks:
            trk.predict()

        # Compute STNNet K-NN topology vectors across all detected fish in current frame
        all_dets = np.vstack([d_high, d_low]) if (len(d_high) + len(d_low)) > 0 else np.zeros((0, 3), dtype=np.float32)
        all_knn = compute_knn_topology_vectors(all_dets[:, :2]) if len(all_dets) > 0 else np.zeros((0, 3, 2), dtype=np.float32)
        knn_high = all_knn[: len(d_high)]
        knn_low = all_knn[len(d_high) :]

        # 2. 1st Association: Match D_high against all active tracks T
        matches_1, unmatched_high_idx, unmatched_trk_idx = self._associate(
            d_high, knn_high, self.tracks, self.match_thresh_high
        )

        for det_i, trk_j in matches_1:
            newly_conf = self.tracks[trk_j].update(
                d_high[det_i, :2], d_high[det_i, 2], frame_idx, knn_vec=knn_high[det_i]
            )
            if newly_conf:
                self.cumulative_unique_count += 1
                self.tracks[trk_j].unique_id = self.cumulative_unique_count

        # 3. 2nd Association (BYTE): Match D_low exclusively against remaining unmatched tracks T_remain
        remaining_tracks = [self.tracks[j] for j in unmatched_trk_idx]
        matches_2, unmatched_low_idx, still_unmatched_sub_idx = self._associate(
            d_low, knn_low, remaining_tracks, self.match_thresh_low
        )

        for det_i, sub_j in matches_2:
            trk_obj = remaining_tracks[sub_j]
            newly_conf = trk_obj.update(
                d_low[det_i, :2], d_low[det_i, 2], frame_idx, knn_vec=knn_low[det_i]
            )
            if newly_conf:
                self.cumulative_unique_count += 1
                trk_obj.unique_id = self.cumulative_unique_count

        # 4. Mark remaining unmatched tracks as missed (Buffered or Deleted)
        for sub_j in still_unmatched_sub_idx:
            remaining_tracks[sub_j].mark_missed()

        # 5. Spawn new Tentative tracks ONLY from unmatched high-confidence detections D_high
        # (Unmatched D_low detections are rejected as background coral/water clutter)
        for det_i in unmatched_high_idx:
            new_trk = KalmanCentroidTrack(
                d_high[det_i, 0],
                d_high[det_i, 1],
                d_high[det_i, 2],
                frame_idx,
                min_hits=self.min_hits,
                max_age=self.max_age,
            )
            new_trk.knn_vectors = knn_high[det_i].copy()
            if new_trk.counted_unique:
                self.cumulative_unique_count += 1
                new_trk.unique_id = self.cumulative_unique_count
            self.tracks.append(new_trk)

        # 6. Prune Deleted tracks
        active = []
        for trk in self.tracks:
            if trk.state == "Deleted":
                self.deleted_tracks.append(trk)
            else:
                active.append(trk)
        self.tracks = active

        confirmed_active = [t for t in self.tracks if t.state == "Confirmed"]
        buffered_active = [t for t in self.tracks if t.state == "Buffered"]
        return {
            "frame_idx": frame_idx,
            "cumulative_unique": self.cumulative_unique_count,
            "naive_sum": self.naive_frame_sum,
            "active_confirmed": len(confirmed_active),
            "active_buffered": len(buffered_active),
            "recovered_by_byte": len(matches_2),
        }

    def get_all_confirmed_trajectories(self):
        all_trks = self.tracks + self.deleted_tracks
        return [t for t in all_trks if t.counted_unique]
