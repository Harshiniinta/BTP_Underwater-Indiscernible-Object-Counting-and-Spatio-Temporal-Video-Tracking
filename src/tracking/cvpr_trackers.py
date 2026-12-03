#!/usr/bin/env python3
"""
cvpr_trackers.py
================
State-of-the-Art CVPR Multi-Object Tracking (MOT) Algorithms for Underwater Fish Tracking:
  1. ByteTrack (ECCV 2022 - Baseline): Two-stage association with linear Kalman filter.
  2. OC-SORT (CVPR 2023 - Cao et al.): Observation-Centric Online Smoothing (OOS),
     Observation-Centric Momentum (OCM), and Observation-Centric Recovery (ORU).
  3. OA-SORT (CVPR 2026 - Li et al.): Occlusion-Aware Module (OAM), Continuous Gaussian Map
     overlap severity (Sev), Occlusion-Aware Offset (OAO) cost compensation,
     Dynamic Measurement Covariance (R_dyn), and Bias-Aware Momentum (BAM).

Tailored for point/centroid detections (from FCNet-FIDTM or GT points) and bounding boxes.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


# -----------------------------------------------------------------------------
# 1. Base Kalman Centroid Track
# -----------------------------------------------------------------------------
class BaseKalmanTrack:
    """
    4D Linear Kalman Filter:
      State: x = [x, y, vx, vy]^T
      Measurement: z = [x, y]^T
    """
    _id_counter = 1

    def __init__(self, x, y, score, frame_idx, min_hits=3, max_age=30):
        self.track_id = BaseKalmanTrack._id_counter
        BaseKalmanTrack._id_counter += 1

        self.min_hits = min_hits
        self.max_age = max_age

        # State: [x, y, vx, vy]^T
        self.x = np.array([float(x), float(y), 0.0, 0.0], dtype=np.float64)

        # State transition matrix F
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

        # State covariance P
        self.P = np.diag([10.0, 10.0, 250.0, 250.0]).astype(np.float64)
        # Process noise Q
        self.Q = np.diag([4.0, 4.0, 25.0, 25.0]).astype(np.float64)
        # Baseline measurement noise R_0
        self.R_0 = np.diag([9.0, 9.0]).astype(np.float64)
        self.R = self.R_0.copy()

        self.score = float(score)
        self.hits = 1
        self.age = 1
        self.time_since_update = 0
        self.start_frame = frame_idx
        self.last_frame = frame_idx

        # 4-State Lifecycle: Tentative -> Confirmed -> Buffered -> Deleted
        self.state = "Confirmed" if self.hits >= self.min_hits else "Tentative"
        self.counted_unique = (self.state == "Confirmed")
        self.unique_id = None

        # Trajectory history: list of dicts {'frame': f, 'x': x, 'y': y, 'state': s, 'z': [zx, zy]}
        self.history = [{
            "frame": frame_idx,
            "x": float(x),
            "y": float(y),
            "score": float(score),
            "state": self.state,
            "is_observation": True
        }]

        # Last recorded true observation
        self.last_observation = np.array([float(x), float(y)], dtype=np.float64)
        self.last_observation_frame = frame_idx

        # Observation bias (for BAM)
        self.bias = np.zeros(2, dtype=np.float64)
        self.occlusion_severity = 0.0

    def predict(self):
        """Standard Kalman prediction."""
        # Dampen velocity slightly during prolonged missing observations
        if self.time_since_update > 0:
            self.x[2] *= 0.90
            self.x[3] *= 0.90
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.age += 1
        self.time_since_update += 1
        if self.state == "Confirmed" and self.time_since_update > 0:
            self.state = "Buffered"
        return self.x[:2].copy()

    def update(self, z_xy, score, frame_idx, R_override=None):
        """Standard Kalman update."""
        z = np.array([float(z_xy[0]), float(z_xy[1])], dtype=np.float64)
        R_use = self.R if R_override is None else R_override

        y_res = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + R_use
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y_res
        I = np.eye(4, dtype=np.float64)
        self.P = (I - K @ self.H) @ self.P

        self.score = float(score)
        self.hits += 1
        self.time_since_update = 0
        self.last_frame = frame_idx

        newly_confirmed = False
        if self.state in ("Tentative", "Buffered") and self.hits >= self.min_hits:
            self.state = "Confirmed"
            if not self.counted_unique:
                self.counted_unique = True
                newly_confirmed = True
        elif self.state == "Buffered":
            self.state = "Confirmed"

        self.last_observation = z.copy()
        self.last_observation_frame = frame_idx

        self.history.append({
            "frame": frame_idx,
            "x": float(self.x[0]),
            "y": float(self.x[1]),
            "score": float(score),
            "state": self.state,
            "is_observation": True
        })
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


# -----------------------------------------------------------------------------
# 2. OC-SORT: Observation-Centric SORT (CVPR 2023)
# -----------------------------------------------------------------------------
class OcSortTrack(BaseKalmanTrack):
    """
    OC-SORT Trajectory equipped with:
      - Observation-Centric Online Smoothing (OOS)
      - Observation-Centric Momentum (OCM)
    """
    def __init__(self, x, y, score, frame_idx, min_hits=3, max_age=30):
        super().__init__(x, y, score, frame_idx, min_hits=min_hits, max_age=max_age)
        self.observations = {frame_idx: np.array([float(x), float(y)], dtype=np.float64)}

    def online_smoothing(self, new_z, current_frame, prev_z=None, prev_frame=None):
        """
        OOS (Observation-Centric Online Smoothing):
        When track is re-associated after Delta t >= 2 missed frames,
        re-estimates intermediate virtual states along the observed displacement vector:
          v_obs = (z_t - z_{t - Delta t}) / Delta t
        and updates the Kalman filter state and velocity at time t!
        """
        z_prev = self.last_observation if prev_z is None else prev_z
        f_prev = self.last_observation_frame if prev_frame is None else prev_frame
        delta_t = current_frame - f_prev
        if delta_t >= 2:
            z_curr = np.array([float(new_z[0]), float(new_z[1])], dtype=np.float64)
            v_obs = (z_curr - z_prev) / float(delta_t)

            # Update velocity state directly with observed physical velocity
            self.x[2:4] = v_obs
            # Position is placed at measurement
            self.x[:2] = z_curr

            # Retroactively smooth intermediate buffered trajectory states in history
            for hist_entry in self.history:
                f_entry = hist_entry["frame"]
                if f_prev < f_entry < current_frame:
                    t_ratio = (f_entry - f_prev) / float(delta_t)
                    interp_pos = z_prev + t_ratio * (z_curr - z_prev)
                    hist_entry["x"] = float(interp_pos[0])
                    hist_entry["y"] = float(interp_pos[1])
                    hist_entry["smoothed_by_oos"] = True

            # Reset velocity covariance to nominal process noise
            self.P[2, 2] = 25.0
            self.P[3, 3] = 25.0

    def update_with_oos(self, z_xy, score, frame_idx):
        prev_z = self.last_observation.copy()
        prev_frame = self.last_observation_frame
        delta_t = frame_idx - prev_frame
        newly_conf = self.update(z_xy, score, frame_idx)
        if delta_t >= 2:
            self.online_smoothing(z_xy, frame_idx, prev_z=prev_z, prev_frame=prev_frame)
        self.observations[frame_idx] = np.array([float(z_xy[0]), float(z_xy[1])], dtype=np.float64)
        return newly_conf


class OcSortFishTracker:
    """
    OC-SORT Tracker (CVPR 2023):
      1. Motion Cost + Direction Consistency Cost (OCM)
      2. 1st Association on high-score detections
      3. Observation-Centric Online Smoothing (OOS) on re-acquired tracks
      4. Observation-Centric Recovery (ORU) on lost/buffered tracks
    """
    def __init__(
        self,
        min_hits=3,
        max_age=25,
        d_max=75.0,
        lambda_ocm=0.35,
        match_thresh_high=0.85,
        match_thresh_oru=0.90,
    ):
        BaseKalmanTrack._id_counter = 1
        self.min_hits = min_hits
        self.max_age = max_age
        self.d_max = float(d_max)
        self.lambda_ocm = float(lambda_ocm)
        self.match_thresh_high = float(match_thresh_high)
        self.match_thresh_oru = float(match_thresh_oru)

        self.tracks = []
        self.deleted_tracks = []
        self.cumulative_unique_count = 0
        self.naive_frame_sum = 0
        self.oos_recoveries = 0
        self.oru_recoveries = 0

    def _compute_cost_matrix(self, dets_xy, candidate_tracks, use_last_obs=False):
        n_dets = len(dets_xy)
        n_trks = len(candidate_tracks)
        if n_dets == 0 or n_trks == 0:
            return np.zeros((n_dets, n_trks), dtype=np.float32)

        cost_matrix = np.full((n_dets, n_trks), 1e6, dtype=np.float32)

        for i in range(n_dets):
            p_d = dets_xy[i, :2]
            for j, trk in enumerate(candidate_tracks):
                ref_pos = trk.last_observation if use_last_obs else trk.pos
                euclid_dist = float(np.linalg.norm(p_d - ref_pos))
                gate = self.d_max * (1.0 + 0.05 * min(trk.time_since_update, 15))
                if euclid_dist > gate:
                    continue

                c_dist = euclid_dist / self.d_max

                # OCM (Observation-Centric Momentum) Direction Cost
                vel = trk.vel
                speed = float(np.linalg.norm(vel))
                if speed > 1.0:
                    disp = p_d - ref_pos
                    disp_norm = float(np.linalg.norm(disp))
                    if disp_norm > 1e-3:
                        cos_sim = float(np.dot(vel, disp) / (speed * disp_norm))
                        c_dir = 0.5 * (1.0 - np.clip(cos_sim, -1.0, 1.0))
                    else:
                        c_dir = 0.0
                else:
                    c_dir = 0.0

                cost_matrix[i, j] = (1.0 - self.lambda_ocm) * c_dist + self.lambda_ocm * c_dir

        return cost_matrix

    def _associate(self, dets, candidate_tracks, thresh, use_last_obs=False):
        if len(dets) == 0 or len(candidate_tracks) == 0:
            return [], list(range(len(dets))), list(range(len(candidate_tracks)))

        cost = self._compute_cost_matrix(dets[:, :2], candidate_tracks, use_last_obs=use_last_obs)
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
        self.naive_frame_sum += len(d_high)

        # 1. Kalman Predict
        for trk in self.tracks:
            trk.predict()

        # 2. First-stage Association (High-score detections against all active tracks)
        matches_1, unmatched_det_idx, unmatched_trk_idx = self._associate(
            d_high, self.tracks, self.match_thresh_high, use_last_obs=False
        )

        for det_i, trk_j in matches_1:
            trk = self.tracks[trk_j]
            if trk.time_since_update >= 2:
                self.oos_recoveries += 1
            newly_conf = trk.update_with_oos(d_high[det_i, :2], d_high[det_i, 2], frame_idx)
            if newly_conf:
                self.cumulative_unique_count += 1
                trk.unique_id = self.cumulative_unique_count

        # 3. ORU (Observation-Centric Recovery from Untracked tracks):
        # Match remaining high-confidence detections against lost tracks using their last observed positions
        remaining_high = d_high[unmatched_det_idx] if len(unmatched_det_idx) > 0 else np.zeros((0, 3))
        lost_tracks = [self.tracks[j] for j in unmatched_trk_idx if self.tracks[j].time_since_update > 0]

        matches_oru, rem_det_sub, rem_lost_sub = self._associate(
            remaining_high, lost_tracks, self.match_thresh_oru, use_last_obs=True
        )

        matched_in_oru_orig_dets = set()
        matched_in_oru_trks = set()

        for det_sub_i, trk_sub_j in matches_oru:
            orig_det_i = unmatched_det_idx[det_sub_i]
            matched_in_oru_orig_dets.add(orig_det_i)
            trk_obj = lost_tracks[trk_sub_j]
            matched_in_oru_trks.add(trk_obj.track_id)
            self.oru_recoveries += 1
            self.oos_recoveries += 1
            newly_conf = trk_obj.update_with_oos(d_high[orig_det_i, :2], d_high[orig_det_i, 2], frame_idx)
            if newly_conf:
                self.cumulative_unique_count += 1
                trk_obj.unique_id = self.cumulative_unique_count

        # Update unmatched detections
        final_unmatched_dets = [i for i in unmatched_det_idx if i not in matched_in_oru_orig_dets]

        # 4. Mark missed tracks
        for j in unmatched_trk_idx:
            trk = self.tracks[j]
            if trk.track_id not in matched_in_oru_trks:
                trk.mark_missed()

        # 5. Spawn new tracks from remaining unmatched high-score detections
        for det_i in final_unmatched_dets:
            new_trk = OcSortTrack(
                d_high[det_i, 0],
                d_high[det_i, 1],
                d_high[det_i, 2],
                frame_idx,
                min_hits=self.min_hits,
                max_age=self.max_age,
            )
            if new_trk.counted_unique:
                self.cumulative_unique_count += 1
                new_trk.unique_id = self.cumulative_unique_count
            self.tracks.append(new_trk)

        # 6. Prune deleted tracks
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
            "tracker": "OC-SORT (CVPR 2023)",
            "frame_idx": frame_idx,
            "cumulative_unique": self.cumulative_unique_count,
            "naive_sum": self.naive_frame_sum,
            "active_confirmed": len(confirmed_active),
            "active_buffered": len(buffered_active),
            "oos_recoveries": self.oos_recoveries,
            "oru_recoveries": self.oru_recoveries,
        }

    def get_all_confirmed_trajectories(self):
        all_trks = self.tracks + self.deleted_tracks
        return [t for t in all_trks if t.counted_unique]


# -----------------------------------------------------------------------------
# 3. OA-SORT: Occlusion-Aware SORT (CVPR 2026)
# -----------------------------------------------------------------------------
class OaSortTrack(OcSortTrack):
    """
    OA-SORT Trajectory:
      - Continuous Occlusion Severity Index (Sev)
      - Dynamic Measurement Covariance (R_dyn)
      - Bias-Aware Momentum (BAM)
    """
    def __init__(self, x, y, score, frame_idx, min_hits=3, max_age=30, beta_cov=2.5, gamma_bam=0.85):
        super().__init__(x, y, score, frame_idx, min_hits=min_hits, max_age=max_age)
        self.beta_cov = float(beta_cov)
        self.gamma_bam = float(gamma_bam)
        self.bam_bias = np.zeros(2, dtype=np.float64)
        self.current_sev = 0.0
        self.offset_compensations = 0

    def update_with_oa(self, z_xy, score, frame_idx, sev=0.0):
        """
        Updates track state using Dynamic Measurement Covariance (R_dyn):
          R_dyn = R_0 * (1 + beta * Sev)
        During severe occlusion (Sev -> 1), measurement noise R_dyn is inflated,
        trusting kinematic prediction over noisy/smeared centroid measurements!
        """
        self.current_sev = float(sev)
        # Dynamically inflate measurement covariance
        R_dyn = self.R_0 * (1.0 + self.beta_cov * self.current_sev)

        # BAM (Bias-Aware Momentum) Update — track exponential innovation residual
        z = np.array([float(z_xy[0]), float(z_xy[1])], dtype=np.float64)
        innov = z - self.pos
        self.bam_bias = self.gamma_bam * self.bam_bias + (1.0 - self.gamma_bam) * innov

        # Capture previous observation BEFORE self.update overwrites last_observation_frame
        prev_z = self.last_observation.copy()
        prev_frame = self.last_observation_frame
        delta_t = frame_idx - prev_frame

        # Kalman update with R_dyn
        newly_conf = self.update(z_xy, score, frame_idx, R_override=R_dyn)

        if delta_t >= 2:
            self.online_smoothing(z_xy, frame_idx, prev_z=prev_z, prev_frame=prev_frame)
        elif self.current_sev < 0.25:
            # Gentle bounded velocity momentum correction only outside severe occlusion
            self.x[2:4] += np.clip(0.05 * self.bam_bias, -1.5, 1.5)

        self.observations[frame_idx] = z.copy()
        return newly_conf


class OaSortFishTracker:
    """
    OA-SORT Tracker (CVPR 2026):
      1. OAM (Occlusion-Aware Module): Computes mutual Gaussian Map overlap severity Sev_i
      2. OAO (Occlusion-Aware Offset): Compensates for centroid displacement during overlap
         in the Hungarian Cost Matrix
      3. Dynamic Measurement Covariance R_dyn = R_0 * (1 + beta * Sev)
      4. Bias-Aware Momentum (BAM)
      5. Observation-Centric Online Smoothing (OOS)
      6. Two-Stage BYTE Low-Confidence Recovery Filter
    """
    def __init__(
        self,
        min_hits=3,
        max_age=25,
        d_max=75.0,
        sigma_occ=32.0,
        lambda_ocm=0.30,
        mu_offset=0.25,
        beta_cov=2.5,
        gamma_bam=0.85,
        match_thresh_high=0.85,
        match_thresh_low=0.92,
    ):
        BaseKalmanTrack._id_counter = 1
        self.min_hits = min_hits
        self.max_age = max_age
        self.d_max = float(d_max)
        self.sigma_occ = float(sigma_occ)
        self.lambda_ocm = float(lambda_ocm)
        self.mu_offset = float(mu_offset)
        self.beta_cov = float(beta_cov)
        self.gamma_bam = float(gamma_bam)
        self.match_thresh_high = float(match_thresh_high)
        self.match_thresh_low = float(match_thresh_low)

        self.tracks = []
        self.deleted_tracks = []
        self.cumulative_unique_count = 0
        self.naive_frame_sum = 0
        self.oos_recoveries = 0
        self.byte_recoveries = 0
        self.offset_compensations = 0

    def _compute_occlusion_severity_and_offsets(self, dets_xy):
        """
        OAM (Occlusion-Aware Module) & OAO (Occlusion-Aware Offset):
          Sev(i, k) = exp(- ||p_i - p_k||^2 / (2 * sigma_occ^2))
          Sev_i = max_{k != i} Sev(i, k)
          Delta_offset_i = sum_{k != i} Sev(i, k) * (p_i - p_k) / (||p_i - p_k|| + eps)
        """
        n = len(dets_xy)
        if n <= 1:
            return np.zeros(n, dtype=np.float32), np.zeros((n, 2), dtype=np.float32)

        diff = dets_xy[:, None, :2] - dets_xy[None, :, :2]  # (N, N, 2)
        dists = np.linalg.norm(diff, axis=-1)  # (N, N)
        np.fill_diagonal(dists, np.inf)

        # Gaussian overlap energy
        sev_matrix = np.exp(- (dists ** 2) / (2.0 * (self.sigma_occ ** 2)))
        np.fill_diagonal(sev_matrix, 0.0)

        # Max occlusion severity per detection
        sev_per_det = np.max(sev_matrix, axis=1)

        # Directional offset vector (points away from overlapping neighbors)
        unit_vecs = diff / (dists[:, :, None] + 1e-6)
        offsets = np.sum(sev_matrix[:, :, None] * unit_vecs, axis=1)

        return sev_per_det, offsets

    def _compute_cost_matrix(self, dets_xy, sev_per_det, offsets, candidate_tracks, use_last_obs=False):
        n_dets = len(dets_xy)
        n_trks = len(candidate_tracks)
        if n_dets == 0 or n_trks == 0:
            return np.zeros((n_dets, n_trks), dtype=np.float32)

        cost_matrix = np.full((n_dets, n_trks), 1e6, dtype=np.float32)

        for i in range(n_dets):
            p_d = dets_xy[i, :2]
            sev_i = sev_per_det[i]
            offset_i = offsets[i]

            for j, trk in enumerate(candidate_tracks):
                p_hat = trk.last_observation if use_last_obs else trk.pos
                euclid_dist = float(np.linalg.norm(p_d - p_hat))
                gate = self.d_max * (1.0 + 0.05 * min(trk.time_since_update, 15))
                if euclid_dist > gate:
                    continue

                c_dist = euclid_dist / self.d_max

                # OCM (Direction Consistency Cost)
                vel = trk.vel
                speed = float(np.linalg.norm(vel))
                if speed > 1.0:
                    disp = p_d - p_hat
                    disp_norm = float(np.linalg.norm(disp))
                    if disp_norm > 1e-3:
                        cos_sim = float(np.dot(vel, disp) / (speed * disp_norm))
                        c_dir = 0.5 * (1.0 - np.clip(cos_sim, -1.0, 1.0))
                    else:
                        c_dir = 0.0
                else:
                    c_dir = 0.0

                # OAO (Occlusion-Aware Offset Compensation):
                # When fish overlap, centroid pulls away from occluder.
                # Project offset vector onto track-to-detection displacement vector.
                disp = p_hat - p_d
                disp_norm = float(np.linalg.norm(disp))
                if disp_norm > 1e-3 and sev_i > 0.10:
                    oao_comp = float(np.dot(offset_i, disp) / disp_norm)
                    oao_comp = float(np.clip(oao_comp, -0.5, 0.5))
                else:
                    oao_comp = 0.0

                # Final compensated cost: C_corr = C_dist + lambda * C_dir - mu * OAO
                c_final = (1.0 - self.lambda_ocm) * c_dist + self.lambda_ocm * c_dir - self.mu_offset * oao_comp
                cost_matrix[i, j] = max(0.0, c_final)

        return cost_matrix

    def _associate(self, dets, sev, offsets, candidate_tracks, thresh, use_last_obs=False):
        if len(dets) == 0 or len(candidate_tracks) == 0:
            return [], list(range(len(dets))), list(range(len(candidate_tracks)))

        cost = self._compute_cost_matrix(dets[:, :2], sev, offsets, candidate_tracks, use_last_obs=use_last_obs)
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
        self.naive_frame_sum += len(d_high)

        # 1. Kalman Predict across all active tracks
        for trk in self.tracks:
            trk.predict()

        # 2. OAM & OAO: Compute continuous mutual occlusion severity across detections
        sev_high, offsets_high = self._compute_occlusion_severity_and_offsets(d_high)

        # Count active offset compensations
        active_high_occs = np.sum(sev_high > 0.25)
        self.offset_compensations += int(active_high_occs)

        # 3. 1st Association: D_high against active tracks
        matches_1, unmatched_high_idx, unmatched_trk_idx = self._associate(
            d_high, sev_high, offsets_high, self.tracks, self.match_thresh_high, use_last_obs=False
        )

        for det_i, trk_j in matches_1:
            trk = self.tracks[trk_j]
            if trk.time_since_update >= 2:
                self.oos_recoveries += 1
            newly_conf = trk.update_with_oa(
                d_high[det_i, :2], d_high[det_i, 2], frame_idx, sev=sev_high[det_i]
            )
            if newly_conf:
                self.cumulative_unique_count += 1
                trk.unique_id = self.cumulative_unique_count

        # 4. 2nd Association (BYTE with Occlusion Awareness):
        # Match low-confidence detections D_low against remaining unmatched tracks
        remaining_tracks = [self.tracks[j] for j in unmatched_trk_idx]
        still_unmatched_tracks = remaining_tracks
        if len(d_low) > 0 and len(remaining_tracks) > 0:
            sev_low, offsets_low = self._compute_occlusion_severity_and_offsets(d_low)
            matches_2, unmatched_low_idx, still_unmatched_sub = self._associate(
                d_low, sev_low, offsets_low, remaining_tracks, self.match_thresh_low, use_last_obs=False
            )
            for det_i, sub_j in matches_2:
                trk = remaining_tracks[sub_j]
                self.byte_recoveries += 1
                if trk.time_since_update >= 2:
                    self.oos_recoveries += 1
                newly_conf = trk.update_with_oa(
                    d_low[det_i, :2], d_low[det_i, 2], frame_idx, sev=sev_low[det_i]
                )
                if newly_conf:
                    self.cumulative_unique_count += 1
                    trk.unique_id = self.cumulative_unique_count
            still_unmatched_tracks = [remaining_tracks[j] for j in still_unmatched_sub]

        # 5. ORU (Observation-Centric Recovery): Match unmatched D_high against lost tracks via last_observation
        lost_tracks = [t for t in still_unmatched_tracks if t.time_since_update > 0]
        matched_oru_orig_dets = set()
        matched_oru_trks = set()
        if len(unmatched_high_idx) > 0 and len(lost_tracks) > 0:
            rem_high = d_high[unmatched_high_idx]
            rem_sev = sev_high[unmatched_high_idx]
            rem_off = offsets_high[unmatched_high_idx]
            matches_oru, _, _ = self._associate(
                rem_high, rem_sev, rem_off, lost_tracks, 0.90, use_last_obs=True
            )
            for det_sub_i, trk_sub_j in matches_oru:
                orig_i = unmatched_high_idx[det_sub_i]
                trk_obj = lost_tracks[trk_sub_j]
                matched_oru_orig_dets.add(orig_i)
                matched_oru_trks.add(trk_obj.track_id)
                self.oos_recoveries += 1
                newly_conf = trk_obj.update_with_oa(
                    d_high[orig_i, :2], d_high[orig_i, 2], frame_idx, sev=sev_high[orig_i]
                )
                if newly_conf:
                    self.cumulative_unique_count += 1
                    trk_obj.unique_id = self.cumulative_unique_count

        for trk in still_unmatched_tracks:
            if trk.track_id not in matched_oru_trks:
                trk.mark_missed()

        # 6. Spawn new tracks from remaining unmatched high-confidence detections ONLY
        for det_i in unmatched_high_idx:
            if det_i in matched_oru_orig_dets:
                continue
            new_trk = OaSortTrack(
                d_high[det_i, 0],
                d_high[det_i, 1],
                d_high[det_i, 2],
                frame_idx,
                min_hits=self.min_hits,
                max_age=self.max_age,
                beta_cov=self.beta_cov,
                gamma_bam=self.gamma_bam,
            )
            new_trk.current_sev = float(sev_high[det_i])
            if new_trk.counted_unique:
                self.cumulative_unique_count += 1
                new_trk.unique_id = self.cumulative_unique_count
            self.tracks.append(new_trk)

        # 6. Prune deleted tracks
        active = []
        for trk in self.tracks:
            if trk.state == "Deleted":
                self.deleted_tracks.append(trk)
            else:
                active.append(trk)
        self.tracks = active

        confirmed_active = [t for t in self.tracks if t.state == "Confirmed"]
        buffered_active = [t for t in self.tracks if t.state == "Buffered"]

        avg_sev = float(np.mean(sev_high)) if len(sev_high) > 0 else 0.0

        return {
            "tracker": "OA-SORT (CVPR 2026)",
            "frame_idx": frame_idx,
            "cumulative_unique": self.cumulative_unique_count,
            "naive_sum": self.naive_frame_sum,
            "active_confirmed": len(confirmed_active),
            "active_buffered": len(buffered_active),
            "oos_recoveries": self.oos_recoveries,
            "byte_recoveries": self.byte_recoveries,
            "mean_occlusion_severity": avg_sev,
            "offset_compensations": self.offset_compensations,
        }

    def get_all_confirmed_trajectories(self):
        all_trks = self.tracks + self.deleted_tracks
        return [t for t in all_trks if t.counted_unique]
