"""Pretrained detections, explicit sensor association and 3D Kalman tracking.

There is no locally learned fusion or motion head in this profile. Camera
association labels a LiDAR detection; radar returns provide retained supporting
measurements, without moving the LiDAR box or treating Doppler as road speed.
All positions and velocities remain relative to the moving LiDAR frame.
"""

from copy import deepcopy
from dataclasses import dataclass
import time
import numpy as np
from scipy.optimize import linear_sum_assignment
from .geometry import iou, oriented_corners, project, transform_points
from .perception import Object3D
from .quality import lidar_proposal_issues


def canonical(label):
    return {"pedestrian": "person", "construction_vehicle": "truck",
            "trailer": "truck"}.get(label, label)


def assign_with_abstention(costs, null_cost):
    """One observation per row, with a private no-match column for every row."""
    costs = np.asarray(costs, dtype=float)
    rows, columns = costs.shape
    if not rows or not columns:
        return []
    extended = np.full((rows, columns + rows), 1e6)
    extended[:, :columns] = np.where(np.isfinite(costs), costs, 1e6)
    extended[np.arange(rows), columns + np.arange(rows)] = null_cost
    r, c = linear_sum_assignment(extended)
    return [(int(a), int(b)) for a, b in zip(r, c)
            if b < columns and extended[a, b] < null_cost]


def camera_association(objects, detections, camera_from_lidar, K, width, height,
                       min_iou=.10):
    """Project oriented boxes, class-gate and assign clipped image rectangles.

    Boxes outside the image or intersecting the near plane abstain. Such LiDAR
    objects remain valid 3D observations. A camera miss never deletes them.
    """
    projected = [None] * len(objects)
    costs = np.full((len(objects), len(detections)), np.inf)
    for index, obj in enumerate(objects):
        obj.camera_visibility = "out_of_view"
        obj.camera_index = None
        corners = oriented_corners(obj.center, obj.size, obj.yaw)
        pixels, _, depth = project(corners, camera_from_lidar, K, width, height)
        if not (depth > .1).all() or not np.isfinite(pixels).all():
            obj.camera_visibility = "near_plane_or_behind"
            continue
        box = np.r_[pixels.min(0), pixels.max(0)]
        box[[0, 2]] = np.clip(box[[0, 2]], 0, width)
        box[[1, 3]] = np.clip(box[[1, 3]], 0, height)
        if (box[2:] <= box[:2]).any():
            continue
        projected[index] = box
        obj.projected_xyxy = box.copy()
        obj.camera_visibility = "in_view_unmatched"
        for camera_index, detection in enumerate(detections):
            rectangle = np.asarray(detection["xyxy"], dtype=float)
            if rectangle.shape != (4,) or not np.isfinite(rectangle).all():
                continue
            if canonical(obj.lidar_label) != canonical(detection["label"]):
                continue
            overlap = iou(box, rectangle)
            if overlap >= min_iou:
                costs[index, camera_index] = 1 - overlap
    pairs = assign_with_abstention(costs, 1 - min_iou + 1e-6)
    matches = []
    for index, camera_index in pairs:
        obj, detection = objects[index], detections[camera_index]
        obj.label = canonical(detection["label"])
        obj.camera_visibility = "matched"
        obj.camera_index = camera_index
        obj.camera_confidence = float(detection["confidence"])
        obj.sources.append("camera")
        matches.append(dict(lidar_index=index, camera_index=camera_index,
                            camera_xyxy=list(map(float, detection["xyxy"])),
                            projected_xyxy=projected[index].tolist(),
                            iou=float(1 - costs[index, camera_index])))
    return matches


def radar_tokens(raw, lidar_from_radar, configuration):
    """Retain point measurements; tokens are XYZ,v,RCS,range,azimuth,elevation.

    XYZ uses the common LiDAR frame. Range and angles refer to the radar sensor.
    Missing v/RCS become zero with a separate validity mask, not a measurement.
    """
    raw = np.asarray(raw, dtype=float).reshape(-1, 5)
    valid_xyz = np.isfinite(raw[:, :3]).all(1)
    raw = raw[valid_xyz]
    xyz = transform_points(raw[:, :3], lidar_from_radar)
    finite = np.isfinite(xyz).all(1)
    radius = np.linalg.norm(raw[:, :3], axis=1)
    keep = (finite & (radius >= configuration.get("min_range_m", 1.))
            & (radius <= configuration.get("max_range_m", 65.))
            & (np.abs(xyz[:, 1]) <= configuration.get("max_lateral_m", 30.))
            & (np.abs(xyz[:, 2]) <= configuration.get("max_height_m", 5.)))
    raw, xyz, radius = raw[keep], xyz[keep], radius[keep]
    attributes_valid = np.isfinite(raw[:, 3:5])
    attributes = np.where(attributes_valid, raw[:, 3:5], 0.)
    azimuth = np.arctan2(raw[:, 1], raw[:, 0])
    elevation = np.arctan2(raw[:, 2], np.linalg.norm(raw[:, :2], axis=1))
    return np.c_[xyz, attributes, radius, azimuth, elevation], attributes_valid


def radar_association(objects, tokens, attributes_valid, gate=2.5, max_vertical=2.,
                      eligible_indices=None):
    """Nearest eligible LiDAR centre owns each point; keep every owned return.

    This is supporting object-level association, not a radar object detector.
    No clustering, position averaging, or Doppler-to-velocity update is applied.
    The processor restricts eligibility to accepted camera/LiDAR pairs whenever
    camera fusion is enabled; its LiDAR/radar ablation explicitly lifts that gate.
    """
    count = len(tokens)
    owner = np.full(count, -1, dtype=int)
    distance = np.full(count, np.inf)
    for index, obj in enumerate(objects):
        if eligible_indices is not None and index not in eligible_indices:
            continue
        delta = tokens[:, :3] - obj.center
        xy_distance = np.linalg.norm(delta[:, :2], axis=1)
        eligible = (xy_distance <= gate) & (np.abs(delta[:, 2]) <= max_vertical)
        take = eligible & (xy_distance < distance)
        owner[take], distance[take] = index, xy_distance[take]
    matches = []
    for index, obj in enumerate(objects):
        chosen = np.flatnonzero(owner == index)
        obj.radar_point_indices = chosen
        obj.radar_points = tokens[chosen, :3].copy()
        obj.radar_features = tokens[chosen].copy()
        obj.radar_attribute_valid = attributes_valid[chosen].copy()
        if not len(chosen):
            continue
        valid_velocity = attributes_valid[chosen, 0]
        velocity = tokens[chosen, 3][valid_velocity]
        obj.radial_velocity = float(np.median(velocity)) if len(velocity) else None
        obj.sources.append("radar")
        matches.append(dict(lidar_index=index, point_indices=chosen.tolist(),
                            point_count=len(chosen), nearest_distance_m=float(distance[chosen].min()),
                            radial_velocity_sensor=obj.radial_velocity))
    return matches


@dataclass
class Track3D:
    id: int
    state_3d: np.ndarray
    covariance_3d: np.ndarray
    object: Object3D
    last_seen: float
    hits: int = 1
    measured: bool = True

    @property
    def state(self):
        """Legacy ROS/display view: x,y,vx,vy. Internal filter remains 6D."""
        return self.state_3d[[0, 1, 3, 4]]

    @property
    def covariance(self):
        axes = [0, 1, 3, 4]
        return self.covariance_3d[np.ix_(axes, axes)]

    @property
    def velocity_xyz(self):
        return self.state_3d[3:].copy()


class KalmanTracker3D:
    """XYZ constant-velocity filtering with gated, class-aware data association.

    State is [x,y,z,vx,vy,vz], with measurement position only. Doppler and the
    detector's unvalidated velocity channels are deliberately not filter inputs.
    """
    def __init__(self, gate_m=3., max_age_s=.7, min_hits=2,
                 acceleration_std_mps2=3., measurement_std_m=(.5, .5, .7),
                 mahalanobis_gate=11.345, publish_predictions=False):
        self.gate_m, self.max_age_s, self.min_hits = gate_m, max_age_s, min_hits
        self.acceleration_std = acceleration_std_mps2
        self.R = np.diag(np.asarray(measurement_std_m, float) ** 2)
        self.mahalanobis_gate = mahalanobis_gate
        self.publish_predictions = publish_predictions
        self.tracks, self.next_id, self.last_time = [], 1, None

    def reset(self):
        self.tracks.clear()
        self.next_id, self.last_time = 1, None

    def update(self, objects, timestamp):
        if not np.isfinite(timestamp):
            raise ValueError("Tracking timestamp must be finite")
        if self.last_time is not None and (timestamp <= self.last_time or timestamp - self.last_time > 2):
            self.tracks.clear()
            self.last_time = None
        dt = 0. if self.last_time is None else timestamp - self.last_time
        self.last_time = timestamp
        self.tracks = [t for t in self.tracks if timestamp - t.last_seen <= self.max_age_s]
        F = np.eye(6)
        F[:3, 3:] = np.eye(3) * dt
        G = np.vstack((np.eye(3) * dt**2 / 2, np.eye(3) * dt))
        Q = G @ G.T * self.acceleration_std**2 + np.eye(6) * 1e-6
        H = np.eye(3, 6)
        for track in self.tracks:
            track.state_3d = F @ track.state_3d
            track.covariance_3d = F @ track.covariance_3d @ F.T + Q
            track.measured = False
        costs = np.full((len(self.tracks), len(objects)), np.inf)
        for i, track in enumerate(self.tracks):
            for j, obj in enumerate(objects):
                if canonical(track.object.label) != canonical(obj.label):
                    continue
                innovation = obj.center - H @ track.state_3d
                S = H @ track.covariance_3d @ H.T + self.R
                squared = float(innovation @ np.linalg.solve(S, innovation))
                size_difference = np.abs(np.log(obj.size / track.object.size)).max()
                if (np.linalg.norm(innovation) > self.gate_m or squared > self.mahalanobis_gate
                        or size_difference > 1.):
                    continue
                feature_cost = 0.
                a, b = getattr(track.object, "lidar_features", None), getattr(obj, "lidar_features", None)
                if a is not None and b is not None:
                    norm = np.linalg.norm(a) * np.linalg.norm(b)
                    if norm > 1e-9:
                        feature_cost = .15 * (1 - np.clip(np.dot(a, b) / norm, -1, 1))
                costs[i, j] = squared / self.mahalanobis_gate + .1 * size_difference + feature_cost
        used = set()
        for i, j in assign_with_abstention(costs, 1.4):
            track, obj = self.tracks[i], objects[j]
            S = H @ track.covariance_3d @ H.T + self.R
            gain = np.linalg.solve(S, H @ track.covariance_3d).T
            track.state_3d += gain @ (obj.center - H @ track.state_3d)
            residual = np.eye(6) - gain @ H
            track.covariance_3d = residual @ track.covariance_3d @ residual.T + gain @ self.R @ gain.T
            track.object = deepcopy(obj)
            track.last_seen, track.measured = timestamp, True
            track.hits += 1
            used.add(j)
        for j, obj in enumerate(objects):
            if j in used:
                continue
            self.tracks.append(Track3D(
                self.next_id, np.r_[obj.center, np.zeros(3)],
                np.diag([*np.diag(self.R), 16., 16., 16.]), deepcopy(obj), timestamp,
            ))
            self.next_id += 1
        for track in self.tracks:
            track.object.center = track.state_3d[:3].copy()
        return [t for t in self.tracks if t.hits >= self.min_hits
                and (t.measured or self.publish_predictions)]


class RuleBasedProcessor:
    lidar_fields = ("x", "y", "z", "intensity")
    radar_fields = ("x", "y", "z", "v", "RCS")

    def annotate(self, image, result):
        from .display import annotate_rule_frame
        return annotate_rule_frame(self, image, result)

    def __init__(self, cfg, lidar_from_camera, lidar_from_radar, detector=None,
                 lidar_detector=None, mask_tracker=None):
        self.cfg, self.detector = cfg, detector
        self.K = np.asarray(cfg["camera"]["K"], float).reshape(3, 3)
        self.camera_from_lidar = np.linalg.inv(lidar_from_camera)
        self.lidar_from_radar = np.asarray(lidar_from_radar, float)
        rules = cfg["rule_based"]
        if lidar_detector is None:
            from .neural_models import VoxelNeXtDetector
            lidar_detector = VoxelNeXtDetector(rules["lidar"])
        self.lidar_detector = lidar_detector
        self.tracker = KalmanTracker3D(**rules["tracking"])
        self.mask_tracker = mask_tracker
        if rules.get("camera_masks", False) and self.mask_tracker is None:
            from .neural_models import SAMMemoryTracker
            self.mask_tracker = SAMMemoryTracker(rules["sam"])

    def reset_tracking(self):
        self.tracker.reset()
        if self.mask_tracker is not None:
            self.mask_tracker.reset()

    def process(self, image, lidar, radar, timestamp, modality="all"):
        if modality not in ("all", "lidar", "camera_lidar", "lidar_radar"):
            raise ValueError("Unknown rule-based sensor modality")
        if not np.isfinite(timestamp):
            raise ValueError("Perception timestamp must be finite")
        if image.shape[1::-1] != (self.cfg["camera"]["width"], self.cfg["camera"]["height"]):
            raise ValueError("Image dimensions differ from camera calibration")
        if self.tracker.last_time is not None and (
                timestamp <= self.tracker.last_time or timestamp - self.tracker.last_time > 2):
            self.reset_tracking()
        start = time.perf_counter()
        rules = self.cfg["rule_based"]
        camera_enabled = modality in ("all", "camera_lidar")
        boxes = self.detector.detect(image) if camera_enabled and self.detector else []
        lidar = np.asarray(lidar, float).reshape(-1, 4)
        valid = np.isfinite(lidar).all(1)
        # Match the published checkpoint's actual voxelization bounds.
        valid &= (lidar[:, :3] >= [-54., -54., -5.]).all(1)
        valid &= (lidar[:, :3] < [54., 54., 3.]).all(1)
        clean_lidar = lidar[valid]
        if len(clean_lidar):
            prediction = self.lidar_detector.detect(clean_lidar)
        else:
            prediction = dict(boxes=np.empty((0, 9)), scores=np.empty(0),
                              labels=np.empty(0, int), features=np.empty((0, 128)),
                              names=self.lidar_detector.names)
        issues = lidar_proposal_issues(
            prediction["boxes"], prediction["scores"], prediction["labels"],
            prediction["names"], rules["lidar"]["proposal_gate"], clean_lidar[:, :3],
        )
        objects, proposals, rejected_proposals = [], [], []
        for index, (box, score, label, feature) in enumerate(zip(
                prediction["boxes"], prediction["scores"], prediction["labels"], prediction["features"])):
            if issues[index] is not None:
                rejected_proposals.append(dict(box=np.asarray(box, float).copy(),
                    label=prediction["names"][int(label)], confidence=float(score),
                    reason=issues[index], raw_index=index))
                continue
            name = prediction["names"][int(label)]
            obj = Object3D(np.asarray(box[:3], float).copy(), np.asarray(box[3:6], float).copy(),
                           canonical(name), float(score), ["lidar"])
            obj.variance = np.diag(self.tracker.R)[:2].copy()
            obj.yaw = float(box[6])
            obj.lidar_label = name
            obj.lidar_features = np.nan_to_num(np.asarray(feature, float), nan=0., posinf=0., neginf=0.)
            obj.detection_index = len(objects)
            objects.append(obj)
            proposals.append(dict(box=np.asarray(box, float).copy(), label=name,
                                  confidence=float(score), origin="pretrained LiDAR"))
        camera_matches = camera_association(objects, boxes, self.camera_from_lidar, self.K,
            image.shape[1], image.shape[0], rules["camera_association"]["min_iou"]) if camera_enabled else []
        if not camera_enabled:
            for obj in objects:
                obj.camera_visibility, obj.camera_index = "camera_disabled", None
        raw_radar = np.empty((0, 5)) if radar is None or modality not in ("all", "lidar_radar") else radar
        tokens, attribute_valid = radar_tokens(raw_radar, self.lidar_from_radar, rules["radar"])
        radar_matches = radar_association(objects, tokens, attribute_valid,
            rules["radar"]["association_gate_m"], rules["radar"]["max_vertical_difference_m"],
            eligible_indices={m["lidar_index"] for m in camera_matches} if camera_enabled else None)
        tracks = self.tracker.update(objects, timestamp)
        visual = self.mask_tracker.update(image, boxes) if self.mask_tracker is not None and camera_enabled else []
        for instance in visual:
            instance["sam_id"] = instance["id"]
            instance["id"] = 100000 + instance["id"]
            candidates = []
            for track in tracks:
                camera_index = getattr(track.object, "camera_index", None)
                if track.measured and camera_index is not None and canonical(instance["label"]) == canonical(track.object.label):
                    candidates.append((iou(instance["bbox"], np.asarray(boxes[camera_index]["xyxy"])), track.id))
            if candidates and max(candidates)[0] >= .1:
                instance["id"] = max(candidates)[1]
        points = clean_lidar[:, :3]
        metrics = dict(time=timestamp, latency_ms=(time.perf_counter() - start) * 1000,
                       pipeline="rule_based", camera_detections=len(boxes), lidar_objects=len(objects),
                       radar_objects=len(tokens), radar_count_unit="filtered_points_not_clusters",
                       camera_matches=len(camera_matches), radar_matches=len(radar_matches),
                       tracks=len(tracks), measured_tracks=sum(t.measured for t in tracks),
                       three_sensor_objects=sum(len(o.sources) == 3 for o in objects),
                       camera_out_of_view=sum(o.camera_visibility in ("out_of_view", "near_plane_or_behind") for o in objects),
                       camera_in_view_unmatched=sum(o.camera_visibility == "in_view_unmatched" for o in objects),
                       unassigned_radar_points=len(tokens) - sum(m["point_count"] for m in radar_matches),
                       state_dimension=6, camera_masks_enabled=self.mask_tracker is not None,
                       association_method="class_iou_hungarian_with_abstention",
                       tracker_method="xyz_constant_velocity_kalman",
                       calibration_status=self.cfg["camera"]["status"])
        metrics.update(lidar_raw_objects=len(prediction["boxes"]),
                       lidar_rejected_objects=len(rejected_proposals),
                       rejected_3d_observations=len(rejected_proposals))
        for reason in ("invalid_geometry", "outside_release_classes", "detector_score", "class_dimensions", "point_support"):
            metrics["lidar_rejected_" + reason] = issues.count(reason)
        return dict(objects=objects, tracks=tracks, boxes=boxes, nonground=points,
                    radar_points=tokens[:, :3], radar_tokens=tokens,
                    radar_attribute_valid=attribute_valid, camera_matches=camera_matches,
                    radar_associations=radar_matches, detector_objects=proposals,
                    rejected_lidar_proposals=rejected_proposals,
                    lidar_proposals=proposals, visual_tracks=visual,
                    camera_masks=visual, metrics=metrics)
