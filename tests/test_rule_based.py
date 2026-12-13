"""Rule-based fusion contracts, with fake pretrained detections on CPU."""

from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from group8_fusion.perception import Object3D
from group8_fusion.processor import load_config
from group8_fusion.rule_based import (
    KalmanTracker3D, RuleBasedProcessor, assign_with_abstention,
    camera_association, canonical, radar_association, radar_tokens,
)


def obj(x=0., y=0., z=10., label="car", size=(4., 2., 2.)):
    result = Object3D(np.array([x, y, z], float), np.array(size, float), label)
    result.yaw = 0.
    result.lidar_label = label
    result.lidar_features = np.ones(128)
    return result


def test_assignment_abstains_instead_of_forcing_forbidden_or_costly_edges():
    costs = np.array([[.1, np.inf], [.2, np.inf], [np.inf, np.inf]])
    assert assign_with_abstention(costs, .9) == [(0, 0)]
    assert assign_with_abstention(np.array([[.99]]), .9) == []
    assert assign_with_abstention(np.empty((0, 3)), .9) == []


def test_camera_projection_uses_yaw_class_gate_and_retains_out_of_view_lidar():
    objects = [obj(), obj(100.), obj(label="truck")]
    objects[0].yaw = np.pi / 2
    K = np.array([[100., 0, 50], [0, 100, 50], [0, 0, 1]])
    # Rotating the 4x2 footprint makes the camera box narrow rather than wide.
    rectangle = [50 - 100 / 9, 50 - 200 / 9, 50 + 100 / 9, 50 + 200 / 9]
    detections = [dict(xyxy=rectangle, label="car", confidence=.9)]
    matches = camera_association(objects, detections, np.eye(4), K, 100, 100)
    assert len(matches) == 1 and matches[0]["lidar_index"] == 0
    assert matches[0]["iou"] == pytest.approx(1.)
    assert objects[0].sources == ["lidar", "camera"]
    assert objects[1].camera_visibility == "out_of_view" and objects[1].sources == ["lidar"]
    assert objects[2].camera_visibility == "in_view_unmatched" and objects[2].label == "truck"
    assert len(objects) == 3


def test_camera_aliases_and_near_plane_abstention():
    person = obj(label="pedestrian")
    behind = obj(z=-1)
    matches = camera_association(
        [person, behind], [dict(xyxy=[25, 25, 75, 75], label="person", confidence=.8)],
        np.eye(4), np.array([[100, 0, 50], [0, 100, 50], [0, 0, 1]]), 100, 100,
    )
    assert len(matches) == 1 and person.label == "person"
    assert behind.camera_visibility == "near_plane_or_behind"
    assert canonical("trailer") == "truck"


def test_radar_tokens_retain_attributes_geometry_and_missing_flags():
    raw = np.array([[10, 0, 0, 2, -12], [11, 0, 0, np.nan, np.inf], [np.nan, 0, 0, 1, 2]], float)
    transform = np.eye(4)
    transform[0, 3] = 1.
    tokens, valid = radar_tokens(raw, transform, {})
    assert tokens.shape == (2, 8) and np.isfinite(tokens).all()
    np.testing.assert_allclose(tokens[0], [11, 0, 0, 2, -12, 10, 0, 0])
    assert valid.tolist() == [[True, True], [False, False]]
    assert not tokens[1, 3:5].any()
    empty, empty_valid = radar_tokens(np.empty((0, 5)), np.eye(4), {})
    assert empty.shape == (0, 8) and empty_valid.shape == (0, 2)


def test_radar_point_ownership_abstains_and_never_moves_lidar_boxes():
    objects = [obj(10., z=0.), obj(12., z=0.)]
    before = np.array([o.center.copy() for o in objects])
    tokens, valid = radar_tokens(
        np.array([[10.1, 0, 0, 2, 1], [10.2, 0, 0, 4, 2], [12.1, 0, 0, 7, 3], [40, 0, 0, 9, 4]]), np.eye(4), {},
    )
    matches = radar_association(objects, tokens, valid, gate=1.)
    assert [m["point_count"] for m in matches] == [2, 1]
    assert objects[0].radial_velocity == 3.
    assert objects[0].radar_features.shape == (2, 8)
    np.testing.assert_array_equal(np.array([o.center for o in objects]), before)
    assert objects[0].sources == ["lidar", "radar"]
    assert sum(m["point_count"] for m in matches) == 3


def test_radar_camera_match_gate_preserves_original_lidar_detection_indices():
    objects = [obj(10., z=0.), obj(12., z=0.)]
    tokens, valid = radar_tokens(np.array([[12.1, 0, 0, 2, 1]]), np.eye(4), {})
    matches = radar_association(objects, tokens, valid, gate=2.5, eligible_indices={1})
    assert matches[0]["lidar_index"] == 1 and matches[0]["point_indices"] == [0]
    assert objects[0].sources == ["lidar"] and not len(objects[0].radar_points)
    assert objects[1].sources == ["lidar", "radar"]


def test_kalman_tracks_xyz_motion_with_legacy_xy_state_and_positive_covariance():
    tracker = KalmanTracker3D(min_hits=2)
    for frame in range(40):
        timestamp = frame * .1
        tracks = tracker.update([obj(10 + timestamp, timestamp * .5, timestamp * .2)], timestamp)
    assert len(tracks) == 1 and tracks[0].id == 1
    track = tracks[0]
    assert track.state_3d.shape == (6,) and track.covariance_3d.shape == (6, 6)
    np.testing.assert_allclose(track.velocity_xyz, [1., .5, .2], atol=.05)
    np.testing.assert_allclose(track.state, track.state_3d[[0, 1, 3, 4]])
    np.testing.assert_allclose(track.object.center, track.state_3d[:3])
    assert np.linalg.eigvalsh(track.covariance_3d).min() > 0


def test_tracking_rejects_class_switch_jump_and_doppler_velocity_updates():
    tracker = KalmanTracker3D(min_hits=1)
    first = obj(10., z=0.)
    first.radial_velocity = 100.
    track = tracker.update([first], 0.)[0]
    assert not track.velocity_xyz.any()
    assert tracker.update([obj(10., z=0., label="bus")], .1)[0].id == 2
    assert tracker.update([obj(40., z=0.)], .2)[0].id == 3
    # Coasting is retained internally, but stale predictions are hidden by default.
    assert tracker.update([], .3) == []
    assert len(tracker.tracks) == 3
    assert tracker.update([], 2.) == [] and not tracker.tracks


def test_tracking_prediction_is_explicit_and_clock_rewind_resets_history():
    tracker = KalmanTracker3D(min_hits=1, publish_predictions=True)
    first = tracker.update([obj(10.)], 10.)[0]
    assert tracker.update([], 10.1)[0].measured is False
    new = tracker.update([obj(30.)], 1.)[0]
    assert new.id != first.id and len(tracker.tracks) == 1
    tracker.reset()
    assert tracker.next_id == 1 and tracker.last_time is None
    with pytest.raises(ValueError, match="finite"):
        tracker.update([], np.nan)


def configuration():
    cfg = load_config(Path(__file__).parents[1] / "src/group8_fusion/config/fusion_rule_based.yaml")
    cfg["camera"].update(width=100, height=100, K=[100., 0, 50, 0, 100, 50, 0, 0, 1])
    cfg["rule_based"]["tracking"]["min_hits"] = 1
    cfg["rule_based"]["lidar"]["proposal_gate"]["min_support_points"] = 0
    return cfg


class FakeLidar:
    names = ["car"]

    def detect(self, raw):
        return dict(boxes=np.array([[0., 0., 2., 4., 2., 1.5, 0., 0., 0.]]),
                    labels=np.array([0]), scores=np.array([.9]), features=np.ones((1, 128)), names=self.names)


def test_rule_processor_requires_no_queryfusion_or_gru_checkpoint_and_preserves_contract():
    cfg = configuration()
    assert "neural" not in cfg and cfg["rule_based"]["camera_masks"] is False
    camera = SimpleNamespace(detect=lambda image: [dict(xyxy=[15, 15, 85, 85], label="car", confidence=.9)])
    processor = RuleBasedProcessor(cfg, np.eye(4), np.eye(4), camera, lidar_detector=FakeLidar())
    result = processor.process(np.zeros((100, 100, 3), np.uint8), np.array([[0., 0., 2., 1.]]), None, 1.)
    assert result["metrics"]["pipeline"] == "rule_based"
    assert len(result["camera_matches"]) == len(result["tracks"]) == 1
    assert not result["camera_masks"]
    assert len(result["detector_objects"]) == 1
    assert result["tracks"][0].state_3d.shape == (6,)
    assert result["radar_tokens"].shape == (0, 8)


def test_release_proposal_gate_rejects_oversized_boxes_without_resizing_them():
    class Oversized(FakeLidar):
        def detect(self, raw):
            prediction = super().detect(raw)
            prediction["boxes"][0, 3] = 100.
            return prediction

    processor = RuleBasedProcessor(configuration(), np.eye(4), np.eye(4), lidar_detector=Oversized())
    result = processor.process(np.zeros((100, 100, 3), np.uint8), np.array([[0., 0., 2., 1.]]), None, 1.)
    assert not result["objects"] and not result["detector_objects"]
    assert result["rejected_lidar_proposals"][0]["reason"] == "class_dimensions"
    assert result["rejected_lidar_proposals"][0]["box"][3] == 100.
    assert result["metrics"]["lidar_rejected_class_dimensions"] == 1


def test_rule_processor_empty_or_nonfinite_lidar_bypasses_the_sparse_backend():
    class ForbiddenLidar:
        names = ["car"]

        def detect(self, raw):
            raise AssertionError("Empty LiDAR reached CUDA detector")

    processor = RuleBasedProcessor(configuration(), np.eye(4), np.eye(4), lidar_detector=ForbiddenLidar())
    for frame, raw in enumerate((np.empty((0, 4)), np.array([[np.nan, 0, 0, 1], [100, 0, 0, 1]]))):
        result = processor.process(np.zeros((100, 100, 3), np.uint8), raw, None, float(frame))
        assert not result["objects"] and not result["tracks"]
        assert result["metrics"]["lidar_objects"] == 0
    with pytest.raises(ValueError, match="Unknown"):
        processor.process(np.zeros((100, 100, 3), np.uint8), np.empty((0, 4)), None, 2., "radar_only")


@pytest.mark.parametrize("mode,expected", [("all", 1), ("lidar", 0), ("camera_lidar", 1), ("lidar_radar", 0)])
def test_camera_modality_switch_is_explicit(mode, expected):
    camera = SimpleNamespace(detect=lambda image: [dict(xyxy=[15, 15, 85, 85], label="car", confidence=.9)])
    processor = RuleBasedProcessor(configuration(), np.eye(4), np.eye(4), camera, lidar_detector=FakeLidar())
    result = processor.process(np.zeros((100, 100, 3), np.uint8), np.array([[0., 0., 2., 1.]]), None, 1., mode)
    assert result["metrics"]["camera_matches"] == expected


def test_all_mode_radar_requires_camera_match_but_lidar_radar_ablation_is_explicit():
    processor = RuleBasedProcessor(configuration(), np.eye(4), np.eye(4),
                                   lidar_detector=FakeLidar())
    image = np.zeros((100, 100, 3), np.uint8)
    lidar = np.array([[0., 0., 2., 1.]])
    radar = np.array([[1., 0., 2., 3., -10.]])
    all_mode = processor.process(image, lidar, radar, 1., "all")
    assert all_mode["metrics"]["camera_matches"] == all_mode["metrics"]["radar_matches"] == 0
    assert len(all_mode["radar_tokens"]) == 1  # Retain unmatched measured points.
    assert all_mode["metrics"]["unassigned_radar_points"] == 1
    ablation = processor.process(image, lidar, radar, 1.1, "lidar_radar")
    assert ablation["metrics"]["camera_matches"] == 0
    assert ablation["metrics"]["radar_matches"] == 1
    assert ablation["radar_associations"][0]["lidar_index"] == 0
    assert ablation["objects"][0].sources == ["lidar", "radar"]
