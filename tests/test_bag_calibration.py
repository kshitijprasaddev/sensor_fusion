"""Recorded camera projection and clock selection without downloaded data."""
from pathlib import Path
import sqlite3
import numpy as np
import pytest
import yaml

pytest.importorskip('rclpy')
from rclpy.serialization import serialize_message
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from std_msgs.msg import Header
from group8_fusion.bag import Bag, CAMERA, CAMERA_INFO, LIDAR, RADAR, header_time_cdr

EPOCH = 1_700_000_000_000_000_000


def header(frame, stamp):
    value = Header(frame_id=frame)
    value.stamp.sec, value.stamp.nanosec = divmod(stamp, 10**9)
    return value


def create_bag(path, include_info=True, bad_lidar_clock=False, bad_latest_projection=False):
    connection = sqlite3.connect(path)
    connection.executescript('CREATE TABLE topics(id INTEGER PRIMARY KEY,name TEXT,type TEXT);'
                             'CREATE TABLE messages(id INTEGER PRIMARY KEY,topic_id INTEGER,timestamp INTEGER,data BLOB);')
    entries = [(CAMERA, 'sensor_msgs/msg/Image'), (LIDAR, 'sensor_msgs/msg/PointCloud2'),
               (RADAR, 'sensor_msgs/msg/PointCloud2')]
    if include_info:
        entries.append((CAMERA_INFO, 'sensor_msgs/msg/CameraInfo'))
    for tid, (name, typ) in enumerate(entries, 1):
        connection.execute('INSERT INTO topics VALUES(?,?,?)', (tid, name, typ))
        for index in range(2):
            stamp = EPOCH + index * 100_000_000
            if name == CAMERA:
                message = Image(header=header('cam0', stamp), width=2, height=2,
                                encoding='bgr8', step=6, data=[0] * 12)
                receipt = stamp + 90_000_000
            elif name == CAMERA_INFO:
                focal = 100. + 100 * index
                message = CameraInfo(header=header('cam0', stamp), width=2, height=2,
                    k=[focal, 0., 1., 0., focal, 1., 0., 0., 1.],
                    p=[focal, 0., 1., 0., 0., focal, 1., 0., 0., 0., 1., 0.])
                if bad_latest_projection and index == 1:
                    message.p = [0.] * 12
                receipt = stamp + 4_000_000
            else:
                message = PointCloud2(header=header('velodyne' if name == LIDAR else 'radar',
                    index * 100_000_000 if bad_lidar_clock and name == LIDAR else stamp))
                receipt = stamp + (150_000_000 if name == LIDAR else 100_000)
            connection.execute('INSERT INTO messages(topic_id,timestamp,data) VALUES(?,?,?)',
                               (tid, receipt, serialize_message(message)))
    connection.commit()
    connection.close()
    return path


def config():
    return dict(camera=dict(K=[1., 0., 1., 0., 1., 1., 0., 0., 1.],
                            width=2, height=2, status='approximate',
                            allow_approximate=True, use_bag_camera_info=True))


def test_auto_uses_shared_header_clock_and_serialized_replay_has_stable_selected_order(tmp_path):
    path = create_bag(tmp_path / 'recording.db3')
    bag = Bag(path, timestamp_policy='auto')
    try:
        assert bag.timestamp_policy == 'sensor_header'
        assert bag.read(CAMERA, 0)[0] == EPOCH
        assert bag.nearest(LIDAR, EPOCH)[0] == EPOCH
        rows = list(bag.serialized_messages())
        assert [row[1] for row in rows] == sorted(row[1] for row in rows)
        assert rows[0][0] == CAMERA  # Equal selected stamps retain SQLite row order.
        assert all(header_time_cdr(raw) == stamp for _, stamp, raw in rows)
        assert bag.start == EPOCH and bag.end == EPOCH + 100_000_000
    finally:
        bag.close()
    default = Bag(path)
    assert default.timestamp_policy == 'receipt'
    assert default.read(CAMERA, 0)[0] == EPOCH + 90_000_000
    default.close()


def test_auto_preserves_legacy_receipt_clock_and_explicit_bad_header_clock_fails(tmp_path):
    path = create_bag(tmp_path / 'legacy.db3', include_info=False, bad_lidar_clock=True)
    bag = Bag(path, timestamp_policy='auto')
    assert bag.timestamp_policy == 'receipt'
    assert bag.configure_camera(config())['camera']['status'] == 'approximate'
    bag.close()
    with pytest.raises(ValueError, match='Cannot use sensor_header'):
        Bag(path, timestamp_policy='sensor_header')


def test_latest_usable_rectified_projection_is_selected_without_second_distortion(tmp_path):
    bag = Bag(create_bag(tmp_path / 'camera.db3'), timestamp_policy='auto')
    original = config()
    updated = bag.configure_camera(original)
    assert original['camera']['K'][0] == 1.
    assert updated['camera']['K'][0] == 200.
    assert updated['camera']['status'] == 'calibrated'
    assert updated['camera']['calibration_source'].endswith('camera_info.P')
    assert updated['camera']['image_rectified'] is True
    assert any('not applied again' in note for note in updated['camera']['calibration_notes'])
    assert any('not a valid rotation' in note for note in updated['camera']['calibration_notes'])
    bag.close()


def test_bad_latest_camera_info_does_not_replace_an_earlier_usable_projection(tmp_path):
    bag = Bag(create_bag(tmp_path / 'camera.db3', bad_latest_projection=True))
    camera = bag.recorded_camera()
    assert camera['K'][0] == 100.
    assert any('Skipped 1' in note for note in camera['calibration_notes'])
    bag.close()


def test_external_projection_fallback_checks_dimensions_and_refuses_raw_autoware_K(tmp_path):
    bag = Bag(create_bag(tmp_path / 'legacy.db3', include_info=False))
    yaml_file = tmp_path / 'camera.yaml'
    yaml_file.write_text(yaml.safe_dump(dict(image_width=2, image_height=2,
        projection_matrix=dict(data=[100., 0., 1., 0., 0., 100., 1., 0., 0., 0., 1., 0.]))))
    cfg = config()
    cfg['camera']['calibration_file'] = str(yaml_file)
    assert bag.configure_camera(cfg)['camera']['K'][0] == 100.
    yaml_file.write_text('%YAML:1.0\n---\nCameraMat: placeholder\n')
    with pytest.raises(ValueError, match='raw intrinsics'):
        bag.configure_camera(cfg)
    bag.close()


def test_empty_download_is_rejected_without_sqlite_creating_a_file(tmp_path):
    empty = tmp_path / 'incomplete.db3'
    empty.touch()
    with pytest.raises(ValueError, match='missing or empty'):
        Bag(empty)
    assert empty.stat().st_size == 0
    absent = tmp_path / 'absent.db3'
    with pytest.raises(ValueError, match='missing or empty'):
        Bag(absent)
    assert not absent.exists()
