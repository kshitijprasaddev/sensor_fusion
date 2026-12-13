"""Read-only access to the supplied SQLite ROS bags. No raw data is rewritten."""
from pathlib import Path
import copy
import sqlite3
import struct
import numpy as np
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from .geometry import transform_matrix

CAMERA = '/blackfly_s/cam0/image_rectified'
LIDAR = '/velodyne/points_raw'
RADAR = '/PointCloudDetection'
CAMERA_INFO = '/blackfly_s/cam0/camera_info'


def header_time_cdr(serialized):
    """Read a leading CDR1 Header stamp without loading an image or cloud."""
    if len(serialized) < 12 or serialized[:2] not in (b'\x00\x00', b'\x00\x01'):
        raise ValueError('Expected CDR1 message with a leading Header')
    seconds, nanoseconds = struct.unpack_from('<iI' if serialized[1] == 1 else '>iI', serialized, 4)
    if seconds < 0 or nanoseconds >= 10**9:
        raise ValueError('Invalid recorded Header timestamp')
    return seconds * 10**9 + nanoseconds


def _projection_camera(width, height, projection):
    P = np.asarray(projection, dtype=float).reshape(3, 4)
    K = P[:, :3]
    if int(width) <= 0 or int(height) <= 0 or not np.isfinite(P).all():
        raise ValueError('Invalid camera dimensions or projection matrix')
    if K[0, 0] <= 0 or K[1, 1] <= 0 or not np.allclose(K[2], [0, 0, 1]):
        raise ValueError('Rectified projection must be a valid pinhole matrix')
    if not np.allclose(P[:, 3], 0):
        raise ValueError('Stereo projection translation requires a reviewed frame convention')
    return dict(width=int(width), height=int(height), K=K.ravel().tolist(),
                status='calibrated', allow_approximate=False, image_rectified=True)


def external_rectified_camera(path):
    """Accept ROS rectified P, never silently reinterpret Autoware raw K as P."""
    import yaml
    path = Path(path).expanduser().resolve()
    text = path.read_text()
    if text.lstrip().startswith('%YAML:1.0'):
        raise ValueError('Autoware CameraMat contains raw intrinsics, not a rectified projection. '
                         'Use recorded CameraInfo.P or a ROS calibration YAML with projection_matrix.')
    raw = yaml.safe_load(text)
    if not isinstance(raw, dict) or 'projection_matrix' not in raw:
        raise ValueError('External rectified calibration requires projection_matrix')
    camera = _projection_camera(raw['image_width'], raw['image_height'], raw['projection_matrix']['data'])
    camera['calibration_source'] = str(path)
    return camera


def restamp_sensor_cdr(serialized, timestamp):
    """Restamp a CDR1 sensor message whose first member is std_msgs/Header.

    Image, PointCloud2 and Imu all have this layout. Preserve every byte after
    the Time fields, and reject other encodings rather than guessing a layout.
    This avoids deserializing and reserializing multi-megabyte image payloads.
    """
    if len(serialized) < 12 or serialized[:2] not in (b'\x00\x00', b'\x00\x01'):
        raise ValueError('Expected CDR1 sensor message with a leading Header')
    endian = '<' if serialized[1] == 1 else '>'
    seconds, nanoseconds = divmod(int(timestamp), 10**9)
    return serialized[:4] + struct.pack(endian + 'iI', seconds, nanoseconds) + serialized[12:]


class Bag:
    def __init__(self, path, timestamp_policy='receipt'):
        if timestamp_policy not in ('receipt', 'sensor_header', 'auto'):
            raise ValueError('timestamp_policy must be receipt, sensor_header or auto')
        path = Path(path).resolve()
        if path.is_dir():
            files = sorted(p for p in path.glob('*.db3') if p.stat().st_size)
            if len(files) != 1:
                raise ValueError('Expected one nonempty .db3 per supplied bag directory')
            path = files[0]
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f'Rosbag is missing or empty, possibly an incomplete download: {path}')
        self.path = path
        self.db = sqlite3.connect(path.as_uri() + '?mode=ro', uri=True, check_same_thread=False)
        self.topics = {name: (tid, get_message(typ), typ) for tid, name, typ in
                       self.db.execute('SELECT id,name,type FROM topics')}
        self.index = {}
        for name, (tid, _, _) in self.topics.items():
            self.index[name] = np.array(self.db.execute(
                'SELECT id,timestamp FROM messages WHERE topic_id=? ORDER BY timestamp,id',
                (tid,)).fetchall(), dtype=np.int64).reshape(-1, 2)
        self.receipt_index = {name: entries.copy() for name, entries in self.index.items()}
        self.header_index = {}
        self._selected_times = {}
        self.dataset_profile = ('recorded_camera_info_with_ego_motion' if '/sd_current_twist' in self.topics
                                else 'recorded_camera_info' if CAMERA_INFO in self.topics
                                else 'legacy_without_camera_info')
        self.timestamp_policy = 'receipt'
        self.timestamp_notes = []
        if timestamp_policy != 'receipt':
            try:
                self._select_clock(timestamp_policy)
            except Exception:
                self.db.close()
                raise
        selected = [int(value) for entries in self.index.values() for value in entries[:, 1]]
        if not selected:
            raise ValueError('Rosbag contains no messages')
        self.start, self.end = min(selected), max(selected)

    def _select_clock(self, requested):
        usable, reasons = True, []
        for name, (tid, _, typ) in self.topics.items():
            if not (typ.startswith('sensor_msgs/msg/') or typ == 'geometry_msgs/msg/TwistStamped'):
                continue
            rows = self.db.execute('SELECT id,timestamp,substr(data,1,12) FROM messages WHERE topic_id=?', (tid,)).fetchall()
            stamps = []
            for row_id, receipt, prefix in rows:
                try:
                    stamp = header_time_cdr(prefix)
                    if stamp < 10**18 or abs(stamp - receipt) > 5 * 10**9:
                        raise ValueError('Header and receipt do not share a nearby Unix time domain')
                except ValueError as error:
                    usable = False
                    reasons.append(f'{name}: {error}')
                    break
                stamps.append((row_id, stamp))
            self.header_index[name] = np.asarray(sorted(stamps, key=lambda row: (row[1], row[0])), dtype=np.int64).reshape(-1, 2)
        if requested == 'auto' and CAMERA_INFO not in self.topics:
            usable = False
            reasons.append('Legacy recording has no CameraInfo; retain its documented receipt clock')
        for name in (CAMERA, LIDAR, RADAR):
            if name not in self.header_index or len(self.header_index[name]) != len(self.receipt_index.get(name, [])):
                usable = False
                reasons.append(f'No complete compatible Header clock for {name}')
        if not usable:
            if requested == 'sensor_header':
                raise ValueError('Cannot use sensor_header timestamps: ' + '; '.join(reasons[:4]))
            self.timestamp_notes = reasons[:4]
            return
        self.timestamp_policy = 'sensor_header'
        self.index.update(self.header_index)
        self._selected_times = {int(row_id): int(stamp) for entries in self.header_index.values() for row_id, stamp in entries}
        self.timestamp_notes = ['Compatible recorded Unix Header clocks selected; clock synchronization accuracy is not independently verified.']

    def recorded_camera(self):
        """Choose the latest usable CameraInfo.P matching the rectified image."""
        entries = self.index.get(CAMERA_INFO, [])
        if not len(entries) or CAMERA not in self.index or not len(self.index[CAMERA]):
            return None
        _, image = self.read(CAMERA, 0)
        errors = []
        for index in reversed(range(len(entries))):
            timestamp, info = self.read(CAMERA_INFO, index)
            try:
                if (info.width, info.height) != (image.width, image.height):
                    raise ValueError('CameraInfo dimensions differ from image_rectified')
                if info.header.frame_id != image.header.frame_id:
                    raise ValueError('CameraInfo frame differs from image_rectified')
                if info.binning_x not in (0, 1) or info.binning_y not in (0, 1):
                    raise ValueError('Binned camera calibration requires explicit projection review')
                if info.roi.x_offset or info.roi.y_offset or info.roi.width not in (0, image.width) or info.roi.height not in (0, image.height):
                    raise ValueError('Cropped camera calibration requires explicit projection review')
                camera = _projection_camera(info.width, info.height, info.p)
            except ValueError as error:
                errors.append(str(error))
                continue
            rotation = np.asarray(info.r, dtype=float).reshape(3, 3)
            notes = ['Use recorded P on the already rectified image; raw distortion coefficients are not applied again.']
            if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(rotation), 1):
                notes.append('CameraInfo.R is not a valid rotation (the supplied recordings contain zeros); it is not used to project an already rectified image.')
            if errors:
                notes.append(f'Skipped {len(errors)} later unusable CameraInfo messages.')
            camera.update(calibration_source=CAMERA_INFO + '.P', calibration_timestamp_ns=timestamp,
                          calibration_frame=info.header.frame_id, calibration_notes=notes,
                          raw_camera_K=np.asarray(info.k, dtype=float).tolist(),
                          raw_distortion=np.asarray(info.d, dtype=float).tolist())
            return camera
        raise ValueError('No usable recorded rectified projection: ' + '; '.join(errors[:3]))

    def configure_camera(self, config):
        """Opt in to recorded rectified calibration without mutating a base config."""
        result = copy.deepcopy(config)
        camera = result['camera']
        if not camera.get('use_bag_camera_info', False) and not camera.get('calibration_file'):
            return result
        recorded = self.recorded_camera()
        if recorded is not None:
            camera.update(recorded)
        elif camera.get('calibration_file'):
            calibrated = external_rectified_camera(camera['calibration_file'])
            _, image = self.read(CAMERA, 0)
            if (calibrated['width'], calibrated['height']) != (image.width, image.height):
                raise ValueError('External calibration dimensions differ from image_rectified')
            camera.update(calibrated)
        elif camera.get('require_bag_camera_info', False):
            raise ValueError('This configuration requires recorded CameraInfo.P')
        else:
            camera['calibration_notes'] = ['No recorded CameraInfo; retain the explicitly allowed base camera calibration.']
        return result

    def close(self):
        self.db.close()

    def read(self, name, index):
        row_id, timestamp = self.index[name][index]
        raw = self.db.execute('SELECT data FROM messages WHERE id=?', (int(row_id),)).fetchone()[0]
        return int(timestamp), deserialize_message(raw, self.topics[name][1])

    def nearest(self, name, timestamp, tolerance_ns=100_000_000):
        entries = self.index.get(name)
        if entries is None or not len(entries):
            return None
        i = int(np.searchsorted(entries[:, 1], timestamp))
        choices = [j for j in (i - 1, i) if 0 <= j < len(entries)]
        best = min(choices, key=lambda j: abs(int(entries[j, 1]) - timestamp))
        if abs(int(entries[best, 1]) - timestamp) > tolerance_ns:
            return None
        return self.read(name, best)

    def static_transforms(self):
        transforms = {}
        for i in range(len(self.index.get('/tf_static', []))):
            for t in self.read('/tf_static', i)[1].transforms:
                transforms[t.child_frame_id] = t
        return list(transforms.values())

    def lidar_from(self, child):
        for t in self.static_transforms():
            if t.header.frame_id == 'velodyne' and t.child_frame_id == child:
                p, q = t.transform.translation, t.transform.rotation
                return transform_matrix([p.x, p.y, p.z], [q.x, q.y, q.z, q.w])
        raise ValueError(f'Missing velodyne -> {child} calibration in bag')

    def messages(self):
        for name, timestamp, raw in self.serialized_messages():
            yield name, timestamp, deserialize_message(raw, self.topics[name][1])

    def serialized_messages(self):
        by_id = {v[0]: name for name, v in self.topics.items()}
        if self.timestamp_policy == 'sensor_header':
            rows = self.db.execute('SELECT id,topic_id,timestamp FROM messages').fetchall()
            rows.sort(key=lambda row: (self._selected_times.get(row[0], row[2]), row[0]))
            for row_id, tid, receipt in rows:
                raw = self.db.execute('SELECT data FROM messages WHERE id=?', (row_id,)).fetchone()[0]
                yield by_id[tid], self._selected_times.get(row_id, receipt), raw
            return
        for tid, timestamp, raw in self.db.execute(
                'SELECT topic_id,timestamp,data FROM messages ORDER BY timestamp,id'):
            yield by_id[tid], timestamp, raw
