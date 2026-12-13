#!/usr/bin/env python3
"""Inspect topic layouts, recorded calibration and both timestamp domains.

Reads SQLite and ROS messages without rewriting the bag or its metadata.
Run inside the ROS image, or with a sourced host ROS installation.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src' / 'group8_fusion'))
from group8_fusion.bag import Bag, CAMERA, CAMERA_INFO, LIDAR, RADAR, header_time_cdr


def percentiles(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return None
    return dict(zip(('min', 'p50', 'p95', 'max'), np.percentile(values, [0, 50, 95, 100]).tolist()))


def inspect(path, camera_yaml=None):
    bag = Bag(path, timestamp_policy='auto')
    try:
        summary = dict(source_file=str(bag.path), bytes=bag.path.stat().st_size,
                       dataset_profile=bag.dataset_profile, selected_timestamp_policy=bag.timestamp_policy,
                       timestamp_notes=bag.timestamp_notes, topics={}, calibration=bag.recorded_camera(),
                       receipt_duration_s=(max(v[-1, 1] for v in bag.receipt_index.values() if len(v))
                                           - min(v[0, 1] for v in bag.receipt_index.values() if len(v))) / 1e9,
                       selected_clock_duration_s=(bag.end - bag.start) / 1e9)
        clocks = {}
        for name, (tid, _, typ) in bag.topics.items():
            entries = bag.receipt_index[name]
            topic = dict(type=typ, messages=len(entries))
            if len(entries):
                topic['receipt_first_ns'], topic['receipt_last_ns'] = int(entries[0, 1]), int(entries[-1, 1])
                topic['receipt_interval_ms'] = percentiles(np.diff(entries[:, 1]) / 1e6)
                _, first = bag.read(name, 0)
                if hasattr(first, 'header'):
                    topic['frame_id'] = first.header.frame_id
                if hasattr(first, 'width'):
                    topic.update(width=first.width, height=first.height)
                if hasattr(first, 'encoding'):
                    topic.update(encoding=first.encoding, step=first.step)
                if hasattr(first, 'point_step'):
                    topic.update(point_step=first.point_step,
                                 fields=[dict(name=f.name, offset=f.offset, datatype=f.datatype, count=f.count)
                                         for f in first.fields])
                    available_fields = {field.name for field in first.fields}
                    if name == LIDAR and {'x', 'y', 'z', 'intensity'}.issubset(available_fields):
                        from group8_fusion.geometry import cloud_array
                        fields = ('x', 'y', 'z', 'intensity') + (('reflectivity',) if 'reflectivity' in available_fields else ())
                        points = cloud_array(first, fields)
                        valid = points[np.isfinite(points[:, :4]).all(1)]
                        numeric = dict(scope='First recorded cloud only; finite XYZ and intensity, as used by the detector',
                            total_points=len(points), model_valid_points=len(valid),
                            intensity=percentiles(valid[:, 3]),
                            fraction_intensity_above_255=float(np.mean(valid[:, 3] > 255)) if len(valid) else None,
                            normalization_warning='The inherited detector divides recorded intensity by 255 and clips to [0,1]. Above-255 values saturate. This audit does not establish a correct replacement scale or field.')
                        if 'reflectivity' in available_fields:
                            numeric['separate_reflectivity_field'] = percentiles(valid[:, 4])
                        topic['first_cloud_numeric_audit'] = numeric
                if typ.startswith('sensor_msgs/msg/') or typ == 'geometry_msgs/msg/TwistStamped':
                    rows = bag.db.execute('SELECT timestamp,substr(data,1,12) FROM messages WHERE topic_id=? ORDER BY timestamp,id', (tid,)).fetchall()
                    receipt = np.array([row[0] for row in rows], np.int64)
                    header = np.array([header_time_cdr(row[1]) for row in rows], np.int64)
                    clocks[name] = receipt, header
                    topic['receipt_minus_header_ms'] = percentiles((receipt - header) / 1e6)
            summary['topics'][name] = topic
        summary['nearest_frame_comparison'] = {}
        if CAMERA in clocks:
            camera = clocks[CAMERA]
            for name in (LIDAR, RADAR):
                if name not in clocks:
                    continue
                sensor = clocks[name]
                result = {}
                for axis, policy in ((0, 'receipt'), (1, 'sensor_header')):
                    selected = np.abs(sensor[axis][:, None] - camera[axis][None]).argmin(0)
                    result[policy] = dict(
                        selected_clock_absolute_delta_ms=percentiles(np.abs(sensor[axis][selected] - camera[axis]) / 1e6),
                        recorded_header_absolute_delta_ms=percentiles(np.abs(sensor[1][selected] - camera[1]) / 1e6))
                summary['nearest_frame_comparison'][name] = result
        if CAMERA_INFO in bag.index:
            projections = set()
            dimensions = set()
            frames = set()
            for index in range(len(bag.index[CAMERA_INFO])):
                _, info = bag.read(CAMERA_INFO, index)
                projections.add(tuple(float(v) for v in info.p))
                dimensions.add((info.width, info.height))
                frames.add(info.header.frame_id)
            summary['camera_info_consistency'] = dict(unique_projections=len(projections),
                                                     dimensions=sorted(dimensions), frames=sorted(frames))
        summary['static_transforms'] = []
        for transform in bag.static_transforms():
            p, q = transform.transform.translation, transform.transform.rotation
            summary['static_transforms'].append(dict(parent=transform.header.frame_id,
                child=transform.child_frame_id, translation=[p.x, p.y, p.z], quaternion=[q.x, q.y, q.z, q.w]))
        if camera_yaml:
            import cv2
            file = Path(camera_yaml).resolve()
            storage = cv2.FileStorage(str(file), cv2.FILE_STORAGE_READ)
            try:
                matrix = storage.getNode('CameraMat').mat()
                dimensions = storage.getNode('ImageSize')
                width, height = (int(dimensions.at(index).real()) for index in range(2))
                distortion = storage.getNode('DistCoeff').mat().ravel()
            finally:
                storage.release()
            camera = summary['calibration']
            summary['external_autoware_calibration'] = dict(
                file=str(file), sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                width=width, height=height, raw_K=matrix.ravel().tolist(), D=distortion.tolist(),
                matches_recorded_raw_K=bool(camera is not None and np.allclose(matrix.ravel(), camera['raw_camera_K'])),
                matches_recorded_dimensions=bool(camera is not None and (width, height) == (camera['width'], camera['height'])),
                note='Autoware identity extrinsic is not used. Sensor extrinsics come from recorded /tf_static.')
        summary['interpretation'] = 'Timestamp differences and calibration metadata compatibility are measured; detection accuracy and hardware clock synchronization are not established by this audit.'
        return summary
    finally:
        bag.close()


def render_panel(path, output, frame=100, label=None):
    """Export factual sensor inputs with no model detections or synthetic points."""
    import cv2
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from group8_fusion.geometry import image_array, cloud_array, transform_points
    bag = Bag(path, timestamp_policy='auto')
    try:
        if not 0 <= frame < len(bag.index[CAMERA]):
            raise ValueError('Panel frame is outside the camera sequence')
        stamp, image = bag.read(CAMERA, frame)
        lidar, radar = bag.nearest(LIDAR, stamp), bag.nearest(RADAR, stamp)
        if lidar is None or radar is None:
            raise ValueError('Panel requires camera, LiDAR and radar within 100 ms')
        points = cloud_array(lidar[1], ('x', 'y', 'z', 'intensity'))
        points = points[np.isfinite(points).all(1)]
        points = points[(points[:, 0] >= 0) & (points[:, 0] <= 50)
                        & (abs(points[:, 1]) <= 20) & (abs(points[:, 2]) <= 4)][::2]
        raw = cloud_array(radar[1], ('x', 'y', 'z', 'v', 'RCS'))
        xyz = transform_points(raw[:, :3], bag.lidar_from('radar'))
        keep = (np.isfinite(xyz).all(1) & np.isfinite(raw[:, 3]) & (xyz[:, 0] >= 0)
                & (xyz[:, 0] <= 50) & (abs(xyz[:, 1]) <= 20))
        xyz, raw = xyz[keep], raw[keep]
        fig, axes = plt.subplots(1, 3, figsize=(17, 5.6),
            gridspec_kw={'width_ratios': [1.6, 1, 1]}, constrained_layout=True)
        fig.suptitle((label or bag.path.stem) + ' | actual sensor inputs, no model predictions',
                     fontsize=17, fontweight='bold')
        axes[0].imshow(cv2.cvtColor(image_array(image), cv2.COLOR_BGR2RGB))
        axes[0].axis('off')
        axes[0].set_title(f'Recorded rectified camera, frame {frame}', fontsize=12)
        cloud = axes[1].scatter(points[:, 1], points[:, 0], c=points[:, 2], s=.5,
                               cmap='viridis', vmin=-2, vmax=2, rasterized=True)
        axes[1].set_title('LiDAR returns in velodyne frame', fontsize=12)
        fig.colorbar(cloud, ax=axes[1], shrink=.75, label='Recorded point height z [m]')
        plot = axes[2].scatter(xyz[:, 1], xyz[:, 0], c=raw[:, 3], s=9,
            cmap='coolwarm', vmin=-20, vmax=20, edgecolors='#253344', linewidths=.35)
        axes[2].set_title('Radar returns transformed into velodyne', fontsize=12)
        fig.colorbar(plot, ax=axes[2], shrink=.75, label='Recorded v field, sensor convention')
        for axis in axes[1:]:
            axis.set(xlim=(20, -20), ylim=(0, 50), xlabel='Lateral y [m]', ylabel='Forward x [m]')
            axis.grid(alpha=.2)
            axis.set_aspect('equal')
        fig.supxlabel(f'Pairing uses {bag.timestamp_policy} time. '
            f'LiDAR delta {(lidar[0] - stamp) / 1e6:+.2f} ms, '
            f'radar delta {(radar[0] - stamp) / 1e6:+.2f} ms. No inference or accuracy claim.', fontsize=11)
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=150, facecolor='white', pil_kwargs={'quality': 91})
        plt.close(fig)
    finally:
        bag.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bag')
    parser.add_argument('--camera-yaml')
    parser.add_argument('--output')
    parser.add_argument('--panel', help='Optional camera/LiDAR/radar input panel JPEG')
    parser.add_argument('--frame', type=int, default=100)
    parser.add_argument('--label', help='Human-readable panel title')
    args = parser.parse_args()
    result = inspect(args.bag, args.camera_yaml)
    text = json.dumps(result, indent=2, allow_nan=False) + '\n'
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text)
        print(f'Wrote {output}')
    else:
        print(text, end='')
    if args.panel:
        render_panel(args.bag, args.panel, args.frame, args.label)
        print(f'Wrote {args.panel}')


if __name__ == '__main__':
    main()
