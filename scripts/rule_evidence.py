"""Render direct inputs and processor outputs from the same bag frames."""

import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from group8_fusion.geometry import oriented_corners, transform_points

BG = (24, 21, 17)
INK = (240, 242, 242)
MUTED = (167, 174, 178)
CAMERA = (76, 222, 129)
LIDAR = (245, 206, 75)
RADAR = (64, 158, 255)
BODY = (640, 396)
STAGES = {
    'camera': ('Rectified camera image', 'YOLO detections'),
    'lidar': ('Recorded LiDAR points', 'VoxelNeXt boxes after proposal checks'),
    'lidar-gates': ('VoxelNeXt boxes before checks', 'Boxes retained for fusion'),
    'radar': ('Recorded radar returns, aligned to LiDAR', 'Retained radar points and matched support'),
    'matching': ('YOLO boxes', 'Accepted LiDAR projections and IoU scores'),
    'tracking': ('3D observations', 'Kalman tracks in the LiDAR frame'),
    'final': ('Camera and matched projections', '3D tracks and radar support'),
}


def label(image, value, position, color=INK, scale=0.56):
    cv2.putText(image, value, position, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def place_label(image, value, anchor, color, occupied, scale=.48):
    (width, height), baseline = cv2.getTextSize(value, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    width += 8
    height += baseline + 6
    x, y = anchor
    if not (0 <= x < image.shape[1] and 0 <= y < image.shape[0]):
        return
    for dx, dy in ((5, -height), (5, 5), (5, height + 5), (-width, -height), (5, -2 * height)):
        left = int(np.clip(x + dx, 0, image.shape[1] - width))
        top = int(np.clip(y + dy, 0, image.shape[0] - height))
        right, bottom = left + width, top + height
        if any(left < r and right > l and top < b and bottom > t for l, t, r, b in occupied):
            continue
        cv2.rectangle(image, (left, top), (right, bottom), BG, -1)
        label(image, value, (left + 4, bottom - baseline - 3), color, scale)
        occupied.append((left, top, right, bottom))
        return


def camera_view(image, boxes=(), matches=(), masks=()):
    view = cv2.resize(image, BODY, interpolation=cv2.INTER_AREA)
    scale = np.tile(np.array(BODY) / image.shape[1::-1], 2)
    for mask in masks:
        layer = cv2.resize(mask['mask'].astype(np.uint8), BODY, interpolation=cv2.INTER_NEAREST).astype(bool)
        view[layer] = (.55 * view[layer] + .45 * np.asarray(CAMERA)).astype(np.uint8)
    captions = []
    for entry in boxes:
        x1, y1, x2, y2 = (np.asarray(entry['xyxy']) * scale).astype(int)
        cv2.rectangle(view, (x1, y1), (x2, y2), CAMERA, 2)
        caption = f"{entry['label']} {entry['confidence']:.2f}"
        captions.append((caption, (max(x1, 0), max(y1, 0)), CAMERA))
    for entry in matches:
        x1, y1, x2, y2 = (np.asarray(entry['projected_xyxy']) * scale).astype(int)
        cv2.rectangle(view, (x1, y1), (x2, y2), LIDAR, 2)
        captions.append((f"IoU {entry['iou']:.2f}", (max(x1, 0), min(y2, BODY[1] - 1)), LIDAR))
    occupied = []
    for caption, anchor, color in captions:
        place_label(view, caption, anchor, color, occupied)
    return view


def pixels(xyz):
    xyz = np.asarray(xyz)
    return np.rint(np.c_[320 - xyz[:, 1] * 6, 354 - xyz[:, 0] * 6]).astype(np.int32)


def scatter(view, xyz, color, radius=0):
    xyz = np.asarray(xyz)
    xyz = xyz[np.isfinite(xyz).all(axis=1)]
    points = pixels(xyz)
    good = (points[:, 0] >= 0) & (points[:, 0] < BODY[0]) & (points[:, 1] >= 0) & (points[:, 1] < BODY[1])
    points = points[good]
    if radius:
        for point in points:
            cv2.circle(view, tuple(point), radius, color, -1, cv2.LINE_AA)
    else:
        view[points[:, 1], points[:, 0]] = color


def top_view(points, radar=(), supported=()):
    view = np.full((BODY[1], BODY[0], 3), BG, dtype=np.uint8)
    for metres in range(0, 60, 10):
        y = 354 - metres * 6
        cv2.line(view, (0, y), (BODY[0], y), (45, 43, 41), 1)
        label(view, f'{metres} m', (9, y - 5), MUTED, .42)
    cv2.line(view, (320, 0), (320, 395), (45, 43, 41), 1)
    scatter(view, np.asarray(points)[:, :3], (94, 92, 83))
    if len(radar):
        scatter(view, radar, RADAR, 2)
    if len(supported):
        scatter(view, supported, CAMERA, 3)
    cv2.circle(view, (320, 354), 4, INK, -1)
    label(view, 'Rig', (329, 369), MUTED, .47)
    label(view, 'Forward +X', (330, 23), MUTED, .44)
    return view


def draw_box(view, box, color, motion=None, width=2):
    center = np.asarray(box[:3])
    corners = oriented_corners(center, box[3:6], box[6])
    outline = pixels(corners[[0, 2, 6, 4]])
    cv2.polylines(view, [outline], True, color, width, cv2.LINE_AA)
    x, y = pixels(center.reshape(1, 3))[0]
    if motion is not None and np.linalg.norm(motion[:2]) >= .75:
        end = pixels(np.stack((center, center + np.clip(motion, -6, 6))))[1]
        cv2.arrowedLine(view, (x, y), tuple(end), color, 2, cv2.LINE_AA, tipLength=.22)
    return x, y


def card(left, right, titles, frame):
    image = np.full((468, 1312, 3), BG, dtype=np.uint8)
    label(image, titles[0], (12, 30))
    label(image, titles[1], (660, 30))
    image[44:440, 12:652] = left
    image[44:440, 660:1300] = right
    label(image, f'ROS bag frame {frame + 1}', (12, 459), MUTED, .44)
    return image


class EvidenceWriter:
    def __init__(self, path, start, count, step, camera_masks=False):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        if any(self.path.iterdir()):
            raise FileExistsError(f'Provide a new evidence directory: {self.path}')
        self.start = start
        self.count = count
        self.fps = 10 / step
        self.camera_masks = camera_masks
        self.writers = {}
        self.still_score = -1
        self.records = []

    def add(self, frame, image, lidar, radar, lidar_from_radar, result):
        if frame < self.start or len(self.records) >= self.count:
            return
        raw_camera = camera_view(image)
        yolo = camera_view(image, result['boxes'])
        camera_matches = result['camera_matches']
        matched = camera_view(image, result['boxes'], camera_matches)
        raw_lidar = top_view(lidar)
        lidar_boxes = raw_lidar.copy()
        lidar_captions = []
        for detection in result['detector_objects']:
            anchor = draw_box(lidar_boxes, detection['box'], LIDAR)
            lidar_captions.append((detection['label'], anchor, LIDAR))
        lidar_before = lidar_boxes.copy()
        before_captions = lidar_captions.copy()
        for detection in result.get('rejected_lidar_proposals', []):
            box = np.asarray(detection['box'])
            if np.isfinite(box[:7]).all() and (box[3:6] > 0).all():
                anchor = draw_box(lidar_before, box, RADAR, width=1)
                before_captions.append((detection['label'], anchor, RADAR))
        for target, captions in ((lidar_boxes, lidar_captions), (lidar_before, before_captions)):
            occupied = []
            for caption, anchor, color in captions:
                place_label(target, caption, anchor, color, occupied)
        aligned_radar = [] if radar is None else transform_points(radar[:, :3], lidar_from_radar)
        raw_radar = top_view(lidar, aligned_radar)
        radar_points = result['radar_points']
        supported = sorted({int(index) for item in result['radar_associations'] for index in item['point_indices']})
        radar_view = top_view(lidar, radar_points, radar_points[supported])
        tracked = radar_view.copy()
        captions = []
        for track in sorted(result['tracks'], key=lambda t: 'camera' in t.object.sources):
            obj = track.object
            matched_camera = 'camera' in obj.sources
            color = CAMERA if matched_camera else MUTED
            anchor = draw_box(tracked, np.r_[obj.center, obj.size, obj.yaw], color,
                              track.state_3d[3:] if matched_camera else None, 2 if matched_camera else 1)
            if matched_camera:
                captions.append((f'{obj.label} #{track.id}', anchor, color))
        occupied = []
        for caption, anchor, color in captions:
            place_label(tracked, caption, anchor, color, occupied)
        panels = {
            'camera': (raw_camera, yolo), 'lidar': (raw_lidar, lidar_boxes),
            'lidar-gates': (lidar_before, lidar_boxes),
            'radar': (raw_radar, radar_view), 'matching': (yolo, matched),
            'tracking': (lidar_boxes, tracked), 'final': (matched, tracked),
        }
        if self.camera_masks:
            panels['sam'] = (yolo, camera_view(image, masks=result.get('visual_tracks', ())))
        record = {
            'frame': frame + 1,
            'raw_lidar_points': len(lidar), 'raw_radar_points': 0 if radar is None else len(radar),
            'camera_detections': result['boxes'], 'camera_lidar_matches': camera_matches,
            'retained_radar_tokens': len(result['radar_tokens']), 'radar_support': result['radar_associations'],
        }
        score = 2 * len(camera_matches) + len(supported)
        for name, pair in panels.items():
            titles = STAGES.get(name, ('YOLO box prompts', 'Optional SAM 2 masks'))
            view = card(*pair, titles, frame)
            if name not in self.writers:
                writer = cv2.VideoWriter(str(self.path / f'.{name}.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), self.fps, view.shape[1::-1])
                if not writer.isOpened():
                    raise RuntimeError(f'Unable to open the {name} video writer')
                self.writers[name] = writer
                cv2.imwrite(str(self.path / f'{name}-input.jpg'), pair[0])
            self.writers[name].write(view)
            if score > self.still_score:
                cv2.imwrite(str(self.path / f'{name}.jpg'), view, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if score > self.still_score:
            self.still_score = score
            self.still_frame = frame + 1
        self.records.append(record)

    def close(self):
        if not self.records:
            raise RuntimeError('No frames fell within the requested evidence range')
        for writer in self.writers.values():
            writer.release()
        for name in self.writers:
            source = self.path / f'.{name}.mp4'
            subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin', '-y', '-i', str(source),
                            '-c:v', 'libx264', '-threads', '2', '-preset', 'fast', '-crf', '25', '-pix_fmt', 'yuv420p',
                            '-movflags', '+faststart', str(self.path / f'{name}.mp4')], check=True)
            source.unlink()
        (self.path / 'stages.json').write_text(json.dumps({
            'still_frame': self.still_frame, 'fps': self.fps, 'frames': self.records,
        }, indent=2, default=lambda item: item.tolist()) + '\n')
