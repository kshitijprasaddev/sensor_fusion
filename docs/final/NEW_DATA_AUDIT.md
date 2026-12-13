# New recordings and camera calibration

Two additional recordings were inspected directly from their SQLite databases. The source files and their metadata were left unchanged.

| Source in Downloads | Rectified images | LiDAR clouds | Radar clouds | CameraInfo | Receipt duration |
| --- | ---: | ---: | ---: | ---: | ---: |
| `studentProject_0.db3` | 393 | 395 | 788 | 395 | 39.490 s |
| `studentProject3_0(1).db3` | 259 | 260 | 521 | 260 | 26.045 s |

The first recording also contains 3,949 IMU messages, 7,899 GPS messages and 7,899 twist messages. The second contains 2,605 IMU messages. Both contain three static TF messages. The older `studentProject1/studentProject/` and `studentProject1/studentProject1/` recordings remain separate datasets.

The separate `studentProject3_0.db3` file is empty. `metadata.yaml` names that empty file, although the complete recording is `studentProject3_0(1).db3`. Use the complete `.db3` directly. `metadata 1.yaml` belongs to the new `studentProject_0.db3` recording. The two supplied camera calibration YAML files are duplicates.

## The camera matrix comes from the recording

Both new recordings contain `/blackfly_s/cam0/camera_info`. Its image size is 1920 by 1200, and its `cam0` frame matches `/blackfly_s/cam0/image_rectified`. All recorded projection matrices within each bag are identical:

```text
P = [880.50024628,   0,          926.39074141, 0,
       0,          878.72560882, 578.76132392, 0,
       0,            0,            1,          0]
```

The raw `K` in CameraInfo matches the supplied Autoware `CameraMat`. In these recordings, it also matches the first three columns of `P`. The pipeline uses recorded `P` because the image topic is already rectified. It does not apply the raw distortion coefficients a second time.

CameraInfo `R` contains zeros rather than a valid rotation. The audit reports that publisher omission. The projection uses `P` directly on the rectified image, so it does not multiply points by the invalid `R`. This metadata compatibility check does not establish reprojection accuracy. The YAML's `Reprojection Error: 0.0` is not treated as an independent accuracy measurement.

The YAML's identity extrinsic is ignored. The new bags contain their own `velodyne -> cam0` transform, with translation `[0.692, 0, -0.18]` and quaternion `[-0.53433027, 0.54335690, -0.46407346, 0.45154209]`. This differs from the older recordings. Each bag supplies its own camera and radar transforms.

## Header time avoids transport delay in the new recordings

The new camera, LiDAR and radar headers use compatible Unix timestamps. Their recording delays differ: the new `studentProject_0.db3` has median camera delay 92.9 ms, LiDAR delay 147.6 ms and radar delay 0.1 ms. Pairing by receipt time therefore selects different capture headers.

| Recording | Sensor | Header mismatch p95 when pairing by receipt | Header mismatch p95 when pairing by Header |
| --- | --- | ---: | ---: |
| New studentProject | LiDAR | 96.96 ms | 7.81 ms |
| New studentProject | Radar | 109.93 ms | 12.19 ms |
| studentProject3 | LiDAR | 39.70 ms | 39.70 ms |
| studentProject3 | Radar | 116.10 ms | 16.64 ms |

The rule-based profile requests `timestamp_policy: auto`. The new bags resolve to `sensor_header`; the older bags keep `receipt` because their sensor clocks are incompatible and they have no CameraInfo. Offline pairing and online replay use the same resolved policy. The original message payloads and source files remain unchanged. Compatible timestamps alone do not prove hardware clock synchronization.

LiDAR still has 128 by 512 points, but the new point stride is 48 bytes and intensity starts at byte 16. The field-aware reader handles this layout. Radar retains its 29-byte point layout, including signed RCS. Fixed byte offsets from the older LiDAR recording are not reused.

Intensity normalization remains a domain shift concern. Among valid XYZ/intensity points in the first new studentProject cloud, intensity has median 218, p95 927.85 and maximum 1917. In the first studentProject3 cloud, those values are 238, 915 and 1918. The inherited detector adapter divides intensity by 255 and clips to `[0, 1]`, so 43.8% and 47.4% of these valid first-cloud points saturate. A separate recorded `reflectivity` field lies within 1 to 255 for those valid points. That does not justify silently substituting reflectivity or choosing a new scale. The field and scale need a sensor encoding decision and independent detection checks. These percentages describe the first cloud of each recording, not an average over the full dataset.

GPS and twist are available only in the new studentProject recording. Their frames are `peakcan_gps_link` and `base_link`, while the supplied TF tree has no transform connecting those frames to `velodyne`. Their presence does not establish a global pose or validated ego-motion compensation.

## Reproduce the inspection

From a host terminal with ROS available:

```bash
cd ~/sensor_fusion
source /opt/ros/jazzy/setup.bash
python3 scripts/inspect_recording.py \
  "$HOME/Downloads/studentProject_0.db3" \
  --camera-yaml "$HOME/Downloads/camera_front_center_autoware_camera_calibration.yaml" \
  --output docs/validation/new_recordings/studentProject_new.json \
  --panel docs/final/media/bag1-inputs.jpg \
  --label "New studentProject recording"

python3 scripts/inspect_recording.py \
  "$HOME/Downloads/studentProject3_0(1).db3" \
  --camera-yaml "$HOME/Downloads/camera_front_center_autoware_camera_calibration.yaml" \
  --output docs/validation/new_recordings/studentProject3.json \
  --panel docs/final/media/bag3-inputs.jpg \
  --label "New studentProject3 recording"
```

The same inspection works in the project ROS container when those paths are mounted. The JPEG panels show actual camera images, sampled LiDAR returns and transformed radar returns at frame 100. [The short video](media/new-inputs.mp4) shows the first 100 camera frames from both recordings at 10 fps. These assets contain sensor inputs only, with no model predictions or accuracy claim.

The complete numerical audits are [new studentProject](../validation/new_recordings/studentProject_new.json) and [studentProject3](../validation/new_recordings/studentProject3.json). Tests cover clock selection, stable replay order, calibration precedence, invalid calibration handling and empty download rejection.
