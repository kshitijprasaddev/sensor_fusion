# Rule-based fusion and tracking, step by step

[Presentation script](PRESENTATION_GUIDE.md#two-minute-script) · [Four recorded demos](PRESENTATION_GUIDE.md#recordings-and-results) · [Configuration](../../src/group8_fusion/config/fusion_rule_based.yaml)

The `rule-demo` command runs **object-level fusion**. It starts with pretrained camera and LiDAR detections, associates them using geometric rules, and attaches radar evidence. The 3D tracker then connects the current LiDAR observations to earlier tracks. Hungarian assignment is used once for sensor matching and again for tracking. The Kalman filter predicts and updates each track between measurements. The demo uses published detector weights with no training on the project bags. SAM is off, and the learned QueryFusion v2 and GRU belong to the earlier experiment.

## 1. Replay, time alignment and calibration

- **Input.** Timestamped ROS messages for the rectified camera, LiDAR cloud, radar detections and static transforms. The camera frame is the reference time for one processing step.
- **Clock rule.** December Bag 1 and Bag 3 have compatible sensor header timestamps and recorded CameraInfo. April A and B use bag receipt timestamps. The automatic clock check requires compatible Unix-style sensor timestamps near receipt time, complete headers for camera, LiDAR and radar, and CameraInfo for automatic header selection.
- **Pairing rule.** Select the closest LiDAR scan and radar message independently, within **100 ms** of the camera timestamp. Skip the camera frame if there is no eligible LiDAR scan. Continue without radar support if there is no eligible radar message. Live replay gives LiDAR up to **0.5 s of wall time** to catch up to the image timestamp and buffers at most **four pending images**. Queue drops are reported in `/fusion/metrics`.
- **Calibration rule.** For December, use the projection matrix from the recorded CameraInfo for the already rectified **1920 × 1200** image. For April, use the approximate intrinsics in the config. In all four runs, use static transforms recorded in each bag to move points between sensors. The 3D output uses `velodyne`, the moving rig frame.

**Output.** One frame of synchronized inputs and the geometry needed to project between sensors. All 1,049 camera frames were processed offline. A processed frame can still lack a particular object or sensor match. [Bag and clock code](../../src/group8_fusion/group8_fusion/bag.py#L110) · [Live pairing code](../../src/group8_fusion/group8_fusion/ros_node.py#L117)

## 2. Camera detection and optional SAM

YOLO11n takes the camera image with inference size **640** and returns 2D pixel rectangles, class names and confidence scores. The camera cutoff is **0.65**. A box can appear in the camera panel with its score even when it has no compatible 3D LiDAR proposal. The camera rectangle supplies image position and class. LiDAR supplies the distance and 3D geometry.

SAM is an optional display step. In that mode, eligible YOLO boxes prompt masks for cars, trucks, buses, people, motorcycles and bicycles. SAM does not supply the 3D position, match cost or track ID. The four published demos run with masks off. The April B car illustrates the cutoff. Its diagnostic YOLO scores of **0.639** and **0.642** on frames 47 and 48 fall below the demo threshold while the LiDAR car track continues. [Camera inference code](../../src/group8_fusion/group8_fusion/processor.py#L28) · [Camera clip](media/camera.mp4) · [Optional SAM clip](media/sam.mp4)

## 3. LiDAR detection and proposal checks

VoxelNeXt reads one LiDAR sweep with XYZ and return intensity. The code discards non-finite points and uses the detection volume **−54 to 54 m in X and Y** and **−5 to 3 m in Z**, excluding the upper bounds. It divides measured intensity by **255** and clips it to `[0, 1]`. High intensities in the new bags can saturate under this normalization, which is an input limitation to investigate. The detector starts with a **0.25** score floor and produces oriented 3D boxes.

A proposal then passes the following checks, in order:

1. Its centre, dimensions and yaw must be finite. All three dimensions must be positive.
2. Its class must be in the table below.
3. Its detector score must meet the class minimum.
4. Its length, width and height must each fall within the class bounds.
5. It must contain at least **three recorded points inside the oriented box**, counting from **0.20 m above its bottom**. This reduces the chance that the ground alone supports a box.

| Class | Min. score | Min. length × width × height (m) | Max. length × width × height (m) |
| --- | ---: | --- | --- |
| Car | 0.30 | 2.4 × 1.2 × 1.0 | 6.8 × 2.8 × 3.0 |
| Truck | 0.40 | 3.2 × 1.5 × 1.3 | 16.5 × 3.5 × 5.0 |
| Bus | 0.45 | 5.0 × 1.8 × 1.8 | 18.5 × 3.6 × 5.0 |
| Pedestrian | 0.30 | 0.2 × 0.2 × 0.7 | 1.5 × 1.5 × 2.6 |
| Bicycle | 0.30 | 0.6 × 0.2 × 0.4 | 2.8 × 1.4 × 2.4 |
| Motorcycle | 0.30 | 0.8 × 0.25 × 0.5 | 3.4 × 1.8 × 2.5 |

**Output.** A list of viable 3D observations. The checks discard entire proposals and record the first rejection reason. A plausible detection can still be lost near the cutoff. In December Bag 1 frame 180, the pedestrian scored **0.295**, so the **0.30** class check rejected the proposal even though the camera still saw the person. [Proposal check code](../../src/group8_fusion/group8_fusion/quality.py#L6) · [Before and after clip](media/lidar-gates.mp4)

## 4. Camera and LiDAR matching

1. Transform each surviving LiDAR box's **eight corners** to the optical camera frame and project them to pixels. Every corner must be deeper than **0.10 m**. The rectangle around the projected corners is clipped to the image. An empty projection is ineligible for matching.
2. Compare eligible rectangles only with YOLO boxes of the **same class**. The rules treat LiDAR `pedestrian` and camera `person` as the same class.
3. Compute **IoU = area of intersection ÷ area of union**. Require **IoU ≥ 0.10**. A valid pair costs `1 − IoU`, so better overlap costs less.
4. Use **Hungarian assignment** to minimize the combined cost across the frame. Each LiDAR proposal and each camera detection can appear in at most one pair. Each LiDAR proposal can also choose its own unmatched option. A weak, incompatible or out-of-view box can continue as a LiDAR-only observation.

December Bag 1 frame **179** is the worked example. The car's image box has YOLO score **0.926** and the accepted projected LiDAR box overlaps it at **0.592 IoU**. The pedestrian pair has **0.628 IoU**. A second YOLO pedestrian stays unmatched. [Association code](../../src/group8_fusion/group8_fusion/rule_based.py#L38) · [Exact measurements](../validation/final_rule_based.json)

## 5. Radar tokens and support

Use the radar detections already stored in the ROS bag. Discard invalid XYZ points and transform valid ones into `velodyne`. Keep **1–65 m radar range**, **at most 30 m absolute lateral distance** and **at most 5 m absolute height** in the LiDAR frame. Each return keeps eight features. These are LiDAR-frame XYZ and radar radial velocity, reflection strength, range, azimuth and elevation. Missing velocity or reflection strength gets a validity flag and a zero placeholder.

In the full demo, a radar point can support a **camera–LiDAR match** if it is within **2.5 m horizontally** and **2.0 m vertically** of its LiDAR centre. The nearest eligible centre wins per point. Multiple points can support one object, and each point has at most one owner. The track reports the median of the valid radial velocities for the associated points. Its 3D position and motion estimate come from the LiDAR measurement history. The frame 179 car has six supporting returns. [Radar processing and distance rules](../../src/group8_fusion/group8_fusion/rule_based.py#L88) · [Radar clip](media/radar.mp4)

## 6. Track creation, association and Kalman update

**Predict.** Each track keeps `[x, y, z, vx, vy, vz]` and a covariance that describes uncertainty. It advances position by `velocity × elapsed time` and initially keeps its velocity constant. It increases uncertainty using an acceleration standard deviation of **3.0 m/s²**. The assumed position measurement standard deviations are **0.5 m, 0.5 m and 0.7 m** for X, Y and Z.

**Gate candidates.** Compare each prediction to the current LiDAR observations with four checks:

| Rule | Requirement |
| --- | --- |
| Class | Same canonical class |
| Distance | New centre is within **3.0 m** of the predicted centre in 3D |
| Uncertainty | Squared Mahalanobis distance is at most **11.345**. This measures the centre difference relative to prediction and measurement uncertainty. |
| Size | The largest absolute log ratio of new to old dimensions is at most **1.0**. Each dimension can change by a factor of about **2.72** in either direction at most. |

**Assign.** A second Hungarian assignment chooses unique track-to-observation pairs. Lower cost means a better fit. The cost combines squared Mahalanobis distance divided by **11.345**, **0.10 ×** the size difference, and **0.15 ×** the cosine distance between pretrained LiDAR descriptors when both are available. An unmatched option costs **1.4**. This stage uses 3D position, size, class and optional LiDAR descriptors. Image IoU belongs to the earlier sensor-matching stage.

**Update.** The Kalman filter corrects position and velocity using the matched LiDAR centre and the predicted uncertainty. The latest assigned LiDAR observation supplies box dimensions and yaw. Report velocity relative to the rig. The filter estimates XYZ velocity over successive measurements independently of radar's reported radial velocity.

**Manage IDs.** An unmatched observation initializes a tentative track with a new ID and zero velocity. **Two measurement hits** confirm the track, and a confirmed track stays in memory for up to **0.7 s** since its last measurement. The demo publishes only tracks with a current measurement. A short gap can therefore hide the box and still preserve its ID when a compatible measurement returns. After expiry a returning object can get a new ID. Rewinding time or a timestamp gap over **2 s** resets the tracker. [Kalman and assignment code](../../src/group8_fusion/group8_fusion/rule_based.py#L176) · [Tracking clip](media/tracking.mp4) · [Flicker examples](PRESENTATION_GUIDE.md#why-the-boxes-flicker)

## 7. What the demo publishes

| Output | How to read it |
| --- | --- |
| `/fusion/image` | The camera image with YOLO detections and IDs for supported tracks. The RViz image uses the YOLO box overlay. The side-by-side matching video also draws projected rectangles to explain IoU. |
| `/fusion/detector_objects` | LiDAR observations that passed the proposal checks, before they are assigned to tracks. |
| `/fusion/objects` and `/fusion/tracks` | Confirmed 3D tracks. The track data gives the ID, class, position, relative XYZ velocity, uncertainty, source flags and camera visibility. |
| `/fusion/radar_points` and `/fusion/radar_support` | All retained radar points and the subset assigned as support. |
| `/fusion/metrics` | Per-frame camera detections, LiDAR proposals and rejections, radar points, matches, published tracks, time offsets and live queue drops. |

The final clips use green for camera-supported 3D tracks and gray for LiDAR-only tracks. A changed highlight can mean the track lost camera support and kept the same ID. A missing 3D box in these measured-only clips can mean the tracker had no accepted LiDAR measurement at that moment. The four replays show the pipeline running and expose these gaps. Measuring accuracy or ID switches against physical objects requires independent labels. [ROS output code](../../src/group8_fusion/group8_fusion/ros_node.py#L139) · [Four-bag results](../validation/four_bag_replay.json)
