# Rule-based sensor fusion

[Detailed pipeline and tracking rules](PIPELINE_RULES.md) · [Presentation guide and four demo commands](PRESENTATION_GUIDE.md) · [Final report (PDF)](report.pdf) · [LaTeX source](main.tex) · [December data and calibration audit](NEW_DATA_AUDIT.md)

The branch uses pretrained object detectors, explicit geometric association and a 3D Kalman filter. The rule path trains no model on the project bags. SAM masks are optional. The previous QueryFusion and GRU profile remains runnable for comparison.

## Follow one frame

| Stage | What goes in | What comes out |
| --- | --- | --- |
| Synchronization and calibration | Rectified images, CameraInfo, LiDAR and radar clouds, and static TF | One camera image and nearby sensor samples on the recorded clock. CameraInfo supplies the rectified projection and TF supplies the extrinsics. |
| Camera | The rectified image | YOLO11n classes, boxes and scores. The camera score cutoff is 0.65. Optional SAM uses YOLO boxes as prompts and displays masks. |
| LiDAR | XYZ and intensity | VoxelNeXt oriented 3D box proposals. Class, score, size and measured point support checks decide which proposals survive. |
| Camera and LiDAR association | YOLO boxes and the image projections of surviving LiDAR boxes | Eligible same-class edges scored by intersection over union. Hungarian assignment selects unique pairs and can leave detections unmatched. |
| Radar | Recorded XYZ, radial velocity and reflection strength | Filtered point tokens in the LiDAR frame. A distance gate attaches nearby tokens to camera–LiDAR matches. |
| Tracking | 3D LiDAR measurements and their available sensor support | Kalman positions, relative velocities and persistent track IDs. LiDAR-only tracks also remain available outside the camera view. |

In **Bag 1 frame 179**, YOLO reported a car at **0.926** confidence. Its box and the projected LiDAR box overlapped at **0.592 IoU**, above the **0.10** cutoff. Six retained radar returns supported that pair. The matcher also accepted one pedestrian pair. A second YOLO pedestrian had no accepted 3D match. Camera and LiDAR assignment happens within one frame. A separate position gate and assignment connect the new 3D observations to existing Kalman tracks across frames. [Exact inputs and matches for frame 179](../validation/final_rule_based.json)

Each radar token stores aligned XYZ, recorded radial velocity, reflection strength, range, azimuth and elevation. The distance rule attaches tokens to a matched object. The Kalman filter estimates XYZ velocity from successive LiDAR positions in the moving rig frame.

## Run the demo

The default data folder is `~/Downloads`. The two complete December databases are `studentProject_0.db3` and `studentProject3_0(1).db3`. The downloaded `studentProject3_0.db3` is empty. Use the complete filename even though the accompanying metadata points to the empty one. The launcher accepts files directly and mounts the directory read-only.

```bash
cd ~/sensor_fusion
# On a fresh machine, run these once to build and prepare the models.
./scripts/run.sh build
./scripts/run.sh prepare --engine
./scripts/run.sh rule-build
./scripts/run.sh ai-prepare

# Start RViz. Stop it with Ctrl+C before starting another instance.
./scripts/run.sh rule-demo
./scripts/run.sh rule-demo 'bag:=/data/studentProject3_0(1).db3'
```

Use `DATA_DIR=/path/to/bags` if the recordings are elsewhere. Docker and the GPU driver must already be running. Use `rate:=0.25` for slower inspection or `loop:=false` for one pass. To see the current ROS metrics in a second terminal:

```bash
docker exec group8-rviz bash -lc 'source /opt/ros/humble/setup.bash && ros2 topic echo --once /fusion/metrics'
```

`/fusion/image` displays camera detections and `/fusion/tracks` publishes IDs, source flags and XYZ state. `/fusion/detector_objects` holds the filtered per-frame 3D proposals. `/fusion/objects` carries the tracked 3D boxes. In RViz, toggle the tracks, motion and proposal displays independently.

## Stage evidence

For the complete processed replay and RViz capture for each of the four recordings, open the [presentation playback table](PRESENTATION_GUIDE.md#recordings-and-results).

| Stage | Screenshot | Recording |
| --- | --- | --- |
| Recorded sensor inputs | [Bag 1](media/bag1-inputs.jpg), [Bag 3](media/bag3-inputs.jpg) | [Two raw camera streams](media/new-inputs.mp4) |
| Camera | [Raw image and YOLO detections](media/camera.jpg) | [Camera clip](media/camera.mp4) |
| LiDAR | [Points and kept boxes](media/lidar.jpg), [Before and after the checks](media/lidar-gates.jpg) | [LiDAR clip](media/lidar.mp4), [Proposal checks](media/lidar-gates.mp4) |
| Radar | [Aligned returns and selected support](media/radar.jpg) | [Radar clip](media/radar.mp4) |
| Matching | [YOLO boxes and LiDAR projections](media/matching.jpg) | [IoU and matching clip](media/matching.mp4) |
| Tracking | [3D observations and Kalman output](media/tracking.jpg) | [Kalman clip](media/tracking.mp4) |
| Optional SAM | [YOLO prompts and masks](media/sam.jpg) | [SAM masks clip](media/sam.mp4) |
| Full fusion | [Matched image and 3D tracks](media/final.jpg) | [Complete Bag 1 processed replay](media/final.mp4) |
| RViz | [RViz window](media/rviz.jpg) | [60-second screen recording](media/rviz.mp4) |

The paired clips use the same ROS bag frame on each side. In the 3D view, muted boxes are LiDAR-only tracks, bright green boxes have a camera match, orange dots are retained radar tokens, and green dots are radar support. In the LiDAR comparison, orange boxes are rejected proposals. The 3D views use the moving `velodyne` frame.

Run a headless replay to save metrics for the whole bag and produce short, aligned clips from the first 120 processed frames. Add `--evidence-start 120` to show another section, or raise `--evidence-frames` to record the full pass. The clips contain input/output panels and the detector, association or track overlays from the actual run.

```bash
./scripts/run.sh rule-evaluate /data/studentProject_0.db3 \
  --output /results/rule-bag1 --evidence --evidence-frames 393
./scripts/run.sh rule-evaluate '/data/studentProject3_0(1).db3' \
  --output /results/rule-bag3 --evidence
```

The `results/` folder contains per-frame metrics, the tracks, the LiDAR detections and the evidence clips. `evidence/stages.json` records the inputs and matches represented in the clips. Use a fresh output directory for each evidence export.

For a screen recording, start `rule-demo`, keep its RViz window visible and run this in another host terminal:

```bash
python3 scripts/record_rviz.py --seconds 45 --output results/rule-rviz.mp4
```

## Optional comparisons

To reproduce the SAM clip, copy the rule profile to `results/rule-sam.yaml` and set `rule_based.camera_masks: true` in the copy. Then run:

```bash
./scripts/run.sh rule-evaluate /data/studentProject_0.db3 \
  --config /results/rule-sam.yaml --output /results/rule-sam \
  --limit 110 --evidence --evidence-start 33 --evidence-frames 70
```

On the rule path, YOLO boxes remain the geometric association input and Kalman supplies track IDs. Follow the [previous release notes](../RELEASE_CANDIDATE.md) to run QueryFusion and GRU together. The two profiles differ in association and tracking, so a replay comparison alone cannot isolate the effect of GRU.

Enabling SAM on the first 110 frames kept the recorded counts identical for YOLO detections, LiDAR proposals, camera matches, radar support and tracks. That checks that the mask display leaves the fusion decision alone. [Replay metrics](../validation/final_rule_based.json)

## Replay results

| December bag | Camera frames processed | Kept LiDAR proposals | Camera–LiDAR observations | With radar support |
| --- | ---: | ---: | ---: | ---: |
| `studentProject_0.db3` | 393 | 1,982 of 3,780 | 208 | 202 |
| `studentProject3_0(1).db3` | 259 | 1,670 of 2,690 | 34 | 34 |

Both runs used the recorded 1920 × 1200 CameraInfo projection and compatible sensor header timestamps. The downloaded calibration file is `~/Downloads/camera_front_center_autoware_camera_calibration.yaml`. Its raw intrinsic values match the recorded projection in these bags. The software reads CameraInfo on the rectified topic and uses the sensor-to-sensor transform from the bag's static TF. [Recording audits](../validation/new_recordings/) · [Replay metrics](../validation/final_rule_based.json)

Counts aggregate observations over frames. Independent object boxes, identities and motion labels would be needed to measure accuracy. Strict class agreement can reject plausible geometric matches. For example, in Bag 1 frame 1 the camera labelled a cyclist as a person and LiDAR labelled the same region as a motorcycle.

To rebuild the PDF from its LaTeX source, run `tectonic main.tex` from `docs/final/` with Tectonic installed. The figures load from `media/`.
