# Final presentation guide

[Detailed pipeline and tracking rules](PIPELINE_RULES.md) · [Two-minute script](#two-minute-script) · [Why the boxes flicker](#why-the-boxes-flicker) · [Stage screenshots and clips](README.md#stage-evidence) · [Final report](report.pdf)

## Two-minute script

**Opening**

> We pair the sensor messages by time. YOLO finds objects in the image and VoxelNeXt gives us 3D LiDAR boxes. We project those boxes into the image, then match the same classes by overlap. That’s object-level fusion. Hungarian assignment chooses unique pairs, nearby radar returns add support, and the Kalman filter estimates 3D motion across frames. We use published detector weights with no training on these bags. SAM is off for the demo.

**December Bag 1 at 17.8 s, frame 179**

> This car shows the complete pipeline. The camera and projected LiDAR boxes have 0.59 IoU, and six radar points support the match. Watch the nearby pedestrian on the next frame. The camera still sees the person, but the LiDAR proposal scores 0.295, just under the 0.30 cutoff. The 3D box disappears and then comes back as the same track, number 156.

**December Bag 3 at 14.3 s, frame 144**

> Here the camera still sees the pedestrian on the right, but we have no nearby usable LiDAR box for the next three frames. The 3D display has a longer gap. At frame 148, the pedestrian returns with the same ID, number 37.

**April A at 11.1 s, frame 112**

> The April bags use approximate camera intrinsics and receipt timestamps. Here the YOLO car score drops from 0.681 to 0.639 on the next frame, below our 0.65 cutoff. The camera match disappears, while LiDAR keeps publishing car number 1.

**April B at 4.5 s, frames 46–49**

> Watch the same behavior for two frames. The camera scores fall below the cutoff and then recover. The car loses its green highlight, but the gray LiDAR track stays. Its ID is still number 1 when camera support comes back.

**Closing**

> The four bags show the pipeline running end to end. They also show that track visibility and sensor support can fluctuate. We can measure those gaps on replay. To measure detection accuracy and ID switches against the actual objects, we’d need independent labels.

## Why the boxes flicker

- **The whole 3D box disappears.** The active configuration displays tracks with a current LiDAR measurement. The Kalman filter can keep predicting internally for up to 0.7 seconds after the last update, and a short gap can end with the same ID. December Bag 1 frames 179–181 and December Bag 3 frames 144–148 show this. [Tracker code](../../src/group8_fusion/group8_fusion/rule_based.py#L196) · [Three consecutive frames from December Bag 1](media/four-bags/pedestrian-flicker.jpg)
- **Only the green highlight or label disappears.** The processed clips use green for camera-supported 3D tracks and gray for LiDAR-only tracks. If the YOLO box or its match drops out, the same LiDAR track can stay on screen. For April B, a diagnostic run with a lower camera cutoff exposed car scores of 0.639 and 0.642 on frames 47 and 48. Both are below the demo’s 0.65 setting. [April B replay](media/four-bags/april-b-fusion.mp4) · [Display code](../../scripts/rule_evidence.py#L177)

**What I’d improve first.** For short gaps, display a faded box labelled **predicted** for two or three frames, with a consistent color for the track ID and a separate badge for current sensor support. Check whether this reduces visible gaps while keeping temporary predictions easy to distinguish from fresh observations. Keep the measured-only replays for comparison.

## Live demo on all four bags

Use a graphical terminal. On the prepared workstation the Docker images and model files are already available. If `docker info` reports a socket permission error, restore the permission in the host terminal.

```bash
sudo systemctl start docker
sudo setfacl -m "u:$(id -u):rw" /var/run/docker.sock
cd ~/sensor_fusion
git switch final/rule-based-fusion
```

Run these **one at a time**. Press **Ctrl+C** before opening the next bag. Each command loops at half speed by default. Append `loop:=false` for a single pass or `rate:=0.25` to slow it down while explaining the view.

```bash
# December Bag 1 · 393 camera frames
./scripts/run.sh rule-demo bag:=/data/studentProject_0.db3

# December Bag 3 · 259 camera frames
./scripts/run.sh rule-demo 'bag:=/data/studentProject3_0(1).db3'

# April A · 235 camera frames
./scripts/run.sh rule-demo bag:=/data/studentProject1/studentProject

# April B · 162 camera frames
./scripts/run.sh rule-demo bag:=/data/studentProject1/studentProject1
```

If the previous window is still running, close it or run `docker stop group8-rviz`. The four paths above assume the supplied layout under `~/Downloads`. December has recorded camera calibration and uses sensor header timestamps. April uses the approximate camera intrinsics configured for those older bags and aligns by bag receipt time. The same matching and tracking code runs on all four. Explain the calibration difference when a projection in an older bag looks offset.

## Recordings and results

| Bag | Complete processed replay | RViz screen capture | Camera frames | Camera and LiDAR matches | With radar support |
| --- | --- | --- | ---: | ---: | ---: |
| December Bag 1 | [Video](media/final.mp4) · [Still](media/final.jpg) | [RViz](media/rviz.mp4) | 393 | 208 | 202 |
| December Bag 3 | [Video](media/four-bags/december-3-fusion.mp4) · [Still](media/four-bags/december-3.jpg) | [RViz](media/four-bags/december-3-rviz.mp4) | 259 | 34 | 34 |
| April A | [Video](media/four-bags/april-a-fusion.mp4) · [Still](media/four-bags/april-a.jpg) | [RViz](media/four-bags/april-a-rviz.mp4) | 235 | 217 | 207 |
| April B | [Video](media/four-bags/april-b-fusion.mp4) · [Still](media/four-bags/april-b.jpg) | [RViz](media/four-bags/april-b-rviz.mp4) | 162 | 90 | 83 |

The paired videos show every processed camera frame. The RViz clips show the live display at a slower playback rate. Across the four offline runs, all 1,049 camera frames were processed. The match counts sum observations across frames, so the same car can contribute several matches. [Four-bag verification results](../validation/four_bag_replay.json)

For a quick playback cue, use **00:18** in December Bag 1, **00:14** in December Bag 3, **00:11** in April A or **00:04** in April B. These are moments with visible camera/LiDAR associations in the processed videos.

## What to point at

1. **Start with the raw bag.** A ROS bag contains timestamped camera images, LiDAR scans, radar returns and sensor transforms. Each camera frame is paired with the closest available LiDAR and radar samples within 100 ms. Static transforms describe how the sensor frames line up. [Raw inputs](media/new-inputs.mp4) · [Pairing and calibration code](../../src/group8_fusion/group8_fusion/bag.py#L145)
2. **Point to the camera panel.** YOLO draws image boxes, a class and a confidence score. We use a 0.65 cutoff. The box tells us where to look in the image. [Camera clip](media/camera.mp4) · [YOLO adapter](../../src/group8_fusion/group8_fusion/processor.py#L28)
3. **Toggle “Unfused LiDAR proposals” in RViz.** VoxelNeXt proposes oriented 3D boxes from the point cloud. We check the predicted class, confidence, dimensions and whether real returns support the box. In the comparison recording, orange outlines show proposals the checks rejected. [LiDAR before and after](media/lidar-gates.mp4) · [LiDAR processing code](../../src/group8_fusion/group8_fusion/rule_based.py#L289)
4. **Show one match in the matching clip.** We project the corners of a 3D LiDAR box into the image and compare the resulting rectangle with same-class YOLO boxes. IoU is the overlapping area divided by the combined area. A pair needs at least 0.10 IoU. Hungarian assignment selects a set of unique pairs across the frame. An object can remain unmatched. [Matching clip](media/matching.mp4) · [Matching code](../../src/group8_fusion/group8_fusion/rule_based.py#L38)
5. **Toggle “Radar returns supporting matched objects.”** Orange points are retained radar returns. The brighter selected subset lies close enough to an accepted camera–LiDAR object. A point can support at most one object. The stored token retains position, reported radial velocity, reflection strength, range and angles. LiDAR supplies the box position used by tracking. [Radar clip](media/radar.mp4) · [Radar code](../../src/group8_fusion/group8_fusion/rule_based.py#L88)
6. **Point to a track ID and its motion arrow.** The filter carries a six-value state with XYZ position and XYZ velocity. It predicts where a track should be using its last velocity and elapsed time. The tracker checks class, size and distance to the prediction before assigning a current 3D observation. The Kalman filter corrects the estimate based on how uncertain the prediction and measurement are. After two hits the track is confirmed. The arrow shows motion relative to the moving rig. [Tracking clip](media/tracking.mp4) · [Tracker code](../../src/group8_fusion/group8_fusion/rule_based.py#L176)

To show the final output message while RViz runs, open a second terminal and run:

```bash
docker exec group8-rviz bash -lc 'source /opt/ros/humble/setup.bash && ros2 topic echo --once /fusion/metrics'
```

The main output is a 3D box, class, ID, estimated relative velocity and sensor support for each published track. A LiDAR-only track can remain visible outside the camera view. The camera overlay, point clouds and boxes are different views of the same replay.

### Read ROS messages from the April bags

Keep one of the April `rule-demo` commands running from the [live demo section](#live-demo-on-all-four-bags). In a second terminal, enter that same container so the ROS commands use its middleware and domain:

```bash
docker exec -it group8-rviz bash
source /opt/ros/humble/setup.bash
ros2 topic list

# Headers of recorded camera, LiDAR and radar messages
ros2 topic echo --once --qos-reliability best_effort --field header /blackfly_s/cam0/image_rectified
ros2 topic echo --once --qos-reliability best_effort --field header /velodyne/points_raw
ros2 topic echo --once --qos-reliability best_effort --field header /PointCloudDetection

# Track IDs, positions, velocities and sensor support
ros2 topic echo --once --field data /fusion/tracks
```

`--field header` prints the timestamp and frame ID. Omit it to inspect a full sensor message. The April replay preserves the sensor payloads and restamps their headers to the bag receipt clock used for fusion. `/fusion/metrics` contains counters and timing, while `/fusion/tracks` carries the computed tracks. When a single sample contains `"tracks": []`, run the echo again during the scene or remove `--once` to watch successive frames. [Topic definitions and pipeline rules](PIPELINE_RULES.md#7-what-the-demo-publishes)

## Questions the supervisor might ask

**What type of fusion is this?** Object-level fusion, often called late fusion. Camera and LiDAR produce their detections first. We then associate those detections and attach nearby radar returns as supporting measurements.

**Are we training a model on our recordings?** YOLO and VoxelNeXt use published pretrained weights. Matching and tracking use fixed rules and filter equations. The final demo runs the `rule_based` profile. QueryFusion v2 and the GRU belong to the earlier learned experiment. [Active profile](../../src/group8_fusion/config/fusion_rule_based.yaml)

**Are we using SAM?** SAM is off in the four-bag demo. If we enable it, YOLO boxes prompt SAM to draw pixel masks for the camera display. The camera matcher still uses YOLO boxes and the 3D tracker still supplies the IDs. [Optional SAM clip](media/sam.mp4)

**Is Hungarian the tracker?** Hungarian solves an assignment problem. We use it twice. First it assigns camera boxes to LiDAR boxes within a frame. Then it assigns current 3D observations to existing track predictions across frames. The Kalman filter supplies the predictions and updates each matched track's estimated position and velocity.

**Can we see one complete example?** Pause the full December Bag 1 clip around **00:18**, on displayed **frame 179**. The YOLO car score is 0.93, its projected LiDAR box overlaps at 0.59 IoU, and six radar points support the match. The right view shows the car as a 3D track. A second YOLO pedestrian has no accepted 3D match, which shows the system can abstain. [Full December Bag 1 clip](media/final.mp4) · [Exact measurements](../validation/final_rule_based.json)

**How do we know it works?** The bags show the software processing real ROS messages and producing track outputs. A count of matches shows how many frame-level observations passed the rules. Measuring true detection, association and velocity accuracy would require independently labelled objects and motion references.
