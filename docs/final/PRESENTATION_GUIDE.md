# Final presentation guide

[Stage screenshots and clips](README.md#stage-evidence) · [Final report](report.pdf)

## Opening script

> We use object-level sensor fusion. YOLO finds objects in the camera image, and VoxelNeXt proposes 3D boxes from the LiDAR. Both detectors use published pretrained weights. We project the LiDAR boxes into the image and match them to the camera boxes using class agreement and overlap. Radar points can support accepted matches. A Kalman filter follows the 3D objects and estimates their motion relative to the sensor rig. This demo uses geometric rules and requires no training on our bags.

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

## Questions the supervisor might ask

**What type of fusion is this?** Object-level fusion, often called late fusion. Camera and LiDAR produce their detections first. We then associate those detections and attach nearby radar returns as supporting measurements.

**Are we training a model on our recordings?** YOLO and VoxelNeXt use published pretrained weights. Matching and tracking use fixed rules and filter equations. The final demo runs the `rule_based` profile. QueryFusion v2 and the GRU belong to the earlier learned experiment. [Active profile](../../src/group8_fusion/config/fusion_rule_based.yaml)

**Are we using SAM?** SAM is off in the four-bag demo. If we enable it, YOLO boxes prompt SAM to draw pixel masks for the camera display. The camera matcher still uses YOLO boxes and the 3D tracker still supplies the IDs. [Optional SAM clip](media/sam.mp4)

**Is Hungarian the tracker?** Hungarian solves an assignment problem. We use it twice. First it assigns camera boxes to LiDAR boxes within a frame. Then it assigns current 3D observations to existing track predictions across frames. The Kalman filter supplies the predictions and updates each matched track's estimated position and velocity.

**Can we see one complete example?** Pause the full December Bag 1 clip around **00:18**, on displayed **frame 179**. The YOLO car score is 0.93, its projected LiDAR box overlaps at 0.59 IoU, and six radar points support the match. The right view shows the car as a 3D track. A second YOLO pedestrian has no accepted 3D match, which shows the system can abstain. [Full December Bag 1 clip](media/final.mp4) · [Exact measurements](../validation/final_rule_based.json)

**How do we know it works?** The bags show the software processing real ROS messages and producing track outputs. A count of matches shows how many frame-level observations passed the rules. Measuring true detection, association and velocity accuracy would require independently labelled objects and motion references.
