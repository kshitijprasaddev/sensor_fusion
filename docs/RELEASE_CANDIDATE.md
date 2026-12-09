# Group 8 release candidate

The December profile combines QueryFusion v2 attention, one-to-one Hungarian
assignment and GRU relative motion. It reuses the trained checkpoint and adds
LiDAR proposal checks and class compatibility for fusion. SAM stays in this
profile because the checkpoint uses its object descriptors and visual IDs.

## Why some LiDAR boxes were large

The November recording already contained long boxes in the VoxelNeXt output.
For example, the model emitted a 16.43 m trailer proposal at score 0.258 in
frame 108. The largest saved bus proposal measured 13.83 m. The drawing
stage uses these dimensions directly. The observed cases point to detector
classification and box regression, plus a permissive score floor. We have no
labels to identify the physical cause of each misdetection or isolate the
effect of transferring nuScenes weights to our rig.

VoxelNeXt voxelizes LiDAR points and predicts geometry from sparse features.
The historical neural pipeline has spatial preprocessing and voxelization.
The DBSCAN and dedicated ground-removal stages belong to the classical
pipeline. The release checks individual VoxelNeXt proposals before fusion:

1. Require finite geometry and positive box dimensions.
2. Keep the six supported road-user classes with per-class score and size
   limits. For example, car score starts at 0.30 and bus score at 0.45.
3. Require three measured points inside each oriented box, ignoring the
   lowest 0.20 m of that box. This heuristic reduces potential ground support.
4. Require the LiDAR class to agree with the camera class for a fused match.

The gates suppress whole proposals and preserve the original dimensions of
boxes they retain. Long boxes can be valid for buses or trucks, so a single
length limit is unsuitable. The gates can also remove real distant, sparse,
or misclassified objects. The six target classes, size limits and scores are
release assumptions to validate with labelled scenes.

On 235 unchanged detector frames, the gates rejected 562 of 1,452 proposals.
Of those, 130 were outside the class list, 371 missed the class score floor and
61 lacked point support. Zero reached and failed the size check on this bag.
Proposals longer than 7 m went from 50 to 2. Both retained long proposals were
labelled bus. These counts quantify filtering rather than box accuracy.

## Fusion decision

1. YOLO at 0.65 prompts SAM. The resulting camera object supplies a class,
   visual ID, image geometry and a learned descriptor to QueryFusion v2.
2. VoxelNeXt supplies 3D proposals and learned features. Radar supplies
   recorded XYZ, velocity and RCS. The radar branch transforms the points into
   `velodyne`, keeps up to 128 returns, and encodes eight values per return
   with an MLP and a contextual transformer layer.
3. Learned cross-attention scores LiDAR support and radar evidence. The
   Hungarian assignment maximises the total gain over abstaining across
   eligible camera–LiDAR pairs. Each LiDAR box supports at most one visual
   query, and every query can stay unmatched. The class, association-score,
   finite-value and continuity gates can veto a match.
4. VoxelNeXt supplies the accepted 3D box. Radar can support the fused
   features and motion estimate. The GRU uses those features and the accepted
   positions over time to estimate relative XY velocity.

Skateboard can appear in the raw YOLO output. It is outside the classes that
can start a SAM query, and the final stream requires a compatible LiDAR
proposal. This excludes skateboard-labelled tracks. A wrong label inside the
allowed classes can still pass if the sensor branches agree.

QueryFusion fits the available inputs and reuses an integrated learned head
while making assignment constraints explicit. Geometry-only Hungarian and
projected nearest neighbour are comparison methods. The existing classical
Kalman tracker and simple position differences are motion baselines. Compare
association methods on identical candidate sets and motion estimators on
identical accepted observations. The separate spatial `mid-demo` remains an
experiment. For background, see the [VoxelNeXt paper](https://arxiv.org/abs/2303.11301)
and the [TransFusion paper](https://arxiv.org/abs/2203.11496) on learned soft
association.

## Reproduce the release candidate

From a graphical terminal with the existing models and Docker configured:

```bash
cd /home/kshitij0/sensor_fusion
./scripts/run.sh ai-build
./scripts/run.sh release-demo
```

Stop the demo with Ctrl+C. To run both bags headlessly and save the outputs:

```bash
./scripts/run.sh release-evaluate /data/studentProject --output /results/rc1/bag1
./scripts/run.sh release-evaluate /data/studentProject1 --output /results/rc1/bag2
```

The November `review_demo.sh` commands replay the historical view. For the
same-input proposal audit on its saved cache, run:

```bash
PYTHONPATH=src/group8_fusion python3 scripts/audit_lidar_proposals.py results/review_2026_11_26
```

## Validation status

| Recorded bag | Frames | LiDAR proposals before / kept | Fused observations | With radar support |
| --- | ---: | ---: | ---: | ---: |
| `studentProject` | 235 | 1,452 / 890 | 345 | 304 |
| `studentProject1` | 162 | 823 / 419 | 148 | 50 |

The recorded GPU runs processed all 397 frames and produced zero skateboard-
labelled fused observations. Counts sum across frames. The ROS smoke run
published metrics from the Hungarian profile. The Docker build passed 114
tests with one skipped. The observed median core inference times were 370 ms
and 378 ms per camera frame. Reference evidence is in the [replay report](validation/release_rc1/replay.json)
and the [saved proposal audit](validation/release_rc1/lidar_audit.json).

Both bags were used during development. Camera intrinsics remain approximate,
and pairing uses receipt timestamps. Independent 3D and motion labels on a
fresh recording are needed to measure box accuracy, matching errors and GRU
value before a validated final release.
