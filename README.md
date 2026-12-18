# Group 8 · Camera, LiDAR and radar fusion

ROS 2 replays a recorded sensor rig and publishes **3D road-user tracks in the `velodyne` frame**. YOLO11n supplies camera detections and VoxelNeXt supplies 3D LiDAR proposals. Geometry associates the sensors, and a Kalman filter estimates position and velocity relative to the rig.

[Presentation guide and four demo commands](docs/final/PRESENTATION_GUIDE.md) · [Final report and LaTeX source](docs/final/README.md) · [Run and record the demo](docs/final/README.md#run-the-demo) · [Stage recordings and screenshots](docs/final/README.md#stage-evidence)

[![RViz preview of the December recording](docs/final/media/rviz-preview.gif)](docs/final/README.md#stage-evidence)

```mermaid
flowchart LR
    B[ROS bag] --> S[Pair frames by timestamp]
    S --> C[YOLO 2D detections]
    S --> L[VoxelNeXt 3D proposals]
    S --> R[Radar point tokens in LiDAR frame]
    L --> P[Project 3D boxes into the image]
    C --> A[Class gate, IoU and Hungarian assignment]
    P --> A
    A --> G[Attach radar returns within a distance gate]
    R --> G
    L --> K[3D Kalman tracking]
    G --> K
    K --> V[ROS tracks and RViz]
```

## Replay in RViz

Start Docker if needed. If your account has no socket access, restore it in your host terminal.

```bash
sudo systemctl start docker
sudo setfacl -m "u:$(id -u):rw" /var/run/docker.sock
cd ~/sensor_fusion
git switch final/rule-based-fusion
./scripts/run.sh rule-demo
```

The first command to build a fresh setup is `./scripts/run.sh build`. The [run guide](docs/final/README.md#run-the-demo) covers the remaining build steps, both December bags, per-stage exports, the screen recorder, and optional SAM masks. Raw bags and model binaries stay on the workstation.

Earlier experiments remain available in [release candidate notes](docs/RELEASE_CANDIDATE.md) for SAM, QueryFusion and GRU, and [middle fusion notes](docs/MIDDLE_FUSION.md) for the spatial prototype.

Project code is [AGPL-3.0](LICENSE). Models, sensor data and the NVIDIA image retain their respective terms. [Third-party notices](THIRD_PARTY_NOTICES.md)
