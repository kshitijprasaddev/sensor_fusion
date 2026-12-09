#!/usr/bin/env python3
"""Apply the release gates to saved November VoxelNeXt proposals and points."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import yaml

from group8_fusion.quality import lidar_proposal_issues


def audit(cache, config):
    manifest = json.loads((cache / "manifest.json").read_text())
    names = manifest["lidar_classes"]
    paths = sorted((cache / "frames").glob("*.npz"))
    if not paths or len(paths) != manifest["frames"]:
        raise ValueError("Saved frame count does not match the manifest")
    before, after, rejected = Counter(), Counter(), Counter()
    longest = {"before": None, "after": None}
    long_counts = {"before": 0, "after": 0}
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            boxes, scores, labels = (data[key] for key in ("lidar_boxes", "lidar_scores", "lidar_labels"))
            issues = lidar_proposal_issues(boxes, scores, labels, names, config, data["lidar_raw"])
        for box, score, label, issue in zip(boxes, scores, labels, issues):
            name, length = names[int(label)], float(box[3])
            before[name] += 1
            if issue:
                rejected[issue] += 1
            else:
                after[name] += 1
            for stage in ("before", "after") if issue is None else ("before",):
                long_counts[stage] += int(length > 7.0)
                if np.isfinite(length) and (longest[stage] is None or length > longest[stage]["length_m"]):
                    longest[stage] = dict(frame=int(path.stem), label=name, length_m=length,
                                          score=float(score), issue=issue, box=box[:7].tolist())
    return dict(bag=manifest["bag"], frames=len(paths), proposals_before=before.total(),
                proposals_after=after.total(), before_by_class=dict(before), after_by_class=dict(after),
                excluded_by_first_gate=dict(rejected), length_over_7m=long_counts, longest=longest,
                scope="Replay of the same saved detections. No independent detection labels.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1]
                        / "src/group8_fusion/config/fusion_release.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())["neural"]["lidar"]["proposal_gate"]
    print(json.dumps(audit(args.cache, config), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
