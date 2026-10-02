# Assignment 2 – Semantic Mapping Report

## 1. System Overview

This project implements a semantic mapping pipeline for a TurtleBot3 operating in a simulated Gazebo house environment. The system combines synchronized RGB and depth data, robot localization, YOLOv8 object detection, CLIP embeddings, coordinate transformations, Zenoh communication, and PostgreSQL/pgvector storage.

Detected objects are localized in the global map frame and repeated observations are associated to persistent semantic objects.

## 2. Robot Route and Traversal

The final evaluation used detector run ID `run-3230907d`.

During the recorded traversal, the robot generated 21 keyframes. A new keyframe was accepted when the robot moved approximately 0.5 meters or rotated at least 15 degrees from the previous accepted keyframe. Zero-detection keyframes were also retained so that traversal coverage could be evaluated independently of successful detections.

The final robot route is recorded in `keyframe_trajectory.csv` and visualized in `semantic_map_final.png`.

## 3. Detection and Localization Design

Object detection uses YOLOv8n with a confidence threshold of 0.30.

Accepted detections are paired with depth information and back-projected into 3D camera coordinates. The coordinates are then transformed through the camera, robot, and map coordinate frames to obtain a global object position.

CLIP ViT-B/32 embeddings are generated and normalized for accepted detections. These embeddings provide semantic information that can also be used during object association.

The transform-chain implementation was validated with `test_transforms.py`. The test includes a hand-computed expected map coordinate and passed with only floating-point-scale numerical error.

## 4. Semantic Object Association and Deduplication

Repeated observations are associated only with existing objects of the same semantic class.

The experimental spatial association radius is 0.75 m. Association follows these rules:

- If there are no candidates within the radius, a new semantic object is created.
- If there is one candidate, the observation is merged with that object.
- If there are multiple candidates, CLIP cosine similarity is used as the tie-breaker.

When observations are merged, the fused position, embedding, observation count, and last-seen information are updated. Individual observations are retained in the database rather than discarded after fusion.

The 0.75 m radius is treated as an experimental parameter rather than assumed to be optimal.

## 5. Evaluation Method

Ground truth was extracted from the Gazebo house-world description. The evaluation set contains 16 relevant physical object instances.

The final semantic map was compared with ground truth using same-class, one-to-one spatial matching with a 0.75 m matching tolerance. One-to-one matching prevents a single predicted semantic object from being counted as a correct match for multiple physical objects.

The evaluation measures correct matches, unmatched or duplicate predictions, missed ground-truth objects, precision, recall/detection rate, duplicate rate, and localization error.

False merges are considered separately using observation history because an unmatched prediction by itself does not prove that multiple physical objects were incorrectly merged.

## 6. Final Evaluation Results

The final semantic database contained 8 fused semantic objects.

Overall results:

- Ground-truth instances: 16
- Stored semantic objects: 8
- Correct one-to-one matches: 2
- Unmatched predicted objects: 6
- Missed ground-truth instances: 14
- Precision: 25%
- Recall / detection rate: 12.5%
- Unmatched-prediction rate: 75%

Detailed numerical results are provided in `evaluation_overall.csv`, `evaluation_by_class.csv`, and `ground_truth_matches.csv`.

## 7. Per-Class Evaluation

Chair detection produced the strongest class-specific result in the final run.

There were 2 correct chair matches from 3 stored chair objects, producing approximately:

- Chair precision: 66.7%
- Chair recall: 25%

Complete per-class results are preserved in `evaluation_by_class.csv`.

## 8. Duplicate-Rate Analysis

The final evaluation reported an unmatched-prediction rate of 75%. Unmatched predictions may represent false positives and/or duplicate predictions, so they are not automatically classified as false merges.

The semantic association system attempts to reduce duplicate objects by first applying the 0.75 m same-class spatial radius and then using CLIP cosine similarity when multiple possible matches are present.

Observation history is retained so that potential false merges can be examined separately.

## 9. Failure Cases

The final run showed several limitations.

Overall recall was reduced by limited traversal and viewpoint coverage together with detector classification and localization errors.

Some unmatched predictions belonged to classes that were not present in the selected ground-truth set, including `person`, `airplane`, and `dining table`.

Refrigerator predictions were also outside the 0.75 m ground-truth matching tolerance.

These outputs were preserved rather than manually corrected so that the reported evaluation represents the actual behavior of the system during the final simulation run.

## 10. Design Choices

Several design choices were used to balance detection, mapping, and database behavior:

- YOLOv8n was used for object detection with a 0.30 confidence threshold.
- CLIP ViT-B/32 embeddings were normalized before storage and comparison.
- Detection processing was performed asynchronously so YOLO and CLIP inference would not block ROS subscription callbacks.
- Keyframes were gated by approximately 0.5 m translation or 15 degrees rotation to avoid recording every frame while still representing robot traversal.
- Zero-detection keyframes were retained to preserve traversal information.
- A 0.75 m same-class spatial association radius was used for semantic fusion.
- CLIP cosine similarity was used as a tie-breaker when multiple association candidates existed.
- Individual observations were retained after fusion to support evaluation and analysis.

## 11. Final Artifacts

The submission includes detector and ingestion source code, the transform-chain unit test, SQL schema, required semantic queries, database export, evaluation code and CSV results, robot trajectory data, ground truth, and the final semantic-map visualization.

`semantic_map_final.png` displays the robot keyframe trajectory, Gazebo ground-truth locations, and fused semantic objects from the final run.
