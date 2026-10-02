# Assignment 2: Semantic Object Mapping and Localization

## Overview

This project implements a semantic mapping pipeline for a TurtleBot3 operating in a simulated Gazebo house environment.

The system combines RGB and depth camera data, robot localization, object detection, CLIP embeddings, coordinate transformations, PostgreSQL/pgvector storage, and semantic object association.

The final semantic map represents detected objects in the global map frame and supports spatial and semantic database queries.

---

## System Pipeline

The pipeline follows these main steps:

1. Receive synchronized RGB, depth, odometry, and transform information.
2. Detect objects in RGB images using YOLOv8n.
3. Estimate object depth using the aligned depth image.
4. Back-project the detected object into 3D camera coordinates.
5. Transform the object position through the robot coordinate frames into the global map frame.
6. Generate a normalized CLIP embedding for each accepted detection.
7. Publish detections through Zenoh.
8. Store observations in PostgreSQL with pgvector support.
9. Associate repeated observations with existing semantic objects.
10. Maintain fused semantic object positions and embeddings.
11. Record robot keyframes for evaluation and traversal analysis.
12. Query and evaluate the completed semantic map.

---

## Object Detection

Object detection is implemented in:

`detector.py`

The detector uses YOLOv8n with a confidence threshold of 0.30.

Accepted detections include:

- semantic class
- confidence
- map position
- CLIP embedding
- timestamp
- keyframe ID
- unique detection ID
- robot/camera localization information

CLIP embeddings are generated using ViT-B/32 and normalized before storage and comparison.

---

## RGB and Depth Synchronization

The detector processes synchronized RGB and depth information.

A synchronized frame is accepted only when the timestamps satisfy the configured synchronization tolerance.

The current synchronization tolerance is:

`200 ms`

Detection processing is performed asynchronously so that YOLO and CLIP inference do not block the ROS subscription callbacks.

---

## Keyframes

A new keyframe is generated when the robot moves approximately:

- 0.5 meters or more, or
- 15 degrees or more

from the previous accepted keyframe.

Keyframes are stored in the database with:

- run ID
- keyframe ID
- timestamp
- robot map X
- robot map Y
- robot map yaw
- number of detections

Zero-detection keyframes are also preserved so that the robot traversal can be evaluated independently of whether an object was detected.

---

## Depth and 3D Localization

Depth is estimated from valid positive depth values near the center of each detection.

The selected depth is back-projected through the camera model to obtain a 3D point.

The resulting object position is transformed through the relevant coordinate frames into the global map frame.

The semantic map therefore stores object positions using global map coordinates rather than image coordinates.

---

## Coordinate Frames

The localization pipeline uses the robot and camera transforms required to convert detected objects into the map frame.

The transformation chain includes the camera, robot base, odometry, and map coordinate systems.

Transform behavior is tested separately using:

`test_transforms.py`

A final transform test is performed before producing the evaluation results.

---

## Range and Bearing Convention

Object range is defined as horizontal 2D distance in the map plane:

`range = sqrt(dx^2 + dy^2)`

Vertical displacement is not included in this range value.

Bearing is measured relative to the robot's forward direction.

The convention used is:

- 0 radians = directly forward
- positive bearing = counterclockwise / left
- negative bearing = clockwise / right
- bearing is wrapped to [-pi, pi]

---

## Semantic Database

PostgreSQL and pgvector are used to store semantic information.

The database contains persistent semantic objects as well as individual observations.

Important information includes:

- object ID
- semantic class
- fused map position
- CLIP embedding
- observation count
- timestamps
- robot pose
- detection information
- keyframe information

Individual observations are preserved rather than being discarded after semantic fusion.

---

## Semantic Object Association

New detections are associated only with existing objects of the same semantic class.

A spatial association radius is used to select candidate objects.

The current experimental association radius is:

`0.75 m`

This value is treated as an experimental parameter and is evaluated using the final run rather than assumed to be optimal.

Association behavior:

- 0 candidates: create a new semantic object
- 1 candidate: merge with that object
- more than 1 candidate: use CLIP cosine similarity as the tie-breaker

When observations are merged, the system updates the fused position, embedding, observation count, and last-seen information.

---

## Semantic Queries

The required parameterized SQL queries are stored in:

`semantic_queries.sql`

The implemented queries support:

1. Finding the nearest object of a specified class to an `(x, y)` position.
2. Finding semantic objects inside a rectangular map region.
3. Producing a histogram/count of semantic objects by class.
4. Retrieving all stored observations and robot poses associated with a specified object ID.

Example query results are saved separately for verification.

---

## Ground Truth

Simulation ground truth is stored in:

`ground_truth.csv`

Ground truth was extracted from the Gazebo house-world description.

The evaluation set contains 16 relevant physical object instances:

- 3 sports balls
- 1 bed
- 8 chairs
- 1 refrigerator
- 1 couch
- 2 televisions

Each ground-truth entry contains the simulation instance ID, semantic class, and exact world pose.

---

## Evaluation

The evaluation program is:

`evaluation.py`

The final semantic map is compared against the Gazebo ground truth using same-class spatial matching.

Matching is one-to-one so that a single predicted semantic object cannot count as a correct match for multiple physical ground-truth objects.

The matching tolerance is configurable.

The evaluation reports:

- number of ground-truth instances
- number of stored semantic objects
- correct matches
- unmatched/duplicate predictions
- missed ground-truth objects
- precision
- recall / detection rate
- duplicate rate
- localization error for matched objects

False merges are evaluated separately using the observation history because an unmatched prediction alone is not sufficient evidence that multiple physical objects were incorrectly merged.

### Final Evaluation Results

Final numerical results are generated after the clean final traversal.

Status: **Completed in final simulation run**

---

## Semantic Map Visualization

The final visualization will show:

- semantic object locations
- semantic class
- object ID
- ground-truth object positions
- robot/keyframe traversal where appropriate

Status: **Completed in final simulation run**

---

## Main Files

`detector.py`  
YOLO detection, synchronization, depth processing, CLIP embedding generation, localization, and detection publishing.

`semantic_ingest.py`  
Semantic database ingestion, observation storage, object association, fusion, and keyframe logging.

`semantic_queries.sql`  
Required parameterized semantic database queries.

`test_transforms.py`  
Coordinate-transform verification.

`ground_truth.csv`  
Gazebo ground-truth object instances and coordinates.

`evaluation.py`  
Final semantic-map evaluation against ground truth.

`semantic_objects_final.csv`  
Final semantic objects exported from the database after the evaluation run.

---

## Reproducibility

The final experiment uses a clean evaluation database.

The semantic worker and detector are started for a new run, and the TurtleBot traverses the simulated house while observations and keyframes are recorded.

After traversal:

1. semantic objects are exported
2. database queries are executed
3. ground-truth matching is performed
4. evaluation metrics are calculated
5. the semantic-map visualization is generated
6. the database is exported
7. final artifacts are preserved with the submission

---

## Final Deliverables

The completed submission contains:

- detector source code
- semantic ingestion/fusion source code
- synchronization and localization implementation
- transform test
- database schema
- final database export
- executable semantic SQL queries
- query results
- Gazebo ground truth
- evaluation code and results
- semantic-map visualization
- README and methodology documentation

Final experimental results and visualization were generated from the clean simulation run.

---

## Final Experimental Results

The final evaluation run used detector run ID `run-3230907d`.

The robot generated **21 keyframes** during the recorded traversal. The semantic database contained **8 fused semantic objects** at the end of the run. Several objects accumulated repeated observations, demonstrating that the association and fusion pipeline merged multiple detections into persistent semantic objects.

Evaluation used the documented **0.75 m same-class matching tolerance** against **16 Gazebo ground-truth object instances**.

Final overall metrics:

- Ground-truth instances: **16**
- Stored semantic objects: **8**
- Correct one-to-one matches: **2**
- Unmatched predicted objects (false positives and/or duplicates): **6**
- Missed ground-truth instances: **14**
- Precision: **0.25 (25%)**
- Recall / detection rate: **0.125 (12.5%)**
- Unmatched-prediction rate reported by the evaluation script: **0.75 (75%)**

Chair detection produced the strongest class-specific result: **2 correct matches from 3 stored chair objects**, giving chair precision of approximately **66.7%** and chair recall of **25%**.

The lower overall recall reflects limited traversal/viewpoint coverage together with detector classification and localization errors. Unmatched predictions included classes not present in the selected ground-truth set, such as `person`, `airplane`, and `dining table`. Refrigerator predictions were also outside the 0.75 m ground-truth matching tolerance. These outputs were preserved rather than manually corrected so that the evaluation represents the actual system behavior.

The transform-chain unit test passed. The tested map coordinate differed from the expected coordinate only by floating-point-scale numerical error.

Final evaluation artifacts are stored in `results/`:

- `evaluation_overall.csv`
- `evaluation_by_class.csv`
- `ground_truth_matches.csv`
- `keyframe_trajectory.csv`
- `semantic_map_final.png`

The final PostgreSQL/pgvector database archive is stored as:

`database/vectordb_final.dump`

The final database schema is stored as:

`database/semantic_schema.sql`

The semantic-map visualization plots the robot keyframe trajectory, Gazebo ground-truth locations, and the fused semantic objects produced by the final run.
## Running Against the Provided Compose Services

From ~/turtlebot-maze, start the required Zenoh and pgvector services:

    docker compose up -d zenoh-router vector

For a house-world mapping run, start the simulation and SLAM services:

    docker compose up -d demo-world-house demo-slam

Confirm services are running:

    docker compose ps

The provided compose environment uses Zenoh at tcp/localhost:7447 and PostgreSQL/pgvector on host port 5436 with database vectordb.

Run the Assignment 2 components:

    python detector.py
    python semantic_ingest.py
    python test_transforms.py

The four required database queries are provided in semantic_queries.sql.

Stop the compose services when finished:

    docker compose down
