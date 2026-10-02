
#!/usr/bin/env python3
"""
Assignment 2 - Task 4
Semantic object association and deduplication worker.

Subscribes to tb/detections and maintains:
    semantic_objects
    object_observations
"""

import argparse
import base64
import json
import math
import time

import numpy as np
import psycopg2
import zenoh


EXPECTED_EMBEDDING_DIM = 512


def decode_embedding(encoded_embedding):
    """Decode and validate a base64 float32 CLIP embedding."""
    raw = base64.b64decode(encoded_embedding)
    embedding = np.frombuffer(raw, dtype=np.float32).copy()

    if embedding.size != EXPECTED_EMBEDDING_DIM:
        raise ValueError(
            f"Expected {EXPECTED_EMBEDDING_DIM}-D embedding, "
            f"received {embedding.size}-D"
        )

    norm = np.linalg.norm(embedding)

    if norm <= 0.0:
        raise ValueError("Embedding has zero norm.")

    return embedding / norm


def vector_to_numpy(value):
    """Convert a PostgreSQL pgvector value to a NumPy array."""
    if isinstance(value, str):
        text = value.strip()

        if not (text.startswith("[") and text.endswith("]")):
            raise ValueError("invalid pgvector string")

        embedding = np.fromstring(
            text[1:-1],
            sep=",",
            dtype=np.float32,
        )
    else:
        embedding = np.asarray(
            value,
            dtype=np.float32,
        )

    if embedding.size != EXPECTED_EMBEDDING_DIM:
        raise ValueError(
            f"expected {EXPECTED_EMBEDDING_DIM}-D vector, "
            f"got {embedding.size}"
        )

    return embedding


def normalize_embedding(embedding):
    """L2-normalize an embedding."""
    embedding = np.asarray(embedding, dtype=np.float32)
    norm = np.linalg.norm(embedding)

    if norm <= 0.0:
        raise ValueError("Cannot normalize zero-length embedding.")

    return embedding / norm


def cosine_similarity(a, b):
    """Cosine similarity for two normalized CLIP embeddings."""
    a = normalize_embedding(a)
    b = normalize_embedding(b)
    return float(np.dot(a, b))


def horizontal_distance(x1, y1, x2, y2):
    """2-D Euclidean distance in the map plane."""
    return math.hypot(x1 - x2, y1 - y2)


def ros_time_to_ns(timestamp):
    """
    Convert the detector's ROS timestamp in seconds
    to integer nanoseconds.
    """
    return int(round(float(timestamp) * 1_000_000_000))
def main():
    parser = argparse.ArgumentParser(
        description="Assignment 2 semantic association worker"
    )

    parser.add_argument("--key", default="tb/detections")
    parser.add_argument("--pg-host", default="host.docker.internal")
    parser.add_argument("--pg-port", type=int, default=5436)
    parser.add_argument("--pg-db", default="vectordb")
    parser.add_argument("--pg-user", default="postgres")
    parser.add_argument("--pg-password", default="postgres")

    # Task 4 spatial association radius.
    # Keep configurable so the chosen value can be evaluated
    # and justified experimentally in the report.
    parser.add_argument(
        "--association-radius",
        type=float,
        default=0.75,
        help="Same-class spatial association radius in meters",
    )

    args = parser.parse_args()

    if args.association_radius <= 0.0:
        parser.error("--association-radius must be greater than zero")

    conn = psycopg2.connect(
        host=args.pg_host,
        port=args.pg_port,
        dbname=args.pg_db,
        user=args.pg_user,
        password=args.pg_password,
    )

    conn.autocommit = False
    cur = conn.cursor()

    # Preserve every accepted detector keyframe, including frames with
    # zero detections, so robot traversal can be reconstructed later.
    cur.execute(
        '''
        CREATE TABLE IF NOT EXISTS keyframes (
            keyframe_db_id BIGSERIAL PRIMARY KEY,
            run_id TEXT NOT NULL,
            keyframe_id BIGINT NOT NULL,
            seen_at_ns BIGINT NOT NULL,
            robot_map_x DOUBLE PRECISION NOT NULL,
            robot_map_y DOUBLE PRECISION NOT NULL,
            robot_map_yaw DOUBLE PRECISION NOT NULL,
            detection_count INTEGER NOT NULL,
            UNIQUE (run_id, keyframe_id)
        )
        '''
    )
    conn.commit()

    print(
        f"Connected to PostgreSQL: "
        f"{args.pg_host}:{args.pg_port}/{args.pg_db}"
    )
    print(
        f"Association radius: "
        f"{args.association_radius:.3f} m"
    )
    def find_candidates(class_name, map_x, map_y):
        """
        Find existing semantic objects of the same class
        within the configured 2-D spatial association radius.
        """
        cur.execute(
            """
            SELECT
                object_id,
                class_name,
                map_x,
                map_y,
                map_z,
                observation_count,
                mean_embedding,
                first_seen_ns,
                last_seen_ns,
                SQRT(
                    POWER(map_x - %s, 2) +
                    POWER(map_y - %s, 2)
                ) AS distance_m
            FROM semantic_objects
            WHERE class_name = %s
              AND SQRT(
                    POWER(map_x - %s, 2) +
                    POWER(map_y - %s, 2)
                  ) <= %s
            ORDER BY distance_m ASC
            """,
            (
                map_x,
                map_y,
                class_name,
                map_x,
                map_y,
                args.association_radius,
            ),
        )

        return cur.fetchall()

    def choose_candidate(candidates, new_embedding):
        """
        Apply the Task 4 association rule.

        0 candidates:
            return None so a new semantic object is created.

        1 candidate:
            merge directly with that object.

        Multiple candidates:
            choose the candidate whose mean CLIP embedding
            has the highest cosine similarity to the new detection.
        """
        if len(candidates) == 0:
            return None

        if len(candidates) == 1:
            return candidates[0]

        best_candidate = None
        best_similarity = -1.0

        for candidate in candidates:
            mean_embedding = vector_to_numpy(
                candidate[6]
            )

            similarity = cosine_similarity(
                new_embedding,
                mean_embedding,
            )

            if similarity > best_similarity:
                best_similarity = similarity
                best_candidate = candidate

        return best_candidate

    def create_semantic_object(
        class_name,
        position,
        embedding,
        seen_at_ns,
    ):
        """Create a new semantic object from its first observation."""
        cur.execute(
            """
            INSERT INTO semantic_objects
            (
                class_name,
                map_x,
                map_y,
                map_z,
                observation_count,
                mean_embedding,
                first_seen_ns,
                last_seen_ns
            )
            VALUES (%s, %s, %s, %s, 1, %s, %s, %s)
            RETURNING object_id
            """,
            (
                class_name,
                float(position[0]),
                float(position[1]),
                float(position[2]),
                str(embedding.tolist()),
                seen_at_ns,
                seen_at_ns,
            ),
        )

        return cur.fetchone()[0]


    def merge_semantic_object(
        candidate,
        position,
        new_embedding,
        seen_at_ns,
    ):
        """
        Merge a new observation using running averages for
        position and CLIP embedding, then L2-normalize the
        updated mean embedding.
        """
        object_id = candidate[0]
        old_x = float(candidate[2])
        old_y = float(candidate[3])
        old_z = float(candidate[4])
        old_count = int(candidate[5])

        old_embedding = vector_to_numpy(
            candidate[6]
        )

        new_count = old_count + 1

        fused_x = (
            old_x * old_count + float(position[0])
        ) / new_count

        fused_y = (
            old_y * old_count + float(position[1])
        ) / new_count

        fused_z = (
            old_z * old_count + float(position[2])
        ) / new_count

        fused_embedding = (
            old_embedding * old_count + new_embedding
        ) / new_count

        fused_embedding = normalize_embedding(
            fused_embedding
        )

        cur.execute(
            """
            UPDATE semantic_objects
            SET
                map_x = %s,
                map_y = %s,
                map_z = %s,
                observation_count = %s,
                mean_embedding = %s,
                last_seen_ns = %s
            WHERE object_id = %s
            """,
            (
                fused_x,
                fused_y,
                fused_z,
                new_count,
                str(fused_embedding.tolist()),
                seen_at_ns,
                object_id,
            ),
        )

        return object_id

    def insert_observation(
        object_id,
        seen_at_ns,
        robot_pose,
        camera_pose,
        position,
        bbox,
        confidence,
        embedding,
    ):
        """Store one detection as evidence for a semantic object."""

        dx = float(position[0]) - float(camera_pose["x"])
        dy = float(position[1]) - float(camera_pose["y"])
        dz = float(position[2]) - float(camera_pose["z"])

        # Horizontal map-plane range.
        range_m = math.hypot(dx, dy)

        # Bearing convention:
        # zero = camera/robot forward direction
        # positive = counterclockwise (left) in the map plane.
        absolute_bearing = math.atan2(dy, dx)
        bearing_rad = (
            absolute_bearing - float(robot_pose["yaw"])
        )

        # Wrap bearing to [-pi, pi].
        bearing_rad = math.atan2(
            math.sin(bearing_rad),
            math.cos(bearing_rad),
        )

        cur.execute(
            """
            INSERT INTO object_observations
            (
                object_id,
                seen_at_ns,
                map_x,
                map_y,
                map_yaw,
                camera_x,
                camera_y,
                camera_z,
                camera_qx,
                camera_qy,
                camera_qz,
                camera_qw,
                bearing_rad,
                range_m,
                bbox_xmin,
                bbox_ymin,
                bbox_xmax,
                bbox_ymax,
                confidence,
                embedding
            )
            VALUES
            (
                %s, %s,
                %s, %s, %s,
                %s, %s, %s,
                %s, %s, %s, %s,
                %s, %s,
                %s, %s, %s, %s,
                %s, %s
            )
            """,
            (
                object_id,
                seen_at_ns,
                float(robot_pose["x"]),
                float(robot_pose["y"]),
                float(robot_pose["yaw"]),
                float(camera_pose["x"]),
                float(camera_pose["y"]),
                float(camera_pose["z"]),
                float(camera_pose["qx"]),
                float(camera_pose["qy"]),
                float(camera_pose["qz"]),
                float(camera_pose["qw"]),
                bearing_rad,
                range_m,
                int(bbox[0]),
                int(bbox[1]),
                int(bbox[2]),
                int(bbox[3]),
                float(confidence),
                str(embedding.tolist()),
            ),
        )

    created_count = 0
    merged_count = 0
    observation_count = 0

    def detection_callback(sample):
        nonlocal created_count
        nonlocal merged_count
        nonlocal observation_count

        try:
            msg = json.loads(
                bytes(sample.payload).decode("utf-8")
            )
        except Exception as exc:
            print(f"JSON decode error: {exc}")
            return

        if not isinstance(msg, dict):
            print("Ignoring unsupported detection message.")
            return

        robot_pose = msg.get("robot_pose")
        camera_pose = msg.get("camera_pose")
        detections = msg.get("detections") or []

        if robot_pose is None:
            print("Skipping message: missing robot_pose.")
            return

        if camera_pose is None:
            print("Skipping message: missing camera_pose.")
            return

        try:
            seen_at_ns = ros_time_to_ns(msg["timestamp"])
        except Exception as exc:
            print(f"Skipping message: invalid timestamp: {exc}")
            return

        run_id = str(msg.get("run_id", "unknown"))
        keyframe_id = msg.get("frame_keyframe_id")

        if keyframe_id is None:
            print("Skipping message: missing keyframe_id.")
            return

        try:
            cur.execute(
                '''
                INSERT INTO keyframes (
                    run_id,
                    keyframe_id,
                    seen_at_ns,
                    robot_map_x,
                    robot_map_y,
                    robot_map_yaw,
                    detection_count
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (run_id, keyframe_id) DO NOTHING
                ''',
                (
                    run_id,
                    int(keyframe_id),
                    int(seen_at_ns),
                    float(robot_pose["x"]),
                    float(robot_pose["y"]),
                    float(robot_pose["yaw"]),
                    len(detections),
                ),
            )
            conn.commit()
        except Exception as exc:
            conn.rollback()
            print(f"Keyframe database error: {exc}")
            return

        for det in detections:
            try:
                class_name = det.get(
                    "class_name",
                    det.get("class"),
                )

                position = det.get("position")
                bbox = det.get("bbox")
                confidence = det.get("confidence")
                encoded_embedding = det.get("embedding")

                if not class_name:
                    raise ValueError("missing class name")

                if position is None or len(position) != 3:
                    raise ValueError(
                        "missing/invalid map position"
                    )

                if bbox is None or len(bbox) != 4:
                    raise ValueError(
                        "missing/invalid bounding box"
                    )

                if confidence is None:
                    raise ValueError("missing confidence")

                if not encoded_embedding:
                    raise ValueError("missing embedding")

                embedding = decode_embedding(
                    encoded_embedding
                )

                candidates = find_candidates(
                    class_name,
                    float(position[0]),
                    float(position[1]),
                )

                candidate = choose_candidate(
                    candidates,
                    embedding,
                )

                if candidate is None:
                    object_id = create_semantic_object(
                        class_name,
                        position,
                        embedding,
                        seen_at_ns,
                    )

                    created_count += 1
                    action = "CREATED"

                else:
                    object_id = merge_semantic_object(
                        candidate,
                        position,
                        embedding,
                        seen_at_ns,
                    )

                    merged_count += 1
                    action = "MERGED"

                insert_observation(
                    object_id,
                    seen_at_ns,
                    robot_pose,
                    camera_pose,
                    position,
                    bbox,
                    confidence,
                    embedding,
                )

                conn.commit()
                observation_count += 1

                print(
                    f"{action} object {object_id}: "
                    f"{class_name} "
                    f"({len(candidates)} candidate(s))"
                )

            except Exception as exc:
                conn.rollback()

                print(
                    f"Failed semantic ingest for "
                    f"{det.get('det_id', 'unknown')}: "
                    f"{exc}"
                )

    session = zenoh.open(zenoh.Config())

    subscriber = session.declare_subscriber(
        args.key,
        detection_callback,
    )

    print(f"Subscribed to: {args.key}")
    print(
        "Assignment 2 semantic association worker running. "
        "Press Ctrl+C to stop."
    )

    try:
        while True:
            time.sleep(1.0)

    except KeyboardInterrupt:
        print("\nStopping semantic association worker...")

    finally:
        subscriber.undeclare()
        session.close()
        cur.close()
        conn.close()

        print(
            f"Shutdown. Created objects: {created_count}, "
            f"merged observations: {merged_count}, "
            f"stored observations: {observation_count}"
        )


if __name__ == "__main__":
    main()
