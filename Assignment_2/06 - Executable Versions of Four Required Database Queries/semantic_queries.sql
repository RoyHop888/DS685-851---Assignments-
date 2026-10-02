-- Assignment 2 - Task 5 Semantic Database Queries

-- QUERY 1:
-- Nearest semantic object of a requested class to a specified (x, y).
-- Parameters: class_name, query_x, query_y
PREPARE nearest_object(text, double precision, double precision) AS
SELECT
    object_id,
    class_name,
    map_x,
    map_y,
    map_z,
    observation_count,
    sqrt(power(map_x - $2, 2) + power(map_y - $3, 2)) AS distance_m
FROM semantic_objects
WHERE class_name = $1
ORDER BY distance_m
LIMIT 1;


-- QUERY 2:
-- All semantic objects inside a specified rectangular map region.
-- Parameters: min_x, max_x, min_y, max_y
PREPARE objects_in_region(
    double precision,
    double precision,
    double precision,
    double precision
) AS
SELECT
    object_id,
    class_name,
    map_x,
    map_y,
    map_z,
    observation_count
FROM semantic_objects
WHERE map_x BETWEEN $1 AND $2
  AND map_y BETWEEN $3 AND $4
ORDER BY object_id;


-- QUERY 3:
-- Histogram/count of stored semantic objects by class.
SELECT
    class_name,
    COUNT(*) AS object_count
FROM semantic_objects
GROUP BY class_name
ORDER BY object_count DESC, class_name;


-- QUERY 4:
-- All robot poses/observations from which a specified semantic object was seen.
-- Parameter: object_id
PREPARE observations_for_object(bigint) AS
SELECT
    observation_id,
    object_id,
    seen_at_ns,
    map_x AS robot_x,
    map_y AS robot_y,
    map_yaw AS robot_yaw,
    camera_x,
    camera_y,
    camera_z,
    bearing_rad,
    range_m,
    confidence
FROM object_observations
WHERE object_id = $1
ORDER BY seen_at_ns;
