import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def load_csv(path, required_columns):
    df = pd.read_csv(path)

    missing = set(required_columns) - set(df.columns)
    if missing:
        raise ValueError(
            f"{path} is missing required columns: {sorted(missing)}"
        )

    return df


def greedy_match(gt_class, pred_class, tolerance):
    """
    One-to-one greedy matching between ground-truth and predicted objects
    of the SAME semantic class using horizontal (x, y) Euclidean distance.
    """

    candidates = []

    for gt_idx, gt in gt_class.iterrows():
        for pred_idx, pred in pred_class.iterrows():
            distance = np.hypot(
                float(gt["x"]) - float(pred["x"]),
                float(gt["y"]) - float(pred["y"]),
            )

            if distance <= tolerance:
                candidates.append((distance, gt_idx, pred_idx))

    candidates.sort(key=lambda item: item[0])

    matched_gt = set()
    matched_pred = set()
    matches = []

    for distance, gt_idx, pred_idx in candidates:
        if gt_idx in matched_gt or pred_idx in matched_pred:
            continue

        matched_gt.add(gt_idx)
        matched_pred.add(pred_idx)

        matches.append(
            {
                "gt_index": gt_idx,
                "pred_index": pred_idx,
                "distance_m": distance,
            }
        )

    return matches, matched_gt, matched_pred


def evaluate(ground_truth, predictions, tolerance):
    classes = sorted(
        set(ground_truth["class"].dropna())
        | set(predictions["class"].dropna())
    )

    summary_rows = []
    match_rows = []

    total_gt = 0
    total_pred = 0
    total_tp = 0

    for class_name in classes:
        gt_class = ground_truth[
            ground_truth["class"] == class_name
        ]

        pred_class = predictions[
            predictions["class"] == class_name
        ]

        matches, matched_gt, matched_pred = greedy_match(
            gt_class,
            pred_class,
            tolerance,
        )

        gt_count = len(gt_class)
        pred_count = len(pred_class)
        tp = len(matches)

        false_positive = pred_count - tp
        missed = gt_count - tp

        precision = tp / pred_count if pred_count else 0.0
        recall = tp / gt_count if gt_count else 0.0

        # Extra stored semantic objects beyond the number of matched
        # physical instances. These are reported as duplicate/FP objects.
        duplicate_objects = max(0, pred_count - tp)

        for match in matches:
            gt = ground_truth.loc[match["gt_index"]]
            pred = predictions.loc[match["pred_index"]]

            match_rows.append(
                {
                    "class": class_name,
                    "instance_id": gt["instance_id"],
                    "object_id": pred["object_id"],
                    "gt_x": gt["x"],
                    "gt_y": gt["y"],
                    "pred_x": pred["x"],
                    "pred_y": pred["y"],
                    "distance_m": match["distance_m"],
                }
            )

        summary_rows.append(
            {
                "class": class_name,
                "ground_truth_instances": gt_count,
                "stored_semantic_objects": pred_count,
                "correct_matches": tp,
                "false_positive_or_duplicate_objects": false_positive,
                "missed_ground_truth_instances": missed,
                "precision": precision,
                "recall_detection_rate": recall,
                "duplicate_rate": (
                    duplicate_objects / pred_count
                    if pred_count
                    else 0.0
                ),
            }
        )

        total_gt += gt_count
        total_pred += pred_count
        total_tp += tp

    total_fp = total_pred - total_tp
    total_missed = total_gt - total_tp

    overall_precision = (
        total_tp / total_pred if total_pred else 0.0
    )

    overall_recall = (
        total_tp / total_gt if total_gt else 0.0
    )

    overall_duplicate_rate = (
        total_fp / total_pred if total_pred else 0.0
    )

    overall = pd.DataFrame(
        [
            {
                "matching_tolerance_m": tolerance,
                "ground_truth_instances": total_gt,
                "stored_semantic_objects": total_pred,
                "correct_matches": total_tp,
                "false_positive_or_duplicate_objects": total_fp,
                "missed_ground_truth_instances": total_missed,
                "precision": overall_precision,
                "recall_detection_rate": overall_recall,
                "duplicate_rate": overall_duplicate_rate,
            }
        ]
    )

    return (
        pd.DataFrame(summary_rows),
        pd.DataFrame(match_rows),
        overall,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate semantic map objects against Gazebo ground truth."
    )

    parser.add_argument(
        "--ground-truth",
        default="ground_truth.csv",
        help="Ground-truth CSV.",
    )

    parser.add_argument(
        "--predictions",
        default="semantic_objects_final.csv",
        help="CSV exported from the semantic_objects database table.",
    )

    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.75,
        help="Maximum horizontal matching distance in meters.",
    )

    parser.add_argument(
        "--output-dir",
        default="results",
        help="Directory for evaluation results.",
    )

    args = parser.parse_args()

    gt = load_csv(
        args.ground_truth,
        ["instance_id", "class", "x", "y"],
    )

    predictions = load_csv(
        args.predictions,
        ["object_id", "class", "x", "y"],
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    class_summary, matches, overall = evaluate(
        gt,
        predictions,
        args.tolerance,
    )

    class_summary.to_csv(
        output_dir / "evaluation_by_class.csv",
        index=False,
    )

    matches.to_csv(
        output_dir / "ground_truth_matches.csv",
        index=False,
    )

    overall.to_csv(
        output_dir / "evaluation_overall.csv",
        index=False,
    )

    print("\n=== OVERALL EVALUATION ===")
    print(overall.to_string(index=False))

    print("\n=== PER-CLASS EVALUATION ===")
    print(class_summary.to_string(index=False))

    print(
        f"\nSaved evaluation results to: "
        f"{output_dir.resolve()}"
    )


if __name__ == "__main__":
    main()