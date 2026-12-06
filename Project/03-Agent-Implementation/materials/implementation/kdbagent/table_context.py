"""Associate numerical cells with possible local context.

Geometric association is not scientific entailment.
All associations remain untrusted until validated.
"""

import re
from collections import defaultdict


UNIT_PATTERNS = {
    "percent": re.compile(
        r"%|\bpercent(?:age)?\b",
        re.I,
    ),
    "milliseconds": re.compile(
        r"\b(?:ms|msec|milliseconds?)\b",
        re.I,
    ),
    "seconds": re.compile(
        r"\b(?:sec|seconds?)\b",
        re.I,
    ),
    "ratio": re.compile(
        r"\bratio\b",
        re.I,
    ),
    "dimensionless": re.compile(
        r"\b(?:dimensionless|unitless)\b",
        re.I,
    ),
}


METRIC_PATTERNS = {
    "success rate": re.compile(
        r"\bsuccess[\s-]+rate\b",
        re.I,
    ),
    "accuracy": re.compile(
        r"\baccuracy\b",
        re.I,
    ),
    "latency": re.compile(
        r"\blatency\b",
        re.I,
    ),
    "f1": re.compile(
        r"\bf1(?:[\s-]+score)?\b",
        re.I,
    ),
    "perplexity": re.compile(
        r"\bperplexity\b",
        re.I,
    ),
    "loss": re.compile(
        r"\bloss\b",
        re.I,
    ),
}


def detect_terms(text, patterns):

    return sorted(
        name
        for name, pattern in patterns.items()
        if pattern.search(text or "")
    )


def layout_key(record):

    return (
        record["page"],
        record["table"],
        record.get(
            "strategy",
            record.get("extraction_strategy"),
        ),
    )


def associate_context(record, layout):

    if layout_key(record) != layout_key(layout):
        raise ValueError("Mismatched table identity")

    row_number = record["row"]
    column_number = record["column"]

    row_context = []
    column_context = []

    for row in layout["rows"]:

        for cell in row["cells"]:

            text = cell.get("text")
            bbox = cell.get("bbox")

            if not text or not bbox:
                continue

            item = {
                "row": row["row"],
                "column": cell["column"],
                "text": text,
                "bbox": bbox,
            }

            if (
                row["row"] == row_number
                and cell["column"] < column_number
            ):
                row_context.append(item)

            if (
                row["row"] < row_number
                and cell["column"] == column_number
            ):
                column_context.append(item)

    # Earlier same-column cells are possible headers,
    # not confirmed headers. Do not assume that the
    # nearest preceding cell defines the measurement.

    units = []
    metrics = []

    for cell in column_context:

        for unit in detect_terms(
            cell["text"], UNIT_PATTERNS
        ):
            units.append({
                "unit": unit,
                "evidence": cell,
            })

        for metric in detect_terms(
            cell["text"], METRIC_PATTERNS
        ):
            metrics.append({
                "metric": metric,
                "evidence": cell,
            })

    return {
        "evidence_id": record["evidence_id"],
        "page": record["page"],
        "table": record["table"],
        "strategy": record["extraction_strategy"],
        "row": row_number,
        "column": column_number,
        "row_context": row_context,
        "possible_column_headers": column_context,
        "unit_candidates": units,
        "metric_candidates": metrics,
        "scientific_acceptance": "NOT_EVALUATED",
    }


def physical_key(record):

    # Exact physical identity only. Near-overlapping
    # regions require additional geometric validation.

    return (
        record["document_sha256"],
        record["page"],
        tuple(record["bbox"]),
        record["value"],
    )


def group_physical_duplicates(records):

    groups = defaultdict(list)

    for record in records:
        groups[physical_key(record)].append(
            record["evidence_id"]
        )

    return list(groups.values())
