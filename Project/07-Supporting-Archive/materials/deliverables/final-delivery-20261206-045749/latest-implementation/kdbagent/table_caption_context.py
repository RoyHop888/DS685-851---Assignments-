"""Discover possible table-caption evidence locally.

Caption proximity is not proof of scientific association.
"""

import re

from .table_context import (
    detect_terms,
    UNIT_PATTERNS,
    METRIC_PATTERNS,
)


CAPTION = re.compile(
    r"^\s*(?:table|tab\.)\s+"
    r"[A-Za-z]?\d+(?:\.\d+)*"
    r"\s*[:.\-]?",
    re.I,
)


def horizontal_overlap(first, second):

    overlap = max(
        0.0,
        min(first[2], second[2])
        - max(first[0], second[0]),
    )

    width = min(
        first[2] - first[0],
        second[2] - second[0],
    )

    return overlap / width if width > 0 else 0.0


def vertical_distance(first, second):

    return max(
        0.0,
        first[1] - second[3],
        second[1] - first[3],
    )


def find_caption_candidates(
    table_bbox,
    lines,
    max_distance=120.0,
):

    candidates = []

    for line in lines:

        text = line["text"]
        bbox = line["bbox"]

        if not CAPTION.match(text):
            continue

        # Require the caption line to be outside
        # the detected table's vertical interior.
        outside = (
            bbox[3] <= table_bbox[1]
            or bbox[1] >= table_bbox[3]
        )

        if not outside:
            continue

        distance = vertical_distance(
            table_bbox, bbox
        )

        overlap = horizontal_overlap(
            table_bbox, bbox
        )

        if distance > max_distance:
            continue

        if overlap < 0.5:
            continue

        candidates.append({
            "text": text,
            "bbox": bbox,
            "distance": distance,
            "horizontal_overlap": overlap,
            "metrics": detect_terms(
                text, METRIC_PATTERNS
            ),
            "units": detect_terms(
                text, UNIT_PATTERNS
            ),
        })

    return sorted(
        candidates,
        key=lambda item: item["distance"],
    )


def page_lines(page):

    records = []

    for line in page.extract_text_lines(
        layout=False,
        strip=True,
        return_chars=False,
    ):

        records.append({
            "text": line["text"],
            "bbox": [
                line["x0"],
                line["top"],
                line["x1"],
                line["bottom"],
            ],
        })

    return records


def associate_caption_context(layout, lines):

    candidates = find_caption_candidates(
        layout["bbox"],
        lines,
    )

    return {
        "page": layout["page"],
        "table": layout["table"],
        "strategy": layout["strategy"],
        "caption_candidates": candidates,
        "caption_ambiguity": len(candidates) > 1,
        "scientific_acceptance": "NOT_EVALUATED",
    }
