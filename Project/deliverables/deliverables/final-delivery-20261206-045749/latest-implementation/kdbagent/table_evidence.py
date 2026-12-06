"""Local table evidence discovery.

A numerical cell is documentary evidence, not an
independently validated scientific result.
"""

from dataclasses import dataclass, asdict
from decimal import Decimal
import hashlib
import json
import math
import re


NUMBER = re.compile(
    r"^\s*"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)"
    r"(?:[eE][+-]?\d+)?)"
    r"\s*(%)?\s*$"
)


@dataclass(frozen=True)
class TableCellEvidence:

    document_sha256: str
    page: int
    table: int
    row: int
    column: int
    bbox: tuple
    text: str
    value: str
    explicit_unit: str | None
    extraction_strategy: str

    @property
    def evidence_id(self):

        payload = json.dumps(
            asdict(self),
            sort_keys=True,
        ).encode()

        return hashlib.sha256(payload).hexdigest()


def parse_numeric_cell(text):

    if not isinstance(text, str):
        return None

    match = NUMBER.fullmatch(text)

    if not match:
        return None

    value = Decimal(match.group(1))

    if not value.is_finite():
        return None

    return (
        str(value),
        "percent" if match.group(2) else None,
    )


def valid_bbox(bbox):

    if bbox is None or len(bbox) != 4:
        return False

    x0, top, x1, bottom = bbox

    return (
        all(math.isfinite(v) for v in bbox)
        and x1 > x0
        and bottom > top
    )


def extract_table_cells(
    page,
    page_number,
    document_sha256,
    strategy="lines",
):

    settings = {
        "vertical_strategy": strategy,
        "horizontal_strategy": strategy,
    }

    tables = page.find_tables(settings)

    evidence = []
    layouts = []

    for table_index, table in enumerate(tables, 1):

        matrix = table.extract()

        rows = table.rows

        if len(matrix) != len(rows):
            raise ValueError("Table row mismatch")

        layout = {
            "page": page_number,
            "table": table_index,
            "strategy": strategy,
            "bbox": list(table.bbox),
            "rows": [],
        }

        for row_index, (texts, row) in enumerate(
            zip(matrix, rows)
        ):

            if len(texts) != len(row.cells):
                raise ValueError("Table column mismatch")

            row_layout = []

            for column_index, (text, bbox) in enumerate(
                zip(texts, row.cells)
            ):

                row_layout.append({
                    "column": column_index,
                    "text": text,
                    "bbox": list(bbox) if bbox else None,
                })

                parsed = parse_numeric_cell(text)

                if parsed is None or not valid_bbox(bbox):
                    continue

                value, unit = parsed

                evidence.append(
                    TableCellEvidence(
                        document_sha256=document_sha256,
                        page=page_number,
                        table=table_index,
                        row=row_index,
                        column=column_index,
                        bbox=tuple(bbox),
                        text=text,
                        value=value,
                        explicit_unit=unit,
                        extraction_strategy=strategy,
                    )
                )

            layout["rows"].append({
                "row": row_index,
                "cells": row_layout,
            })

        layouts.append(layout)

    return evidence, layouts


def unique_evidence(records):

    seen = set()
    retained = []

    for record in records:

        identity = record.evidence_id

        if identity not in seen:
            seen.add(identity)
            retained.append(record)

    return retained
