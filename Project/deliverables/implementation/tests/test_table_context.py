import pytest

from kdbagent.table_context import (
    associate_context,
    detect_terms,
    group_physical_duplicates,
    UNIT_PATTERNS,
    METRIC_PATTERNS,
)


def record():

    return {
        "document_sha256": "a" * 64,
        "evidence_id": "synthetic-1",
        "page": 1,
        "table": 1,
        "row": 1,
        "column": 1,
        "bbox": [50, 20, 100, 40],
        "value": "75",
        "extraction_strategy": "lines",
    }


def layout():

    return {
        "page": 1,
        "table": 1,
        "strategy": "lines",
        "rows": [
            {
                "row": 0,
                "cells": [
                    {
                        "column": 0,
                        "text": "Model",
                        "bbox": [0, 0, 50, 20],
                    },
                    {
                        "column": 1,
                        "text": "Success rate (%)",
                        "bbox": [50, 0, 100, 20],
                    },
                ],
            },
            {
                "row": 1,
                "cells": [
                    {
                        "column": 0,
                        "text": "SyntheticModel",
                        "bbox": [0, 20, 50, 40],
                    },
                    {
                        "column": 1,
                        "text": "75",
                        "bbox": [50, 20, 100, 40],
                    },
                ],
            },
        ],
    }


def test_row_context():

    result = associate_context(record(), layout())

    assert result["row_context"][0]["text"] == (
        "SyntheticModel"
    )


def test_column_context():

    result = associate_context(record(), layout())

    assert result["possible_column_headers"][0]["text"] == (
        "Success rate (%)"
    )


def test_explicit_header_unit():

    result = associate_context(record(), layout())

    assert result["unit_candidates"][0]["unit"] == (
        "percent"
    )


def test_header_metric():

    result = associate_context(record(), layout())

    assert result["metric_candidates"][0]["metric"] == (
        "success rate"
    )


def test_no_inferred_unit():

    data = layout()

    data["rows"][0]["cells"][1]["text"] = (
        "Success rate"
    )

    result = associate_context(record(), data)

    assert result["unit_candidates"] == []


def test_mismatched_table():

    data = layout()
    data["table"] = 2

    with pytest.raises(ValueError):
        associate_context(record(), data)


def test_multiple_units_retained():

    assert detect_terms(
        "Latency in milliseconds or seconds",
        UNIT_PATTERNS,
    ) == ["milliseconds", "seconds"]


def test_multiple_metrics_retained():

    assert detect_terms(
        "Accuracy and success rate",
        METRIC_PATTERNS,
    ) == ["accuracy", "success rate"]


def test_physical_duplicate():

    first = record()

    second = {
        **first,
        "evidence_id": "synthetic-2",
        "extraction_strategy": "text",
    }

    groups = group_physical_duplicates(
        [first, second]
    )

    assert len(groups) == 1
    assert len(groups[0]) == 2


def test_distinct_physical_cells():

    first = record()

    second = {
        **first,
        "evidence_id": "synthetic-2",
        "bbox": [50, 40, 100, 60],
    }

    assert len(
        group_physical_duplicates(
            [first, second]
        )
    ) == 2


def test_no_automatic_scientific_acceptance():

    result = associate_context(record(), layout())

    assert result["scientific_acceptance"] == (
        "NOT_EVALUATED"
    )
