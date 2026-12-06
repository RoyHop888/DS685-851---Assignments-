from dataclasses import replace
from types import SimpleNamespace

import pytest

from kdbagent.table_evidence import (
    TableCellEvidence,
    parse_numeric_cell,
    valid_bbox,
    extract_table_cells,
    unique_evidence,
)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("75.5%", ("75.5", "percent")),
        ("0", ("0", None)),
        ("-1.25", ("-1.25", None)),
        ("0.85", ("0.85", None)),
        (" 42 ", ("42", None)),
        ("1e-3", ("0.001", None)),
    ],
)
def test_numeric_cells(text, expected):
    assert parse_numeric_cell(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        None,
        "",
        "Model A",
        "75 +/- 2",
        "10-20",
        "NaN",
        "inf",
        "75 80",
        "Table 1",
    ],
)
def test_ambiguous_cells_rejected(text):
    assert parse_numeric_cell(text) is None


def test_bbox_validation():

    assert valid_bbox((1, 2, 3, 4))
    assert not valid_bbox((1, 2, 1, 4))
    assert not valid_bbox(None)


def example():

    return TableCellEvidence(
        document_sha256="a" * 64,
        page=1,
        table=1,
        row=1,
        column=1,
        bbox=(10, 10, 20, 20),
        text="75%",
        value="75",
        explicit_unit="percent",
        extraction_strategy="lines",
    )


def test_stable_identity():

    assert example().evidence_id == example().evidence_id


def test_distinct_cells():

    first = example()
    second = replace(first, column=2)

    assert first.evidence_id != second.evidence_id


def test_exact_duplicates():

    assert len(unique_evidence([example(), example()])) == 1


def test_table_associations():

    table = SimpleNamespace(
        bbox=(0, 0, 100, 40),
        rows=[
            SimpleNamespace(
                cells=[
                    (0, 0, 50, 20),
                    (50, 0, 100, 20),
                ]
            ),
            SimpleNamespace(
                cells=[
                    (0, 20, 50, 40),
                    (50, 20, 100, 40),
                ]
            ),
        ],
        extract=lambda: [
            ["Model", "Accuracy"],
            ["SyntheticModel", "75%"],
        ],
    )

    page = SimpleNamespace(
        find_tables=lambda settings: [table]
    )

    records, layouts = extract_table_cells(
        page, 1, "a" * 64
    )

    assert len(records) == 1
    assert records[0].row == 1
    assert records[0].column == 1
    assert records[0].value == "75"

    assert layouts[0]["rows"][0]["cells"][1]["text"] == "Accuracy"

    assert layouts[0]["rows"][1]["cells"][0]["text"] == "SyntheticModel"


def test_missing_unit_not_inferred():

    assert parse_numeric_cell("0.75") == (
        "0.75", None
    )
