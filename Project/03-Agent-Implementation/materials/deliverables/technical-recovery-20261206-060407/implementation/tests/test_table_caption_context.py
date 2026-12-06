from kdbagent.table_caption_context import (
    find_caption_candidates,
    horizontal_overlap,
    associate_caption_context,
)


TABLE = [0, 100, 200, 200]


def line(text, bbox):

    return {
        "text": text,
        "bbox": bbox,
    }


def test_caption_above():

    records = find_caption_candidates(
        TABLE,
        [
            line(
                "Table 1: Accuracy (%)",
                [0, 80, 200, 90],
            )
        ],
    )

    assert len(records) == 1
    assert records[0]["metrics"] == ["accuracy"]
    assert records[0]["units"] == ["percent"]


def test_caption_below():

    records = find_caption_candidates(
        TABLE,
        [
            line(
                "Table 2: Success rate (%)",
                [0, 210, 200, 220],
            )
        ],
    )

    assert len(records) == 1


def test_distant_caption_rejected():

    assert find_caption_candidates(
        TABLE,
        [
            line(
                "Table 1: Accuracy (%)",
                [0, 400, 200, 410],
            )
        ],
    ) == []


def test_unrelated_column_rejected():

    assert find_caption_candidates(
        TABLE,
        [
            line(
                "Table 1: Accuracy (%)",
                [300, 80, 500, 90],
            )
        ],
    ) == []


def test_interior_caption_rejected():

    assert find_caption_candidates(
        TABLE,
        [
            line(
                "Table 1: Accuracy (%)",
                [0, 120, 200, 130],
            )
        ],
    ) == []


def test_ordinary_text_not_caption():

    assert find_caption_candidates(
        TABLE,
        [
            line(
                "Accuracy was measured.",
                [0, 80, 200, 90],
            )
        ],
    ) == []


def test_missing_unit_not_inferred():

    records = find_caption_candidates(
        TABLE,
        [
            line(
                "Table 1: Accuracy",
                [0, 80, 200, 90],
            )
        ],
    )

    assert records[0]["units"] == []


def test_ambiguous_captions_retained():

    result = associate_caption_context(
        {
            "page": 1,
            "table": 1,
            "strategy": "lines",
            "bbox": TABLE,
        },
        [
            line(
                "Table 1: Accuracy",
                [0, 80, 200, 90],
            ),
            line(
                "Table 2: Latency",
                [0, 210, 200, 220],
            ),
        ],
    )

    assert result["caption_ambiguity"]
    assert len(result["caption_candidates"]) == 2


def test_overlap():

    assert horizontal_overlap(
        [0, 0, 100, 10],
        [50, 0, 150, 10],
    ) == 0.5


def test_no_automatic_acceptance():

    result = associate_caption_context(
        {
            "page": 1,
            "table": 1,
            "strategy": "lines",
            "bbox": TABLE,
        },
        [],
    )

    assert result["scientific_acceptance"] == (
        "NOT_EVALUATED"
    )
