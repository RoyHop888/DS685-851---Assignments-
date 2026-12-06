from decimal import Decimal

import pytest

from kdbagent.scientific_rules import (
    ScientificReferenceContext,
    _span_distance,
    _spans_overlap,
    _containing_clause_span,
    _screen_entity_measurement_candidates,
)

from kdbagent.scientific_validation import (
    ScientificValidationError,
)


def context(*models):
    return ScientificReferenceContext.build(
        {"model": set(models)}
    )


def screen(
    evidence,
    value="85",
    target="Model-A",
    models=("Model-A", "Model-B"),
    window=100,
):
    return _screen_entity_measurement_candidates(
        target,
        Decimal(value),
        evidence,
        context(*models),
        window,
    )


@pytest.mark.parametrize(
    "first,second,expected",
    [
        ((0, 5), (10, 15), 5),
        ((10, 15), (0, 5), 5),
        ((0, 10), (5, 15), 0),
        ((0, 20), (5, 10), 0),
        ((0, 5), (5, 10), 0),
        ((0, 5), (0, 5), 0),
    ],
)
def test_interval_distance(first, second, expected):
    assert _span_distance(first, second) == expected


@pytest.mark.parametrize(
    "span",
    [
        (-1, 5),
        (5, 5),
        (10, 5),
        (True, 5),
        (1.5, 5),
    ],
)
def test_invalid_interval(span):
    with pytest.raises(ScientificValidationError):
        _span_distance(span, (0, 10))


def test_overlapping_intervals():
    assert _spans_overlap((0, 10), (5, 15))


def test_adjacent_intervals_do_not_overlap():
    assert not _spans_overlap((0, 5), (5, 10))


def test_decimal_safe_clause():
    evidence = (
        "Model-A achieved 85.5%; "
        "Model-B achieved 92.3%."
    )

    start = evidence.index("85.5")

    clause = _containing_clause_span(
        evidence,
        (start, start + 4),
    )

    assert clause is not None

    text = evidence[clause[0]:clause[1]]

    assert "85.5" in text
    assert "92.3" not in text


def test_correct_candidate():
    result = screen("Model-A achieved 85%.")

    assert result is not None
    assert result[2] == "85"


def test_decimal_equivalence():
    result = screen("Model-A achieved 85.00%.")

    assert result is not None
    assert result[2] == "85.00"


def test_wrong_value():
    assert screen("Model-A achieved 92%.") is None


def test_wrong_entity():
    assert screen("Model-B achieved 85%.") is None


def test_cross_clause_association():
    assert screen(
        "Model-A achieved 92%; "
        "Model-B achieved 85%."
    ) is None


def test_closer_competing_entity():
    assert screen(
        "Model-A was compared with Model-B 85%."
    ) is None


def test_equal_distance_competing_entity():
    assert screen(
        "Model-A 85 Model-B."
    ) is None


def test_multiple_candidate_measurements():
    assert screen(
        "Model-A achieved 85% and 85%."
    ) is None


def test_missing_target_reference():
    assert screen(
        "Model-A achieved 85%.",
        models=("Model-B",),
    ) is None


def test_entity_prefix_rejection():
    assert screen(
        "Model-A-extra achieved 85%."
    ) is None


def test_association_window():
    assert screen(
        "Model-A achieved 85%.",
        window=1,
    ) is None


def test_missing_reference_context():
    with pytest.raises(ScientificValidationError):

        _screen_entity_measurement_candidates(
            "Model-A",
            Decimal("85"),
            "Model-A achieved 85%.",
            None,
        )


def test_invalid_association_window():
    with pytest.raises(ScientificValidationError):

        screen(
            "Model-A achieved 85%.",
            window=-1,
        )


def test_nonfinite_value_rejected():
    with pytest.raises(ScientificValidationError):

        screen(
            "Model-A achieved 85%.",
            value="NaN",
        )
