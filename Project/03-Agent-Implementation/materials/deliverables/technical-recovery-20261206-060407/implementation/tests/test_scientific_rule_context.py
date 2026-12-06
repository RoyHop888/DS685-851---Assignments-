import pytest

from kdbagent.scientific_rules import (
    ScientificReferenceContext,
    _extract_local_clause,
    _validate_typed_reference,
)

from kdbagent.scientific_validation import (
    ScientificValidationError,
)


def make_context():
    return ScientificReferenceContext.build(
        {
            "model": {"Sample-A"},
            "dataset": {"Sample-B"},
            "benchmark": {"Sample-C"},
        }
    )


def test_existing_model_reference():
    result = _validate_typed_reference(
        make_context(),
        "model",
        "Sample-A",
    )
    assert result.accepted


def test_existing_dataset_reference():
    result = _validate_typed_reference(
        make_context(),
        "dataset",
        "Sample-B",
    )
    assert result.accepted


def test_existing_benchmark_reference():
    result = _validate_typed_reference(
        make_context(),
        "benchmark",
        "Sample-C",
    )
    assert result.accepted


def test_unknown_reference_rejected():
    result = _validate_typed_reference(
        make_context(),
        "model",
        "Unknown",
    )
    assert not result.accepted


def test_wrong_reference_type_rejected():
    result = _validate_typed_reference(
        make_context(),
        "model",
        "Sample-B",
    )
    assert not result.accepted


def test_reference_case_normalization():
    result = _validate_typed_reference(
        make_context(),
        "MODEL",
        "sample-a",
    )
    assert result.accepted


def test_reference_context_is_immutable():
    context = make_context()

    with pytest.raises(TypeError):
        context.entities["model"] = frozenset()


def test_reference_context_copies_input():
    source = {"model": {"Sample-A"}}

    context = ScientificReferenceContext.build(source)

    source["model"].add("Sample-B")

    assert not context.contains(
        "model",
        "Sample-B",
    )


def test_missing_reference_name_rejected():
    result = _validate_typed_reference(
        make_context(),
        "model",
        "",
    )
    assert not result.accepted


def test_string_reference_collection_rejected():
    with pytest.raises(ScientificValidationError):
        ScientificReferenceContext.build(
            {"model": "Sample-A"}
        )


def test_duplicate_reference_category_rejected():
    with pytest.raises(ScientificValidationError):
        ScientificReferenceContext.build(
            {
                "model": {"Sample-A"},
                "MODEL": {"Sample-B"},
            }
        )


def test_decimal_safe_first_clause():
    evidence = (
        "Sample-A measured 85.5 units; "
        "Sample-B measured 92.3 units."
    )

    clause = _extract_local_clause(
        evidence,
        evidence.index("85.5"),
    )

    assert "85.5" in clause
    assert "92.3" not in clause


def test_decimal_safe_second_clause():
    evidence = (
        "Sample-A measured 85.5 units; "
        "Sample-B measured 92.3 units."
    )

    clause = _extract_local_clause(
        evidence,
        evidence.index("92.3"),
    )

    assert "92.3" in clause
    assert "85.5" not in clause


@pytest.mark.parametrize(
    "anchor",
    [-1, 100, True, 1.5],
)
def test_invalid_clause_anchor_rejected(anchor):
    with pytest.raises(ScientificValidationError):
        _extract_local_clause(
            "Sample-A measured 85 units.",
            anchor,
        )
