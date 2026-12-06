"""Regression tests for structural correction utilities.

All examples are fictional.
"""

from decimal import Decimal

import pytest

from kdbagent.domain_validation import (
    normalize_fact,
    resolve_evidence_text,
    validate_category_fields,
    normalize_explicit_unit,
    normalize_percentage_measurement,
    normalize_latency_measurement,
    normalize_optional_reference,
    validate_lower_bound,
    validate_fact,
)

from kdbagent.scientific_validation import (
    ScientificValidationError,
)


def sample_fact(**changes):

    fact = {
        "entity": "Model-A",
        "kind": "model",
        "sentence": "Model-A achieved 95 percent.",
        "quote": "Model-A achieved 65 percent.",
        "page": 1,
        "value": None,
        "metric": None,
    }

    fact.update(changes)

    return fact


def test_documentary_quote_selected():

    data = normalize_fact(sample_fact())

    assert resolve_evidence_text(data) == (
        "Model-A achieved 65 percent."
    )


def test_generated_claim_not_used_as_evidence():

    data = normalize_fact(sample_fact())

    assert resolve_evidence_text(data) != data.sentence


def test_empty_quote_rejected():

    with pytest.raises(ScientificValidationError):
        normalize_fact(sample_fact(quote=""))


def test_actual_kind_field():

    fact = sample_fact()

    data = normalize_fact(fact)

    validate_category_fields(fact, data)


def test_unknown_category_rejected():

    fact = sample_fact(kind="unknown")

    with pytest.raises(ScientificValidationError):
        validate_category_fields(
            fact,
            normalize_fact(fact),
        )


def test_missing_dataset_collection_method():

    fact = sample_fact(kind="dataset")

    with pytest.raises(ScientificValidationError):
        validate_category_fields(
            fact,
            normalize_fact(fact),
        )


def test_missing_training_reference():

    fact = sample_fact(
        kind="trained_on",
        model_name="Model-A",
        dataset_name=None,
        dataset_role="training",
    )

    with pytest.raises(ScientificValidationError):
        validate_category_fields(
            fact,
            normalize_fact(fact),
        )


def test_missing_result_conditions():

    fact = sample_fact(
        kind="result",
        model_name="Model-A",
        benchmark_name="Benchmark-A",
        metric="success_rate",
        value=85,
        task_name=None,
    )

    with pytest.raises(ScientificValidationError):
        validate_category_fields(
            fact,
            normalize_fact(fact),
        )


def test_new_entity_structurally_supported():

    fact = sample_fact(
        entity="Previously-Unseen-Model",
    )

    data = normalize_fact(fact)

    validate_category_fields(fact, data)


@pytest.mark.parametrize(
    "unit",
    ["%", "pct", "percentage", "percent"],
)
def test_percentage_aliases(unit):

    result = normalize_percentage_measurement(
        "85.00",
        unit,
    )

    assert result.value == Decimal("85")
    assert result.unit == "percent"


def test_explicit_ratio_conversion():

    result = normalize_percentage_measurement(
        "0.85",
        "ratio",
    )

    assert result.value == Decimal("85")
    assert result.unit == "percent"


@pytest.mark.parametrize(
    "value,unit",
    [
        ("1.25", "ratio"),
        ("-0.1", "ratio"),
        ("125", "percent"),
        ("-1", "percent"),
        ("85", "dimensionless"),
    ],
)
def test_invalid_percentage_measurements(value, unit):

    with pytest.raises(ScientificValidationError):
        normalize_percentage_measurement(value, unit)


@pytest.mark.parametrize(
    "unit",
    [None, "", "unknown", "none"],
)
def test_missing_or_unsupported_unit(unit):

    with pytest.raises(ScientificValidationError):
        normalize_explicit_unit(unit)


def test_seconds_to_milliseconds():

    result = normalize_latency_measurement(
        "0.25",
        "seconds",
    )

    assert result.value == Decimal("250")
    assert result.unit == "milliseconds"


def test_millisecond_normalization():

    result = normalize_latency_measurement(
        "250",
        "ms",
    )

    assert result.value == Decimal("250")


def test_negative_latency_rejected():

    with pytest.raises(ScientificValidationError):
        normalize_latency_measurement("-1", "ms")


def test_wrong_latency_unit_rejected():

    with pytest.raises(ScientificValidationError):
        normalize_latency_measurement("25", "percent")


def test_no_arbitrary_upper_bound():

    assert validate_lower_bound(
        "2000000",
        "1",
    ) == Decimal("2000000")


def test_lower_bound_violation():

    with pytest.raises(ScientificValidationError):
        validate_lower_bound("0.5", "1")


def test_optional_reference_none():

    assert normalize_optional_reference(
        None,
        "dataset_name",
    ) is None


def test_optional_reference_normalization():

    assert normalize_optional_reference(
        " Model-A ",
        "model_name",
    ) == "model-a"


def test_invalid_reference_type():

    with pytest.raises(ScientificValidationError):
        normalize_optional_reference(
            123,
            "model_name",
        )


def test_scientific_placeholder_still_fails_closed():

    result = validate_fact(sample_fact())

    assert result.accepted is False

    assert result.reason == (
        "scientific_domain_rules_not_implemented"
    )
