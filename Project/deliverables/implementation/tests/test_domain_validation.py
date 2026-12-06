"""Structural domain-interface tests using fictional facts."""

from decimal import Decimal
from types import SimpleNamespace

import pytest

from kdbagent.scientific_validation import (
    ScientificValidationError,
    ValidationResult,
)

from kdbagent.domain_validation import (
    DomainValidationAdapter,
    normalize_fact,
    validate_fact,
)

from kdbagent.validation_pipeline import (
    ScientificValidationPipeline,
)


def sample_fact(**changes):
    fact = {
        "entity": "Sample-A",
        "kind": "result",
        "sentence": "Sample-A has a measurement of 25.",
        "quote": "Sample-A has a measurement of 25.",
        "page": 1,
        "value": "25.00",
        "metric": "synthetic_measurement",
    }

    fact.update(changes)

    return fact


def test_mapping_normalization():
    result = normalize_fact(sample_fact())

    assert result.entity == "Sample-A"
    assert result.value == Decimal("25")
    assert result.page == 1


def test_object_normalization():
    fact = SimpleNamespace(**sample_fact())

    result = normalize_fact(fact)

    assert result.entity == "Sample-A"
    assert result.value == Decimal("25")


def test_nonnumerical_structure():
    fact = sample_fact(
        kind="model",
        value=None,
        metric=None,
    )

    result = normalize_fact(fact)

    assert result.value is None
    assert result.metric is None


def test_new_entity_preserved():
    result = normalize_fact(
        sample_fact(entity="Previously-Unseen-Model")
    )

    assert result.entity == "Previously-Unseen-Model"


@pytest.mark.parametrize(
    "representation",
    ["25", "25.0", "25.00", "2.5e1"],
)
def test_equivalent_decimal_representations(
    representation,
):
    result = normalize_fact(
        sample_fact(value=representation)
    )

    assert result.value == Decimal("25")


@pytest.mark.parametrize(
    "field",
    ["entity", "kind", "sentence", "quote", "page",
     "value", "metric"],
)
def test_missing_required_structural_field(field):
    fact = sample_fact()
    del fact[field]

    with pytest.raises(
        ScientificValidationError,
        match="Missing required scientific field",
    ):
        normalize_fact(fact)


@pytest.mark.parametrize(
    "value",
    ["NaN", "Infinity", "-Infinity", True],
)
def test_invalid_numeric_value(value):
    with pytest.raises(ScientificValidationError):
        normalize_fact(sample_fact(value=value))


@pytest.mark.parametrize(
    "page",
    [0, -1, True, "1", 1.5],
)
def test_invalid_page(page):
    with pytest.raises(
        ScientificValidationError,
        match="positive integer",
    ):
        normalize_fact(sample_fact(page=page))


def test_empty_quote():
    with pytest.raises(ScientificValidationError):
        normalize_fact(sample_fact(quote=" "))


def test_none_payload():
    result = validate_fact(None)

    assert result.accepted is False


def test_unimplemented_domain_rules_fail_closed():
    result = validate_fact(sample_fact())

    assert result.accepted is False

    assert result.reason == (
        "scientific_domain_rules_not_implemented"
    )


def test_adapter_uses_existing_result_class():
    adapter = DomainValidationAdapter(
        lambda normalized, original: ValidationResult(
            True,
            "synthetic_callback_acceptance",
        )
    )

    result = adapter.validate_fact(sample_fact())

    assert isinstance(result, ValidationResult)
    assert result.accepted is True


def test_adapter_preserves_original_payload():
    fact = sample_fact()

    def callback(normalized, original):
        assert original is fact
        assert normalized.value == Decimal("25")

        return ValidationResult(
            True,
            "synthetic_callback_acceptance",
        )

    adapter = DomainValidationAdapter(callback)

    assert adapter.validate_fact(fact).accepted is True


def test_adapter_rejects_invalid_callback_result():
    adapter = DomainValidationAdapter(
        lambda normalized, original: True
    )

    with pytest.raises(TypeError):
        adapter.validate_fact(sample_fact())


def test_adapter_propagates_rejection():
    adapter = DomainValidationAdapter(
        lambda normalized, original: ValidationResult(
            False,
            "synthetic_rejection",
        )
    )

    result = adapter.validate_fact(sample_fact())

    assert result.accepted is False
    assert result.reason == "synthetic_rejection"


def test_pipeline_blocks_unimplemented_domain_rules():
    pipeline = ScientificValidationPipeline(
        validate_fact
    )

    with pytest.raises(
        ScientificValidationError,
        match="No scientifically validated facts",
    ):
        pipeline.require_accepted([sample_fact()])


def test_pipeline_accepts_synthetic_callback():
    adapter = DomainValidationAdapter(
        lambda normalized, original: ValidationResult(
            True,
            "synthetic_callback_acceptance",
        )
    )

    pipeline = ScientificValidationPipeline(
        adapter.validate_fact
    )

    result = pipeline.require_accepted(
        [sample_fact()]
    )

    assert result.accepted_count == 1
    assert result.rejected_count == 0
