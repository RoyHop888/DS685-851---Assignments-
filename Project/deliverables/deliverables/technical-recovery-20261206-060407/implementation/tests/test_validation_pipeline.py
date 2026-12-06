"""Regression tests for mechanical validation integration."""

import pytest

from kdbagent.scientific_validation import (
    ScientificValidator,
    ScientificValidationError,
    ValidationResult,
)

from kdbagent.validation_pipeline import (
    ScientificValidationPipeline,
)


@pytest.mark.parametrize(
    "entity,evidence,expected",
    [
        ("Sample-A", "Sample-A measures 25 mm.", True),
        ("Sample-A", "Sample-AB measures 25 mm.", False),
        ("Sample-A", "Sample-A-Extended measures 25 mm.", False),
        ("Sample-A", "Other-Sample-A measures 25 mm.", False),
        ("Sample-A", "(Sample-A) measures 25 mm.", True),
        ("sample-a", "Sample-A measures 25 mm.", True),
    ],
)
def test_corrected_entity_boundaries(
    entity,
    evidence,
    expected,
):
    assert ScientificValidator.contains_entity(
        entity,
        evidence,
    ) is expected


def test_pipeline_accepts_valid_candidate():
    pipeline = ScientificValidationPipeline(
        lambda candidate: ValidationResult(
            True,
            "accepted",
        )
    )

    result = pipeline.validate(["candidate-A"])

    assert result.accepted == ["candidate-A"]
    assert result.accepted_count == 1
    assert result.rejected_count == 0
    assert result.total_count == 1


def test_pipeline_rejects_invalid_candidate():
    pipeline = ScientificValidationPipeline(
        lambda candidate: ValidationResult(
            False,
            "unsupported_evidence",
        )
    )

    result = pipeline.validate(["candidate-A"])

    assert result.accepted_count == 0
    assert result.rejected_count == 1
    assert result.rejection_counts == {
        "unsupported_evidence": 1,
    }


def test_pipeline_mixed_candidates():
    def validator(candidate):
        if candidate == "valid":
            return ValidationResult(
                True,
                "accepted",
            )

        return ValidationResult(
            False,
            "unsupported_evidence",
        )

    pipeline = ScientificValidationPipeline(validator)

    result = pipeline.validate([
        "valid",
        "invalid",
        "invalid",
    ])

    assert result.accepted == ["valid"]
    assert result.accepted_count == 1
    assert result.rejected_count == 2
    assert result.total_count == 3


def test_pipeline_counts_rejection_categories():
    pipeline = ScientificValidationPipeline(
        lambda candidate: ValidationResult(
            False,
            candidate,
        )
    )

    result = pipeline.validate([
        "missing_entity",
        "incorrect_value",
        "missing_entity",
    ])

    assert result.rejection_counts == {
        "incorrect_value": 1,
        "missing_entity": 2,
    }


def test_pipeline_rejects_empty_candidates():
    pipeline = ScientificValidationPipeline(
        lambda candidate: ValidationResult(
            True,
            "accepted",
        )
    )

    with pytest.raises(
        ScientificValidationError,
        match="No scientifically validated facts",
    ):
        pipeline.require_accepted([])


def test_pipeline_rejects_all_invalid_candidates():
    pipeline = ScientificValidationPipeline(
        lambda candidate: ValidationResult(
            False,
            "invalid",
        )
    )

    with pytest.raises(
        ScientificValidationError,
        match="No scientifically validated facts",
    ):
        pipeline.require_accepted(["invalid"])


def test_pipeline_require_accepted_success():
    pipeline = ScientificValidationPipeline(
        lambda candidate: ValidationResult(
            True,
            "accepted",
        )
    )

    result = pipeline.require_accepted(["valid"])

    assert result.accepted_count == 1


def test_pipeline_rejects_invalid_validator():
    with pytest.raises(
        TypeError,
        match="Validator must be callable",
    ):
        ScientificValidationPipeline(None)


def test_pipeline_rejects_invalid_return_type():
    pipeline = ScientificValidationPipeline(
        lambda candidate: True
    )

    with pytest.raises(
        TypeError,
        match="Validator must return ValidationResult",
    ):
        pipeline.validate(["candidate"])


def test_pipeline_rejects_non_boolean_decision():
    pipeline = ScientificValidationPipeline(
        lambda candidate: ValidationResult(
            "yes",
            "invalid_decision",
        )
    )

    with pytest.raises(
        TypeError,
        match="Acceptance decision must be Boolean",
    ):
        pipeline.validate(["candidate"])


def test_pipeline_rejects_invalid_reason():
    pipeline = ScientificValidationPipeline(
        lambda candidate: ValidationResult(
            False,
            None,
        )
    )

    with pytest.raises(
        TypeError,
        match="Validation reason must be text",
    ):
        pipeline.validate(["candidate"])


def test_pipeline_normalizes_empty_rejection_reason():
    pipeline = ScientificValidationPipeline(
        lambda candidate: ValidationResult(
            False,
            " ",
        )
    )

    result = pipeline.validate(["candidate"])

    assert result.rejection_counts == {
        "unspecified_rejection": 1,
    }


def test_pipeline_propagates_validator_failure():
    def failing_validator(candidate):
        raise RuntimeError("Synthetic validation failure")

    pipeline = ScientificValidationPipeline(
        failing_validator
    )

    with pytest.raises(
        RuntimeError,
        match="Synthetic validation failure",
    ):
        pipeline.require_accepted(["candidate"])


def test_pipeline_accepts_generator_input():
    pipeline = ScientificValidationPipeline(
        lambda candidate: ValidationResult(
            True,
            "accepted",
        )
    )

    result = pipeline.validate(
        str(index) for index in range(3)
    )

    assert result.accepted == ["0", "1", "2"]
    assert result.total_count == 3
