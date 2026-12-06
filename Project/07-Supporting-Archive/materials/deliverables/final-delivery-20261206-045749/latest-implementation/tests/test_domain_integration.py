"""Structural integration tests using fictional facts."""

import pytest

from kdbagent.domain_validation import (
    IntegratedDomainValidationAdapter,
    integrated_validate_fact,
    validate_fact_structure,
)

from kdbagent.scientific_validation import (
    ScientificValidationError,
    ValidationResult,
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
        "model_name": None,
        "dataset_name": None,
        "dataset_role": None,
        "collection_method": None,
        "benchmark_name": None,
        "task_name": None,
        "suite_name": None,
        "embodiment_name": None,
        "trials": None,
    }

    fact.update(changes)

    return fact


def test_actual_fact_kind():

    data = validate_fact_structure(sample_fact())

    assert data.kind == "model"


def test_documentary_quote_preserved():

    data = validate_fact_structure(sample_fact())

    assert data.quote == (
        "Model-A achieved 65 percent."
    )

    assert data.quote != data.sentence


@pytest.mark.parametrize(
    "quote",
    [None, "", "   "],
)
def test_missing_documentary_evidence_rejected(quote):

    result = integrated_validate_fact(
        sample_fact(quote=quote)
    )

    assert result.accepted is False


def test_invalid_structure_blocks_callback():

    calls = []

    def callback(data, original):

        calls.append(data)

        return ValidationResult(True, "synthetic")

    result = integrated_validate_fact(
        sample_fact(quote=""),
        callback,
    )

    assert result.accepted is False
    assert calls == []


def test_missing_dataset_method_blocks_callback():

    calls = []

    def callback(data, original):

        calls.append(data)

        return ValidationResult(True, "synthetic")

    result = integrated_validate_fact(
        sample_fact(kind="dataset"),
        callback,
    )

    assert result.accepted is False
    assert calls == []


def test_missing_training_reference_rejected():

    result = integrated_validate_fact(
        sample_fact(
            kind="trained_on",
            model_name="Model-A",
            dataset_name=None,
            dataset_role="training",
        )
    )

    assert result.accepted is False

    assert result.reason.startswith(
        "structural_validation_failed"
    )


def test_missing_result_conditions_rejected():

    result = integrated_validate_fact(
        sample_fact(
            kind="result",
            model_name="Model-A",
            benchmark_name="Benchmark-A",
            metric="success_rate",
            value=85,
        )
    )

    assert result.accepted is False

    assert result.reason.startswith(
        "structural_validation_failed"
    )


def test_unsupported_category_rejected():

    result = integrated_validate_fact(
        sample_fact(kind="unsupported")
    )

    assert result.accepted is False


def test_new_entity_not_structurally_excluded():

    data = validate_fact_structure(
        sample_fact(
            entity="Previously-Unseen-Model"
        )
    )

    assert data.entity == "Previously-Unseen-Model"


def test_optional_references_do_not_crash():

    data = validate_fact_structure(
        sample_fact(
            model_name=None,
            dataset_name=None,
        )
    )

    assert data.kind == "model"


def test_callback_receives_original_payload():

    fact = sample_fact()

    def callback(data, original):

        assert original is fact

        assert data.quote == fact["quote"]

        return ValidationResult(
            False,
            "synthetic_rejection",
        )

    result = integrated_validate_fact(
        fact,
        callback,
    )

    assert result.accepted is False

    assert result.reason == "synthetic_rejection"


def test_callback_rejection_preserved():

    def callback(data, original):

        return ValidationResult(
            False,
            "unsupported_scientific_claim",
        )

    result = integrated_validate_fact(
        sample_fact(),
        callback,
    )

    assert result.accepted is False

    assert result.reason == (
        "unsupported_scientific_claim"
    )


def test_synthetic_callback_acceptance_contract():

    fact = sample_fact(
        sentence="Model-A is a fictional model.",
        quote="Model-A is a fictional model.",
    )

    def callback(data, original):

        return ValidationResult(
            True,
            "synthetic_callback_acceptance",
        )

    adapter = IntegratedDomainValidationAdapter(
        callback
    )

    result = adapter.validate_fact(fact)

    assert result.accepted is True


def test_missing_scientific_rule_fails_closed():

    result = integrated_validate_fact(
        sample_fact()
    )

    assert result.accepted is False

    assert result.reason == (
        "scientific_domain_rules_not_implemented"
    )


def test_invalid_callback_rejected():

    with pytest.raises(TypeError):

        IntegratedDomainValidationAdapter(None)


def test_invalid_page_rejected():

    with pytest.raises(ScientificValidationError):

        validate_fact_structure(
            sample_fact(page=0)
        )
