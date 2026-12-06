from decimal import Decimal

import pytest

from kdbagent.contextual_validation import (
    ContextualScientificAdapter,
)
from kdbagent.domain_validation import (
    NormalizedMeasurement,
)
from kdbagent.scientific_rules import (
    ScientificReferenceContext,
)
from kdbagent.scientific_validation import (
    ScientificValidationError,
    ValidationResult,
)
from kdbagent.validated_measurement import (
    ValidatedMeasurement,
)


def context():
    return ScientificReferenceContext.build({
        "model": ["Example-A"],
        "benchmark": ["Example-B"],
        "dataset": ["Example-D"],
    })


def fact():
    return {
        "entity": "Example-A",
        "kind": "result",
        "sentence": "Example-A achieved 85% accuracy.",
        "quote": "Example-A achieved 85% accuracy.",
        "page": 1,
        "value": 85,
        "metric": "accuracy",
        "model_name": "Example-A",
        "benchmark_name": "Example-B",
        "task_name": "Example task",
        "suite_name": "Example suite",
        "embodiment_name": "Example embodiment",
    }


def accepted():
    return ValidatedMeasurement(
        ValidationResult(True, "synthetic_test"),
        NormalizedMeasurement(
            Decimal("85"),
            "percent",
        ),
    )


def test_context_is_forwarded():
    trusted = context()

    def rule(data, original, supplied):
        assert supplied is trusted
        assert data.kind == "result"
        assert data.quote == original["quote"]
        return accepted()

    adapter = ContextualScientificAdapter(
        rule,
        trusted,
    )

    assert adapter.validate(fact()).decision.accepted


def test_missing_evidence_blocks_callback():
    payload = fact()
    payload["quote"] = ""

    def rule(*args):
        pytest.fail(
            "Invalid structure reached callback."
        )

    adapter = ContextualScientificAdapter(
        rule,
        context(),
    )

    assert not adapter.validate(
        payload
    ).decision.accepted


def test_rejection_propagates():
    def rule(*args):
        return ValidatedMeasurement(
            ValidationResult(
                False,
                "unsupported_claim",
            )
        )

    adapter = ContextualScientificAdapter(
        rule,
        context(),
    )

    result = adapter.validate(fact())

    assert not result.decision.accepted
    assert result.decision.reason == "unsupported_claim"


def test_accepted_result_requires_measurement():
    def rule(*args):
        return ValidatedMeasurement(
            ValidationResult(True, "synthetic_test")
        )

    adapter = ContextualScientificAdapter(
        rule,
        context(),
    )

    result = adapter.validate(fact())

    assert not result.decision.accepted
    assert result.decision.reason == (
        "accepted_result_missing_measurement"
    )


def test_measurement_preserved():
    adapter = ContextualScientificAdapter(
        lambda *args: accepted(),
        context(),
    )

    result = adapter.validate(fact())

    assert result.measurement.value == Decimal("85")
    assert result.measurement.unit == "percent"


def test_invalid_context_rejected():
    with pytest.raises(TypeError):
        ContextualScientificAdapter(
            lambda *args: accepted(),
            {},
        )


def test_invalid_callback_rejected():
    with pytest.raises(TypeError):
        ContextualScientificAdapter(
            None,
            context(),
        )


def test_invalid_callback_return_rejected():
    adapter = ContextualScientificAdapter(
        lambda *args: True,
        context(),
    )

    with pytest.raises(TypeError):
        adapter.validate(fact())


def test_scientific_error_rejected():
    def rule(*args):
        raise ScientificValidationError(
            "synthetic_validation_failure"
        )

    adapter = ContextualScientificAdapter(
        rule,
        context(),
    )

    result = adapter.validate(fact())

    assert not result.decision.accepted
    assert "synthetic_validation_failure" in (
        result.decision.reason
    )


def test_payload_cannot_replace_context():
    trusted = context()

    payload = fact()
    payload["known_entities"] = {
        "model": ["Untrusted-Model"]
    }

    def rule(data, original, supplied):
        assert supplied is trusted
        assert supplied.contains(
            "model",
            "Example-A",
        )
        assert not supplied.contains(
            "model",
            "Untrusted-Model",
        )
        return accepted()

    adapter = ContextualScientificAdapter(
        rule,
        trusted,
    )

    assert adapter.validate(
        payload
    ).decision.accepted
