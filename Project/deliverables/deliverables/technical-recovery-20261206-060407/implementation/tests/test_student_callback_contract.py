import inspect

from decimal import Decimal

from kdbagent.domain_validation import (
    NormalizedMeasurement,
)

from kdbagent.student_scientific_rule import (
    scientific_rule,
    accept,
    reject,
)


def test_callback_signature():
    parameters = inspect.signature(
        scientific_rule
    ).parameters

    assert list(parameters) == [
        "data",
        "original",
        "context",
    ]


def test_rejection_contract():
    result = reject("unsupported_claim")

    assert not result.decision.accepted
    assert result.measurement is None


def test_acceptance_transport():
    result = accept(
        "synthetic_contract_test",
        NormalizedMeasurement(
            Decimal("85"),
            "percent",
        ),
    )

    assert result.decision.accepted
    assert result.measurement.value == Decimal("85")
    assert result.measurement.unit == "percent"
