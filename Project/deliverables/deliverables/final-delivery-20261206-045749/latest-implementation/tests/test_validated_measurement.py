from decimal import Decimal

import pytest

from kdbagent.domain_validation import (
    NormalizedMeasurement,
)
from kdbagent.scientific_validation import (
    ScientificValidationError,
    ValidationResult,
)
from kdbagent.validated_measurement import (
    ValidatedMeasurement,
)


def test_accepted_measurement():
    measurement = NormalizedMeasurement(
        Decimal("85"),
        "percent",
    )

    result = ValidatedMeasurement(
        ValidationResult(True, "synthetic_test"),
        measurement,
    )

    assert result.decision.accepted
    assert result.measurement.value == Decimal("85")
    assert result.measurement.unit == "percent"


def test_rejected_without_measurement():
    result = ValidatedMeasurement(
        ValidationResult(False, "unsupported"),
    )

    assert not result.decision.accepted
    assert result.measurement is None


def test_rejected_with_measurement():
    with pytest.raises(ScientificValidationError):
        ValidatedMeasurement(
            ValidationResult(False, "unsupported"),
            NormalizedMeasurement(
                Decimal("85"),
                "percent",
            ),
        )


@pytest.mark.parametrize(
    "value",
    ["NaN", "Infinity", "-Infinity"],
)
def test_nonfinite_measurement(value):
    with pytest.raises(ScientificValidationError):
        ValidatedMeasurement(
            ValidationResult(True, "synthetic_test"),
            NormalizedMeasurement(
                Decimal(value),
                "percent",
            ),
        )


def test_noncanonical_unit():
    with pytest.raises(ScientificValidationError):
        ValidatedMeasurement(
            ValidationResult(True, "synthetic_test"),
            NormalizedMeasurement(
                Decimal("85"),
                "%",
            ),
        )


def test_invalid_decision():
    with pytest.raises(TypeError):
        ValidatedMeasurement(True)


def test_invalid_measurement():
    with pytest.raises(TypeError):
        ValidatedMeasurement(
            ValidationResult(True, "synthetic_test"),
            {"value": 85, "unit": "percent"},
        )
