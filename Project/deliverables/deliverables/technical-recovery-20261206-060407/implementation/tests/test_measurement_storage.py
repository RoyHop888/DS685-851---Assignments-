from decimal import Decimal
from types import SimpleNamespace

import pytest

from kdbagent.domain_validation import (
    NormalizedMeasurement,
)

from kdbagent.measurement_storage import (
    validate_storage_measurement,
    storage_value,
)

from kdbagent.scientific_validation import (
    ScientificValidationError,
)


@pytest.mark.parametrize(
    "metric,value,unit",
    [
        ("accuracy", "85", "percent"),
        ("success_rate", "100", "percent"),
        ("f1", "0", "percent"),
        ("latency", "250", "milliseconds"),
        ("perplexity", "1", "dimensionless"),
        ("loss", "0.25", "dimensionless"),
    ],
)
def test_valid_storage_measurement(
    metric, value, unit
):
    measurement = NormalizedMeasurement(
        Decimal(value), unit
    )

    assert validate_storage_measurement(
        metric, measurement
    ) == Decimal(value)


@pytest.mark.parametrize(
    "metric,value,unit",
    [
        ("accuracy", "101", "percent"),
        ("accuracy", "-1", "percent"),
        ("accuracy", "85", "milliseconds"),
        ("latency", "-1", "milliseconds"),
        ("perplexity", "0.5", "dimensionless"),
        ("unknown", "1", "dimensionless"),
        ("accuracy", "NaN", "percent"),
    ],
)
def test_invalid_storage_measurement(
    metric, value, unit
):
    measurement = NormalizedMeasurement(
        Decimal(value), unit
    )

    with pytest.raises(ScientificValidationError):
        validate_storage_measurement(
            metric, measurement
        )


def test_unchanged_value_storage():
    fact = SimpleNamespace(
        metric="accuracy",
        value=85.0,
    )

    measurement = NormalizedMeasurement(
        Decimal("85"),
        "percent",
    )

    assert storage_value(fact, measurement) == 85.0


def test_unverified_conversion_rejected():
    fact = SimpleNamespace(
        metric="accuracy",
        value=0.85,
    )

    measurement = NormalizedMeasurement(
        Decimal("85"),
        "percent",
    )

    with pytest.raises(
        ScientificValidationError,
        match="canonical_conversion_not_authorized",
    ):
        storage_value(fact, measurement)
