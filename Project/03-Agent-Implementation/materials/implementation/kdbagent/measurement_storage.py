"""AI-assisted measurement storage policy.

The existing result table has no unit column.
Converted values remain blocked until the local
ontology's storage convention is verified.
"""

from decimal import Decimal
from types import MappingProxyType

from .scientific_validation import (
    ScientificValidationError,
    ScientificValidator,
)

CANONICAL_UNITS = MappingProxyType({
    "accuracy": "percent",
    "success_rate": "percent",
    "f1": "percent",
    "latency": "milliseconds",
    "perplexity": "dimensionless",
    "loss": "dimensionless",
})


def metric_key(metric):
    if not isinstance(metric, str):
        raise ScientificValidationError(
            "invalid_storage_metric"
        )

    return "_".join(
        metric.strip().casefold()
        .replace("-", " ").split()
    )


def validate_storage_measurement(metric, measurement):

    key = metric_key(metric)

    expected = CANONICAL_UNITS.get(key)

    if expected is None:
        raise ScientificValidationError(
            "unsupported_storage_metric"
        )

    if measurement.unit != expected:
        raise ScientificValidationError(
            "canonical_storage_unit_mismatch"
        )

    value = ScientificValidator.validate_number(
        measurement.value
    )

    if expected == "percent":
        if not Decimal("0") <= value <= Decimal("100"):
            raise ScientificValidationError(
                "percentage_storage_out_of_bounds"
            )

    if key == "latency" and value < 0:
        raise ScientificValidationError(
            "negative_latency"
        )

    if key == "perplexity" and value < 1:
        raise ScientificValidationError(
            "invalid_perplexity"
        )

    return value


def storage_value(fact, measurement):

    value = validate_storage_measurement(
        fact.metric,
        measurement,
    )

    original = ScientificValidator.validate_number(
        fact.value
    )

    if original != value:
        raise ScientificValidationError(
            "canonical_conversion_not_authorized"
        )

    return fact.value
