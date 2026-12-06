"""AI-assisted canonical measurement transport.

Only scientifically accepted result measurements
may enter this transport.

Historical records are not migrated.
"""

import math

from .measurement_storage import (
    metric_key,
    validate_storage_measurement,
)

from .scientific_validation import (
    ScientificValidationError,
)

METRIC_LABELS = {
    "accuracy": "accuracy",
    "success_rate": "success rate",
    "f1": "f1",
    "latency": "latency",
    "perplexity": "perplexity",
    "loss": "loss",
}


def canonicalize_result(fact, validated):

    if not validated.decision.accepted:
        raise ScientificValidationError(
            "rejected_result_cannot_be_persisted"
        )

    if fact.kind != "result":
        raise ScientificValidationError(
            "canonical_transport_requires_result"
        )

    measurement = validated.measurement

    if measurement is None:
        raise ScientificValidationError(
            "missing_validated_measurement"
        )

    value = validate_storage_measurement(
        fact.metric,
        measurement,
    )

    key = metric_key(fact.metric)

    numeric = float(value)

    if not math.isfinite(numeric):
        raise ScientificValidationError(
            "canonical_double_overflow"
        )

    if value != 0 and numeric == 0:
        raise ScientificValidationError(
            "canonical_double_underflow"
        )

    label = (
        METRIC_LABELS[key]
        + " ("
        + measurement.unit
        + ")"
    )

    # Preserve documentary evidence, reported
    # sentence, entity and all reference fields.
    return fact.model_copy(
        update={
            "value": numeric,
            "metric": label,
        }
    )
