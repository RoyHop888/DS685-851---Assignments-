from decimal import Decimal

import pytest

from kdbagent.ingest import Fact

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

from kdbagent.canonical_persistence import (
    canonicalize_result,
)


def make_fact(metric, value):

    return Fact(
        kind="result",
        entity="Synthetic benchmark",
        sentence="Synthetic measurement fixture.",
        quote="Synthetic measurement fixture.",
        page=1,
        model_name="ExampleModel",
        benchmark_name="LIBERO",
        suite_name="LIBERO-Long",
        task_name="pick-and-place",
        embodiment_name="Franka-Panda",
        metric=metric,
        value=value,
    )


def accepted(value, unit):

    return ValidatedMeasurement(
        ValidationResult(True, "supported"),
        NormalizedMeasurement(
            Decimal(value),
            unit,
        ),
    )


@pytest.mark.parametrize(
    "metric,raw,canonical,unit,label",
    [
        (
            "accuracy",
            0.85,
            "85",
            "percent",
            "accuracy (percent)",
        ),
        (
            "success rate",
            53.7,
            "53.7",
            "percent",
            "success rate (percent)",
        ),
        (
            "latency",
            0.25,
            "250",
            "milliseconds",
            "latency (milliseconds)",
        ),
        (
            "f1",
            0.9,
            "90",
            "percent",
            "f1 (percent)",
        ),
        (
            "perplexity",
            12.5,
            "12.5",
            "dimensionless",
            "perplexity (dimensionless)",
        ),
        (
            "loss",
            0.2,
            "0.2",
            "dimensionless",
            "loss (dimensionless)",
        ),
    ],
)
def test_canonical_transport(
    metric,
    raw,
    canonical,
    unit,
    label,
):

    fact = make_fact(metric, raw)

    result = canonicalize_result(
        fact,
        accepted(canonical, unit),
    )

    assert result.value == float(canonical)
    assert result.metric == label

    assert result.quote == fact.quote
    assert result.sentence == fact.sentence
    assert result.page == fact.page
    assert result.model_name == fact.model_name
    assert result.benchmark_name == fact.benchmark_name
    assert result.suite_name == fact.suite_name
    assert result.task_name == fact.task_name
    assert result.embodiment_name == fact.embodiment_name

    assert fact.value == raw
    assert fact.metric == metric


def test_rejected_result_cannot_be_transported():

    fact = make_fact("accuracy", 85)

    rejected = ValidatedMeasurement(
        ValidationResult(False, "unsupported")
    )

    with pytest.raises(ScientificValidationError):
        canonicalize_result(fact, rejected)


def test_missing_measurement_rejected():

    fact = make_fact("accuracy", 85)

    decision = ValidatedMeasurement(
        ValidationResult(True, "supported")
    )

    with pytest.raises(ScientificValidationError):
        canonicalize_result(fact, decision)


def test_wrong_unit_rejected():

    fact = make_fact("accuracy", 85)

    with pytest.raises(ScientificValidationError):
        canonicalize_result(
            fact,
            accepted("85", "milliseconds"),
        )


def test_out_of_range_percentage_rejected():

    fact = make_fact("accuracy", 101)

    with pytest.raises(ScientificValidationError):
        canonicalize_result(
            fact,
            accepted("101", "percent"),
        )


def test_non_result_rejected():

    fact = make_fact("accuracy", 85)

    fact = fact.model_copy(
        update={"kind": "model"}
    )

    with pytest.raises(ScientificValidationError):
        canonicalize_result(
            fact,
            accepted("85", "percent"),
        )


def test_double_overflow_rejected():

    fact = make_fact("loss", 1)

    with pytest.raises(
        ScientificValidationError,
        match="overflow",
    ):
        canonicalize_result(
            fact,
            accepted("1e1000", "dimensionless"),
        )


def test_double_underflow_rejected():

    fact = make_fact("loss", 1)

    with pytest.raises(
        ScientificValidationError,
        match="underflow",
    ):
        canonicalize_result(
            fact,
            accepted("1e-1000", "dimensionless"),
        )
