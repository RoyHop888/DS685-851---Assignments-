from decimal import Decimal

import pytest

from kdbagent.contextual_validation import (
    ContextualScientificAdapter,
)

from kdbagent.scientific_rules import (
    ScientificReferenceContext,
)

from kdbagent.student_scientific_rule import (
    scientific_rule,
)


def adapter():
    context = ScientificReferenceContext.build({
        "model": ["Example-A", "Example-B"],
        "dataset": ["Example-D"],
        "benchmark": ["libero"],
        "task": ["pick-and-place"],
        "suite": ["libero-long"],
        "embodiment": ["franka-panda"],
    })

    return ContextualScientificAdapter(
        scientific_rule,
        context,
    )


def model_fact(quote, entity="Example-A"):
    return {
        "kind": "model",
        "entity": entity,
        "sentence": quote,
        "quote": quote,
        "page": 1,
        "value": None,
        "metric": None,
    }


def result_fact(
    text="Example-A achieved 85% accuracy",
    value=85,
    metric="accuracy",
):
    quote = (
        text
        + " on libero with libero-long, "
        + "pick-and-place and franka-panda."
    )

    return {
        "kind": "result",
        "entity": "Example-A",
        "sentence": quote,
        "quote": quote,
        "page": 1,
        "value": value,
        "metric": metric,
        "model_name": "Example-A",
        "benchmark_name": "libero",
        "task_name": "pick-and-place",
        "suite_name": "libero-long",
        "embodiment_name": "franka-panda",
    }


def test_supported_model():
    fact = model_fact(
        "Example-A is a fictional model."
    )
    assert adapter().validate(fact).decision.accepted


def test_wrong_entity():
    fact = model_fact(
        "Example-B is a fictional model."
    )
    assert not adapter().validate(fact).decision.accepted


def test_new_entity():
    fact = model_fact(
        "Example-C is a fictional model.",
        "Example-C",
    )
    assert adapter().validate(fact).decision.accepted


def test_unsupported_description():
    fact = model_fact(
        "Example-A is a fictional model."
    )
    fact["sentence"] = "Example-A has 100 parameters."
    assert not adapter().validate(fact).decision.accepted


def test_supported_result():
    result = adapter().validate(result_fact())
    assert result.decision.accepted
    assert result.measurement.value == Decimal("85")
    assert result.measurement.unit == "percent"


@pytest.mark.parametrize(
    "text,value,metric",
    [
        ("Example-A achieved 65% accuracy",85,"accuracy"),
        ("Example-A achieved 85 ms accuracy",85,"accuracy"),
        ("Example-A achieved 85% success rate",85,"accuracy"),
        ("Example-B achieved 85% accuracy",85,"accuracy"),
        ("Example-A did not achieve 85% accuracy",85,"accuracy"),
        ("Example-A achieved approximately 85% accuracy",85,"accuracy"),
        ("Example-A achieved 105% accuracy",105,"accuracy"),
        ("Example-A achieved 85 accuracy",85,"accuracy"),
        ("Example-A and Example-B achieved 85% accuracy",85,"accuracy"),
    ],
)
def test_rejected_results(text, value, metric):
    result = adapter().validate(
        result_fact(text, value, metric)
    )
    assert not result.decision.accepted


def test_decimal_equivalence():
    result = adapter().validate(
        result_fact(
            "Example-A achieved 85.00% accuracy"
        )
    )
    assert result.decision.accepted


def test_ratio_normalization():
    result = adapter().validate(
        result_fact(
            "Example-A achieved 0.85 ratio accuracy",
            0.85,
        )
    )
    assert result.decision.accepted
    assert result.measurement.value == Decimal("85")


def test_latency_normalization():
    result = adapter().validate(
        result_fact(
            "Example-A achieved 0.25 seconds latency",
            0.25,
            "latency",
        )
    )
    assert result.decision.accepted
    assert result.measurement.value == Decimal("250")


def test_unresolved_reference():
    fact = result_fact()
    fact["benchmark_name"] = "Unknown"
    assert not adapter().validate(fact).decision.accepted


def test_missing_condition():
    fact = result_fact()
    fact["embodiment_name"] = None
    assert not adapter().validate(fact).decision.accepted


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf")],
)
def test_nonfinite(value):
    fact = result_fact(value=value)
    assert not adapter().validate(fact).decision.accepted


def test_dataset():
    quote = "Example-D is a human-collected dataset."
    fact = model_fact(quote, "Example-D")
    fact["kind"] = "dataset"
    fact["collection_method"] = "human-collected"

    assert adapter().validate(fact).decision.accepted


def test_training():
    quote = "Example-A was pretrained on Example-D."
    fact = model_fact(quote)
    fact["kind"] = "trained_on"
    fact["model_name"] = "Example-A"
    fact["dataset_name"] = "Example-D"
    fact["dataset_role"] = "pretraining"

    assert adapter().validate(fact).decision.accepted


def test_evaluation_not_training():
    quote = "Example-A was evaluated on Example-D."
    fact = model_fact(quote)
    fact["kind"] = "trained_on"
    fact["model_name"] = "Example-A"
    fact["dataset_name"] = "Example-D"
    fact["dataset_role"] = "pretraining"

    assert not adapter().validate(fact).decision.accepted
