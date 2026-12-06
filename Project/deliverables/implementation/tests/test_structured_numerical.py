import pytest

from pydantic import ValidationError

from kdbagent.structured_numerical import (
    NumericalCandidate,
    NumericalOutput,
    structured_prompt,
)


def example():

    return {
        "page": 1,
        "quote": (
            "SyntheticModel achieved 75 percent accuracy "
            "on SyntheticBenchmark, SyntheticTask, "
            "SyntheticSuite, using SyntheticRobot."
        ),
        "model_name": "SyntheticModel",
        "benchmark_name": "SyntheticBenchmark",
        "task_name": "SyntheticTask",
        "suite_name": "SyntheticSuite",
        "embodiment_name": "SyntheticRobot",
        "metric": "accuracy",
        "value": 75.0,
        "unit": "percent",
    }


def test_complete_candidate():

    result = NumericalCandidate(**example())

    assert result.value == 75.0
    assert result.unit == "percent"


@pytest.mark.parametrize("field", [
    "model_name",
    "benchmark_name",
    "task_name",
    "suite_name",
    "embodiment_name",
    "metric",
    "value",
    "unit",
    "quote",
    "page",
])
def test_required_fields(field):

    data = example()
    del data[field]

    with pytest.raises(ValidationError):
        NumericalCandidate(**data)


@pytest.mark.parametrize("field", [
    "model_name",
    "benchmark_name",
    "task_name",
    "suite_name",
    "embodiment_name",
    "metric",
    "quote",
])
def test_blank_fields(field):

    data = example()
    data[field] = "   "

    with pytest.raises(ValidationError):
        NumericalCandidate(**data)


@pytest.mark.parametrize("value", [
    float("nan"),
    float("inf"),
    float("-inf"),
])
def test_nonfinite_values(value):

    data = example()
    data["value"] = value

    with pytest.raises(ValidationError):
        NumericalCandidate(**data)


def test_unknown_unit():

    data = example()
    data["unit"] = "unknown"

    with pytest.raises(ValidationError):
        NumericalCandidate(**data)


def test_invalid_page():

    data = example()
    data["page"] = 0

    with pytest.raises(ValidationError):
        NumericalCandidate(**data)


def test_empty_output_allowed():

    output = NumericalOutput(results=[])

    assert output.results == []


def test_fact_conversion():

    result = NumericalCandidate(**example())

    fact = result.to_fact()

    assert fact.kind == "result"
    assert fact.model_name == result.model_name
    assert fact.value == result.value
    assert fact.quote == result.quote
    assert fact.sentence == result.quote
    assert fact.page == result.page


def test_zero_value_preserved():

    data = example()
    data["value"] = 0.0

    result = NumericalCandidate(**data)

    assert result.to_fact().value == 0.0


def test_optional_trials():

    result = NumericalCandidate(**example())

    assert result.trials is None


def test_invalid_trials():

    data = example()
    data["trials"] = 0

    with pytest.raises(ValidationError):
        NumericalCandidate(**data)


def test_prompt_allows_abstention():

    prompt = structured_prompt(1, "Synthetic text")

    assert "empty results list" in prompt
    assert "Do not guess" in prompt


def test_extra_fields_rejected():

    data = example()
    data["unsupported"] = "synthetic"

    with pytest.raises(ValidationError):
        NumericalCandidate(**data)
