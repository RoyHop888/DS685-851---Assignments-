import pytest

from kdbagent.numerical_discovery import (
    inspect_page,
    numerical_prompt,
    result_candidates,
)

from kdbagent.ingest import Fact, ChunkFacts


def test_percentage_measurement():
    result = inspect_page(
        1, "Example success rate was 72.5%."
    )
    assert result.eligible
    assert result.explicit_measurements == 1


def test_latency_measurement():
    result = inspect_page(
        1, "Example latency was 25 milliseconds."
    )
    assert result.eligible


def test_dimensionless_metric():
    result = inspect_page(
        1, "Example loss was 0.42."
    )
    assert result.eligible


def test_table_candidate():
    result = inspect_page(
        1, "ExampleModel 12.5 24.5 36.5 48.5"
    )
    assert result.eligible
    assert result.table_like_lines == 1


def test_empty_page():
    assert not inspect_page(1, "").eligible


def test_no_measurement():
    assert not inspect_page(
        1, "A general model description."
    ).eligible


def test_metric_without_value():
    assert not inspect_page(
        1, "Accuracy is an evaluation metric."
    ).eligible


def test_number_without_metric():
    assert not inspect_page(
        1, "Published in 2026."
    ).eligible


def test_invalid_page():
    with pytest.raises(ValueError):
        inspect_page(0, "Example")


def test_prompt_preserves_source():
    text = "ExampleModel reported accuracy of 72.5%."
    prompt = numerical_prompt(3, text)

    assert text in prompt
    assert "=== page 3 ===" in prompt
    assert "Do not infer" in prompt
    assert "exact contiguous quotation" in prompt


def test_invalid_prompt_page():
    with pytest.raises(ValueError):
        numerical_prompt(0, "Example")


def test_result_candidate_filter():
    result = Fact(
        entity="ExampleModel",
        kind="result",
        quote="ExampleModel accuracy was 72.5%.",
        sentence="ExampleModel accuracy was 72.5%.",
        page=1,
        value=72.5,
        metric="accuracy",
    )

    model = Fact(
        entity="ExampleModel",
        kind="model",
        quote="ExampleModel is a fictional model.",
        sentence="ExampleModel is a fictional model.",
        page=1,
    )

    output = ChunkFacts(facts=[model, result])

    filtered = result_candidates(output)

    assert filtered.facts == [result]
    assert len(output.facts) == 2


def test_empty_result_filter():
    output = ChunkFacts(facts=[])
    assert result_candidates(output).facts == []
