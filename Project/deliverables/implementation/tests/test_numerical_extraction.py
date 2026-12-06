from pathlib import Path
import inspect

import pytest

from kdbagent.ingest import Fact, ChunkFacts

from kdbagent.numerical_extraction import (
    prioritized_pages,
    merge_candidates,
    extract_numerical_candidates,
)

from kdbagent.recoverable_extraction import (
    checkpointed_extract,
)


def example_fact(page=1, kind="result"):
    return Fact(
        entity="SyntheticModel",
        kind=kind,
        quote="SyntheticModel accuracy was 75%.",
        sentence="SyntheticModel accuracy was 75%.",
        page=page,
        metric="accuracy",
        value=75,
    )


def test_checkpoint_interface():

    signature = inspect.signature(
        checkpointed_extract
    )

    signature.bind(
        checkpoint=object(),
        extract=lambda *args: None,
        agent=object(),
        pdf=Path("synthetic.pdf"),
        pages=[1],
        prompt="synthetic",
    )


def test_prioritize_explicit_measurements():

    pages = [
        (1, "Example 1 2 3 4"),
        (2, "Accuracy was 75%."),
        (3, "General description."),
    ]

    assert [
        item[0].page
        for item in prioritized_pages(pages)
    ] == [2, 1]


def test_exact_duplicate_removed():

    fact = example_fact()

    assert merge_candidates(
        [fact], [fact]
    ) == [fact]


def test_distinct_measurements_preserved():

    first = example_fact()

    second = first.model_copy(
        update={"value": 80}
    )

    assert len(
        merge_candidates([first], [second])
    ) == 2


def test_focused_extraction():

    calls = []
    guards = []

    def extract(pdf, pages, prompt):

        calls.append(pages)

        return ChunkFacts(
            facts=[example_fact(pages[0])]
        )

    facts, summary = extract_numerical_candidates(
        Path("synthetic.pdf"),
        [(1, "Accuracy was 75%.")],
        extract,
        guards.append,
    )

    assert len(facts) == 1
    assert calls == [[1]]
    assert len(guards) == 1
    assert summary.completed_pages == 1


def test_page_limit():

    calls = []

    def extract(pdf, pages, prompt):

        calls.extend(pages)

        return ChunkFacts(facts=[])

    _, summary = extract_numerical_candidates(
        Path("synthetic.pdf"),
        [
            (1, "Accuracy was 75%."),
            (2, "Accuracy was 80%."),
        ],
        extract,
        lambda prompt: None,
        max_pages=1,
    )

    assert len(calls) == 1
    assert summary.eligible_pages == 2
    assert summary.completed_pages == 1


def test_wrong_page_rejected():

    with pytest.raises(ValueError):

        extract_numerical_candidates(
            Path("synthetic.pdf"),
            [(1, "Accuracy was 75%.")],
            lambda *args: ChunkFacts(
                facts=[example_fact(2)]
            ),
            lambda prompt: None,
        )


def test_nonresult_filtered():

    facts, summary = extract_numerical_candidates(
        Path("synthetic.pdf"),
        [(1, "Accuracy was 75%.")],
        lambda *args: ChunkFacts(
            facts=[example_fact(kind="model")]
        ),
        lambda prompt: None,
    )

    assert facts == []
    assert summary.retained_candidates == 0


def test_failure_propagates():

    def extract(*args):
        raise TimeoutError("synthetic timeout")

    with pytest.raises(TimeoutError):

        extract_numerical_candidates(
            Path("synthetic.pdf"),
            [(1, "Accuracy was 75%.")],
            extract,
            lambda prompt: None,
        )


def test_guard_prevents_extraction():

    def guard(prompt):
        raise ValueError("context budget")

    def extract(*args):
        pytest.fail("Extraction must not run")

    with pytest.raises(ValueError):

        extract_numerical_candidates(
            Path("synthetic.pdf"),
            [(1, "Accuracy was 75%.")],
            extract,
            guard,
        )


def test_empty_pages():

    facts, summary = extract_numerical_candidates(
        Path("synthetic.pdf"),
        [(1, "General description.")],
        lambda *args: pytest.fail(
            "Unexpected extraction"
        ),
        lambda prompt: None,
    )

    assert facts == []
    assert summary.completed_pages == 0
