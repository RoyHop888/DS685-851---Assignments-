import json

import pytest

from kdb_tools.agent import Chunk

from kdbagent.ingest import Fact, ChunkFacts

from kdbagent.recoverable_extraction import (
    filter_documentary_candidates,
    ExtractionCheckpoint,
    checkpointed_extract,
)

from test_starter import paper, QUOTE


def good_fact():

    return Fact(
        entity="OpenVLA",
        kind="model",
        sentence=QUOTE,
        quote=QUOTE,
        page=1,
    )


def bad_fact():

    return good_fact().model_copy(
        update={
            "quote": "Unsupported synthetic quotation.",
            "sentence": "Unsupported synthetic quotation.",
        }
    )


def make_checkpoint(tmp_path, paper, identity="test-v1"):

    return ExtractionCheckpoint(
        tmp_path / "checkpoints",
        paper,
        identity,
        ChunkFacts,
    )


def test_mixed_response_retains_valid_fact(paper):

    output = ChunkFacts(
        facts=[bad_fact(), good_fact()]
    )

    result = filter_documentary_candidates(
        Chunk(paper, [1]),
        output,
    )

    assert result.facts == [good_fact()]

    assert len(output.facts) == 2


def test_all_invalid_candidates_rejected(paper):

    result = filter_documentary_candidates(
        Chunk(paper, [1]),
        ChunkFacts(facts=[bad_fact()]),
    )

    assert result.facts == []


def test_wrong_page_rejected(paper):

    result = filter_documentary_candidates(
        Chunk(paper, [2]),
        ChunkFacts(facts=[good_fact()]),
    )

    assert result.facts == []


def test_empty_response_supported(paper):

    result = filter_documentary_candidates(
        Chunk(paper, [1]),
        ChunkFacts(),
    )

    assert result.facts == []


def test_checkpoint_roundtrip(tmp_path, paper):

    checkpoint = make_checkpoint(
        tmp_path,
        paper,
    )

    output = ChunkFacts(
        facts=[good_fact()]
    )

    checkpoint.save([1], "prompt", output)

    assert checkpoint.load(
        [1], "prompt"
    ) == output


def test_checkpoint_rejects_bad_evidence(
    tmp_path, paper
):

    checkpoint = make_checkpoint(
        tmp_path,
        paper,
    )

    checkpoint.save(
        [1],
        "prompt",
        ChunkFacts(
            facts=[good_fact(), bad_fact()]
        ),
    )

    assert checkpoint.load(
        [1], "prompt"
    ).facts == [good_fact()]


def test_empty_checkpoint_is_reusable(
    tmp_path, paper
):

    checkpoint = make_checkpoint(
        tmp_path,
        paper,
    )

    checkpoint.save(
        [1],
        "prompt",
        ChunkFacts(),
    )

    assert checkpoint.load(
        [1], "prompt"
    ) is not None

    assert checkpoint.load(
        [1], "prompt"
    ).facts == []


def test_prompt_change_invalidates_checkpoint(
    tmp_path, paper
):

    checkpoint = make_checkpoint(
        tmp_path,
        paper,
    )

    checkpoint.save(
        [1],
        "original prompt",
        ChunkFacts(facts=[good_fact()]),
    )

    assert checkpoint.load(
        [1], "changed prompt"
    ) is None


def test_identity_change_invalidates_checkpoint(
    tmp_path, paper
):

    first = make_checkpoint(
        tmp_path,
        paper,
        "model-version-one",
    )

    first.save(
        [1],
        "prompt",
        ChunkFacts(facts=[good_fact()]),
    )

    second = make_checkpoint(
        tmp_path,
        paper,
        "model-version-two",
    )

    assert second.load(
        [1], "prompt"
    ) is None


def test_corrupted_checkpoint_rejected(
    tmp_path, paper
):

    checkpoint = make_checkpoint(
        tmp_path,
        paper,
    )

    checkpoint.save(
        [1],
        "prompt",
        ChunkFacts(facts=[good_fact()]),
    )

    identity = checkpoint.identity(
        [1], "prompt"
    )

    path = checkpoint.path_for(identity)

    payload = json.loads(path.read_text())

    payload["output"]["facts"] = []

    path.write_text(json.dumps(payload))

    with pytest.raises(
        RuntimeError,
        match="checksum mismatch",
    ):

        checkpoint.load([1], "prompt")


def test_resume_does_not_repeat_inference(
    tmp_path, paper
):

    checkpoint = make_checkpoint(
        tmp_path,
        paper,
    )

    calls = []

    def fake_extract(*args):

        calls.append(1)

        return ChunkFacts(
            facts=[good_fact()]
        )

    for _ in range(2):

        result = checkpointed_extract(
            checkpoint,
            fake_extract,
            None,
            paper,
            [1],
            "prompt",
        )

        assert result.facts == [good_fact()]

    assert len(calls) == 1


def test_failed_extraction_is_not_completed(
    tmp_path, paper
):

    checkpoint = make_checkpoint(
        tmp_path,
        paper,
    )

    def fail(*args):

        raise TimeoutError(
            "Synthetic extraction failure"
        )

    with pytest.raises(TimeoutError):

        checkpointed_extract(
            checkpoint,
            fail,
            None,
            paper,
            [1],
            "prompt",
        )

    assert checkpoint.load(
        [1], "prompt"
    ) is None

    failures = list(
        checkpoint.directory.glob(
            "*.failure.json"
        )
    )

    assert len(failures) == 1

    payload = json.loads(
        failures[0].read_text()
    )

    assert payload["status"] == "FAILED"

    assert payload["error_type"] == "TimeoutError"


def test_failed_extraction_can_resume(
    tmp_path, paper
):

    checkpoint = make_checkpoint(
        tmp_path,
        paper,
    )

    def fail(*args):

        raise RuntimeError("Synthetic failure")

    with pytest.raises(RuntimeError):

        checkpointed_extract(
            checkpoint,
            fail,
            None,
            paper,
            [1],
            "prompt",
        )

    result = checkpointed_extract(
        checkpoint,
        lambda *args: ChunkFacts(
            facts=[good_fact()]
        ),
        None,
        paper,
        [1],
        "prompt",
    )

    assert result.facts == [good_fact()]

    assert checkpoint.load(
        [1], "prompt"
    ) == result
