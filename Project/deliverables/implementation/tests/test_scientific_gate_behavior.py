from types import SimpleNamespace

import pytest

from kdbagent import ingest

from kdbagent.scientific_ingestion_gate import (
    validate_before_registration,
)

from kdbagent.scientific_validation import (
    ScientificValidationError,
)

from test_starter import (
    ctx,
    paper,
    initialized,
    project,
    QUOTE,
)


def model_fact():

    return ingest.Fact(
        entity="OpenVLA",
        kind="model",
        sentence=QUOTE,
        quote=QUOTE,
        page=1,
    )


def dataset_fact():

    return ingest.Fact(
        entity="Robot Episodes",
        kind="dataset",
        sentence=QUOTE,
        quote=QUOTE,
        page=1,
        collection_method="human-collected",
    )


def training_fact():

    return ingest.Fact(
        entity="OpenVLA training",
        kind="trained_on",
        sentence=QUOTE,
        quote=QUOTE,
        page=1,
        model_name="OpenVLA",
        dataset_name="Robot Episodes",
        dataset_role="pretraining",
    )


def database_counts(ctx):

    tables = [
        "main.papers",
        "main.models",
        "main.datasets",
        "main.trained_on",
        "main.results",
        "kdb.media",
        "kdb.action_log",
    ]

    return {
        table: ctx.lake.con.execute(
            "SELECT COUNT(*) FROM " + table
        ).fetchone()[0]
        for table in tables
    }


def test_same_batch_reference_resolution(ctx, paper):

    before = database_counts(ctx)

    # Deliberately put the dependent relationship
    # before its model and dataset definitions.
    facts = [
        training_fact(),
        dataset_fact(),
        model_fact(),
    ]

    accepted = validate_before_registration(
        ctx,
        paper,
        facts,
    )

    assert len(accepted) == 3

    assert {
        fact.kind for fact in accepted
    } == {
        "model",
        "dataset",
        "trained_on",
    }

    # The validation gate itself must not write.
    assert database_counts(ctx) == before


def test_unresolved_training_rejected(ctx, paper):

    before = database_counts(ctx)

    with pytest.raises(ScientificValidationError):
        validate_before_registration(
            ctx,
            paper,
            [training_fact()],
        )

    assert database_counts(ctx) == before


def test_missing_documentary_quote_rejected(
    ctx, paper
):

    before = database_counts(ctx)

    fact = model_fact().model_copy(
        update={
            "quote": "Nonexistent synthetic quotation.",
            "sentence": "Nonexistent synthetic quotation.",
        }
    )

    with pytest.raises(ScientificValidationError):
        validate_before_registration(
            ctx,
            paper,
            [fact],
        )

    assert database_counts(ctx) == before


def test_invalid_page_rejected(ctx, paper):

    before = database_counts(ctx)

    fact = model_fact().model_copy(
        update={"page": 999999}
    )

    with pytest.raises(ScientificValidationError):
        validate_before_registration(
            ctx,
            paper,
            [fact],
        )

    assert database_counts(ctx) == before


def test_standard_ingestion_rejects_before_registration(
    ctx, paper, monkeypatch
):

    before = database_counts(ctx)

    fact = model_fact().model_copy(
        update={
            "quote": "Unsupported synthetic quotation.",
            "sentence": "Unsupported synthetic quotation.",
        }
    )

    monkeypatch.setattr(
        ingest,
        "pdf_chunks",
        lambda *args, **kwargs: [
            (
                SimpleNamespace(pages=[1]),
                "Synthetic test prompt",
            )
        ],
    )

    monkeypatch.setattr(
        ingest.guard,
        "check",
        lambda *args, **kwargs: None,
    )

    monkeypatch.setattr(
        ingest,
        "extract",
        lambda *args, **kwargs:
            SimpleNamespace(facts=[fact]),
    )

    def forbidden_registration(*args, **kwargs):
        pytest.fail(
            "Registration occurred before acceptance"
        )

    monkeypatch.setattr(
        ingest,
        "register",
        forbidden_registration,
    )

    with pytest.raises(ScientificValidationError):
        ingest.ingest(
            ctx,
            paper,
            None,
            8192,
        )

    assert database_counts(ctx) == before


def test_hybrid_rejects_before_registration(
    ctx, paper, monkeypatch
):

    from kdbagent import hybrid_ingest

    before = database_counts(ctx)

    fact = model_fact().model_copy(
        update={
            "quote": "Unsupported synthetic quotation.",
            "sentence": "Unsupported synthetic quotation.",
        }
    )

    def forbidden_registration(*args, **kwargs):
        pytest.fail(
            "Hybrid registered rejected evidence"
        )

    monkeypatch.setattr(
        hybrid_ingest,
        "register",
        forbidden_registration,
    )

    with pytest.raises(ScientificValidationError):
        hybrid_ingest.register_verified_facts(
            ctx,
            paper,
            [fact],
        )

    assert database_counts(ctx) == before
