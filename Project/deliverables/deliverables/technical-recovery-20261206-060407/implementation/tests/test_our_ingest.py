from test_starter import ctx, paper, initialized, project, QUOTE
from kdbagent import ingest
from kdb_tools import media as M
from kdb_tools import validate as V, ground as G


def test_our_ingestion_writes_grounded_model(ctx, paper):
    fact = ingest.Fact(
        entity="OpenVLA",
        kind="model",
        sentence="OpenVLA was trained on 970k episodes.",
        quote=QUOTE,
        page=1,
    )

    registered = ingest.register(ctx, paper)
    rows = ingest.write_rows(ctx, registered, [fact])

    assert len(rows) == 2
    assert any(row.startswith("papers/") for row in rows)
    assert any(row.startswith("models/") for row in rows)

    model = ctx.lake.con.execute(
        "SELECT title, evidence FROM models WHERE title = 'OpenVLA'"
    ).fetchone()

    assert model is not None
    assert model[0] == "OpenVLA"
    assert registered.sha256 in str(model[1])

    original = M.lookup(ctx.lake, registered.sha256)
    assert original is not None

    annotated = ctx.root / "annotated" / paper.name
    assert annotated.exists()

    validation = V.validate(ctx.root, lake=ctx.lake)
    assert validation.findings == [], validation.findings

    grounding = G.ground(ctx.root, lake=ctx.lake, store=ctx.store)
    assert grounding.findings == [], grounding.findings


def test_our_ingestion_skips_incomplete_result(ctx, paper):
    from test_starter import RESULT_QUOTE

    fact = ingest.Fact(
        entity="LIBERO-Long",
        kind="result",
        sentence="OpenVLA achieves 53.7% success on LIBERO-Long.",
        quote=RESULT_QUOTE,
        page=1,
        model_name="OpenVLA",
        benchmark_name="LIBERO-Long",
        metric="success rate",
        value=53.7,
    )

    registered = ingest.register(ctx, paper)
    rows = ingest.write_rows(ctx, registered, [fact])

    assert any(row.startswith("papers/") for row in rows)
    assert not any(row.startswith("results/") for row in rows)
    assert ctx.lake.con.execute("SELECT COUNT(*) FROM results").fetchone()[0] == 0

    validation = V.validate(ctx.root, lake=ctx.lake)
    assert validation.findings == [], validation.findings

    grounding = G.ground(ctx.root, lake=ctx.lake, store=ctx.store)
    assert grounding.findings == [], grounding.findings


def test_our_ingestion_writes_complete_result(ctx, paper):
    from test_starter import RESULT_QUOTE, seed_robotics_terms

    seed_robotics_terms(ctx)

    fact = ingest.Fact(
        entity="LIBERO-Long",
        kind="result",
        sentence="OpenVLA achieves 53.7% success on LIBERO-Long.",
        quote=RESULT_QUOTE,
        page=1,
        model_name="OpenVLA",
        benchmark_name="LIBERO",
        suite_name="LIBERO-Long",
        task_name="pick-and-place",
        embodiment_name="Franka-Panda",
        metric="success rate",
        value=53.7,
    )

    model = ingest.Fact(
        entity="OpenVLA",
        kind="model",
        sentence=QUOTE,
        quote=QUOTE,
        page=1,
    )

    registered = ingest.register(ctx, paper)

    rows = ingest.write_rows(
        ctx, registered, [model, fact]
    )

    assert any(
        row.startswith("models/")
        for row in rows
    )

    assert ctx.lake.con.execute(
        "SELECT COUNT(*) FROM models WHERE iri = ?",
        [ctx.iri_base + "models/openvla"],
    ).fetchone()[0] == 1

    assert any(row.startswith("results/") for row in rows)

    result = ctx.lake.con.execute(
        "SELECT value, metric, evidence FROM results"
    ).fetchone()

    assert result is not None
    assert result[0] == 53.7
    assert result[1] == "success rate"
    assert registered.sha256 in str(result[2])

    validation = V.validate(ctx.root, lake=ctx.lake)
    assert validation.findings == [], validation.findings

    grounding = G.ground(ctx.root, lake=ctx.lake, store=ctx.store)
    assert grounding.findings == [], grounding.findings


def seed_dataset_terms(ctx):
    """Seed the two dataset terms using verified quotations from the test PDF."""
    from kdb_tools.seed import seed_action
    from kdb_tools.report import Report
    from test_starter import QUOTE

    spec = {
        "domain": "datasets",
        "base_iri": "https://kdb.aegean.ai/datasets/",
        "title": "Datasets",
        "description": "Test dataset collection methods and training roles.",
        "papers": {"kim": "2406.09246"},
        "terms": [
            {
                "slug": "human-collected",
                "kind": "collection",
                "pref_label": "Human-collected",
                "scope": [{
                    "text": "Robot Episodes is a human-collected dataset.",
                    "quote": {"paper": "kim", "page": 1, "text": QUOTE},
                }],
            },
            {
                "slug": "pretraining",
                "kind": "roles",
                "pref_label": "Pretraining",
                "scope": [{
                    "text": "OpenVLA uses Robot Episodes for pretraining.",
                    "quote": {"paper": "kim", "page": 1, "text": QUOTE},
                }],
            },
        ],
    }

    report = Report("test", extra={"written": [], "terms": 0, "types": 0})
    seed_action(ctx, "datasets", spec, report)
    assert report.findings == [], report.findings


def test_our_ingestion_writes_training_relationship(ctx, paper):
    from test_starter import QUOTE

    seed_dataset_terms(ctx)
    from kdb_tools.actions.objects import UpsertObjects

    model = ingest.Fact(
        entity="OpenVLA",
        kind="model",
        sentence="OpenVLA uses Robot Episodes for pretraining.",
        quote=QUOTE,
        page=1,
    )
    dataset = ingest.Fact(
        entity="Robot Episodes",
        kind="dataset",
        sentence="Robot Episodes is a human-collected dataset.",
        quote=QUOTE,
        page=1,
        collection_method="human-collected",
    )
    training = ingest.Fact(
        entity="OpenVLA training",
        kind="trained_on",
        sentence="OpenVLA uses Robot Episodes for pretraining.",
        quote=QUOTE,
        page=1,
        model_name="OpenVLA",
        dataset_name="Robot Episodes",
        dataset_role="pretraining",
    )

    registered = ingest.register(ctx, paper)
    rows = ingest.write_rows(ctx, registered, [model, dataset, training])

    assert any(row.startswith("models/") for row in rows)
    assert any(row.startswith("datasets/") for row in rows)
    assert any(row.startswith("trained_on/") for row in rows)

    relationship = ctx.lake.con.execute(
        "SELECT model, dataset, role, evidence FROM trained_on"
    ).fetchone()

    assert relationship is not None
    assert relationship[0].endswith("/models/openvla")
    assert relationship[1].endswith("/datasets/robot-episodes")
    assert relationship[2].endswith("/roles/pretraining")
    assert registered.sha256 in str(relationship[3])

    validation = V.validate(ctx.root, lake=ctx.lake)
    assert validation.findings == [], validation.findings

    grounding = G.ground(ctx.root, lake=ctx.lake, store=ctx.store)
    assert grounding.findings == [], grounding.findings


def test_our_ingestion_rejects_orphaned_result(
    ctx, paper
):
    from test_starter import (
        RESULT_QUOTE,
        seed_robotics_terms,
    )

    seed_robotics_terms(ctx)

    fact = ingest.Fact(
        entity="LIBERO-Long",
        kind="result",
        sentence=RESULT_QUOTE,
        quote=RESULT_QUOTE,
        page=1,
        model_name="OpenVLA",
        benchmark_name="LIBERO",
        suite_name="LIBERO-Long",
        task_name="pick-and-place",
        embodiment_name="Franka-Panda",
        metric="success rate",
        value=53.7,
    )

    assert ctx.lake.con.execute(
        "SELECT COUNT(*) FROM models WHERE iri = ?",
        [ctx.iri_base + "models/openvla"],
    ).fetchone()[0] == 0

    registered = ingest.register(ctx, paper)

    rows = ingest.write_rows(
        ctx, registered, [fact]
    )

    assert not any(
        row.startswith("results/")
        for row in rows
    )

    assert ctx.lake.con.execute(
        "SELECT COUNT(*) FROM results"
    ).fetchone()[0] == 0
