"""Integration tests for saved answers, citations, and SQLite history."""

from pathlib import Path
from unittest.mock import patch

from kdbagent import cli, history
from test_starter import paper, project, initialized
from kdbagent.ask import Answer, Claim
from kdbagent.lake import open_context


def test_ask_save_and_show(initialized, capsys):
    toml = initialized / "kdb.toml"
    root = initialized / "kdb"

    ctx = open_context(toml, root)
    try:
        iri = ctx.iri_base + "models/test-model"
        from kdb_tools.actions.objects import UpsertObjects

        params = {
            "class_iri": "https://kdb.aegean.ai/vla/classes/model",
            "rows": [{
                "iri": iri,
                "title": "Test Model",
                "evidence": [],
            }],
        }
        action = UpsertObjects()
        plan = action.dry_run(ctx, params)
        action.submit(ctx, params, plan)
    finally:
        ctx.lake.close()

    answer = Answer(
        answerable=True,
        claims=[
            Claim(
                text="The database contains Test Model.",
                object=iri,
                evidence=[0],
            )
        ],
    )

    with patch("kdbagent.cli.config.model_from", return_value=None), \
         patch("kdbagent.ask.make_agent", return_value=None), \
         patch("kdbagent.ask.answer", return_value=answer):
        assert cli.main([
            "--config", str(toml),
            "--kdb", str(root),
            "ask", "--save", "Which model exists?",
        ]) == 0

    output = capsys.readouterr().out
    assert "Saved Analysis:" in output

    entries = history.recent(history.history_path(toml))
    assert len(entries) == 1
    assert entries[0]["saved_analysis_iri"]

    ctx = open_context(toml, root)
    try:
        count = ctx.lake.con.execute(
            "SELECT COUNT(*) FROM analyses WHERE iri = ?",
            [entries[0]["saved_analysis_iri"]],
        ).fetchone()[0]
        assert count == 1
    finally:
        ctx.lake.close()


def test_ask_show_displays_grounded_citations(
    initialized, paper, capsys
):
    from kdb_tools.actions.objects import RegisterMedia, UpsertObjects
    from kdb_tools.media import sha256_of

    toml = initialized / "kdb.toml"
    root = initialized / "kdb"

    ctx = open_context(toml, root)
    try:
        RegisterMedia().submit(ctx, {
            "path": str(paper.relative_to(root)),
            "origin": "https://arxiv.org/abs/2406.09246",
        })

        iri = ctx.iri_base + "models/citation-test"
        quote = (
            "OpenVLA uses Robot Episodes, a human-collected "
            "dataset, for pretraining."
        )
        params = {
            "class_iri": "https://kdb.aegean.ai/vla/classes/model",
            "rows": [{
                "iri": iri,
                "title": "Citation Test",
                "evidence": [{
                    "sha256": sha256_of(paper.read_bytes()),
                    "page": 1,
                    "bbox": [72, 90, 400, 110],
                    "quote": quote,
                }],
            }],
        }
        action = UpsertObjects()
        plan = action.dry_run(ctx, params)
        action.submit(ctx, params, plan)
    finally:
        ctx.lake.close()

    answer = Answer(
        answerable=True,
        claims=[Claim(
            text="OpenVLA uses Robot Episodes for pretraining.",
            object=iri,
            evidence=[0],
        )],
    )

    with patch("kdbagent.cli.config.model_from", return_value=None), \
         patch("kdbagent.ask.make_agent", return_value=None), \
         patch("kdbagent.ask.answer", return_value=answer):
        assert cli.main([
            "--config", str(toml),
            "--kdb", str(root),
            "ask", "--show", "What does OpenVLA use?",
        ]) == 0

    output = capsys.readouterr().out

    assert "CLAIM 1:" in output
    assert "Page: 1" in output
    assert quote in output
    assert "Bounding box:" in output
    assert iri in output


