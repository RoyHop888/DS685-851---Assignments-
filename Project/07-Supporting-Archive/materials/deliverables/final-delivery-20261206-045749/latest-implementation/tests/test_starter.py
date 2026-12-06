"""The starter's plumbing works offline.

A scripted model stands in for the server, and the lake is a local DuckLake catalog with a data
folder, no RustFS. The long test walks the whole flow a student follows: lake init, the term seed,
ingest with a write_rows of the student's kind, the checks, export and restore.
"""

import dataclasses
import shutil
import json
from pathlib import Path

import pytest
from fpdf import FPDF
from pydantic_ai.messages import ModelResponse, RetryPromptPart, ToolCallPart, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from kdb_tools import config, guard
from kdb_tools import ground as G
from kdb_tools import media as M
from kdb_tools import validate as V
from kdb_tools.actions.objects import RegisterMedia, UpsertObjects
from kdb_tools.annotate import highlight
from kdb_tools.export import restore
from kdb_tools.lake import COMPOSE, Lake, load_config, store_for
from kdb_tools.report import Report
from kdb_tools.seed import seed_action
from kdb_tools.tools import KdbTools
from kdbagent import ask, cli, ingest
from kdbagent import lake as KL

STARTER = Path(__file__).resolve().parents[1]
QUOTE = "OpenVLA uses Robot Episodes, a human-collected dataset, for pretraining."
RESULT_QUOTE = "OpenVLA reaches 53.7 percent success on LIBERO-Long."
TERM_QUOTES = {  # (kind, slug, label): a sentence of the paper that defines the term
    ("tasks", "pick-and-place", "Pick and place"): "The robot picks up an object and places it in a basket.",
    ("benchmarks", "libero", "LIBERO"): "LIBERO is a benchmark for lifelong robot learning.",
    ("benchmarks", "libero-long", "LIBERO-Long"): "LIBERO-Long holds the long-horizon tasks of LIBERO.",
    ("embodiments", "franka-panda", "Franka Panda"): "All experiments use a Franka Panda arm.",
}
ROBOTICS = "https://kdb.aegean.ai/robotics/"
RESULT = "https://kdb.aegean.ai/vla/classes/result"
MODEL = "https://kdb.aegean.ai/vla/classes/model"
TEAM = "team-7"


def scripted(*outputs):
    """A model that returns each output in turn as its final answer, and records the retry prompts it saw."""
    seen = []
    def respond(messages, info: AgentInfo) -> ModelResponse:
        seen.extend(
            p.content
            for m in messages
            for p in m.parts
            if isinstance(p, RetryPromptPart)
        )

        payload = outputs[min(respond.calls, len(outputs) - 1)]

        if info.output_tools:
            return ModelResponse(
                parts=[
                    ToolCallPart(info.output_tools[0].name, payload)
                ]
            )

        return ModelResponse(
            parts=[TextPart(json.dumps(payload))]
        )
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, outputs[min(respond.calls, len(outputs) - 1)])])

    respond.calls = 0

    def counted(messages, info):
        out = respond(messages, info)
        respond.calls += 1
        return out

    return FunctionModel(counted), seen


@pytest.fixture
def paper(tmp_path):
    """kdb/papers/2406.09246.pdf: one page with the evidence sentences and the term definitions."""
    pdf = FPDF(unit="pt", format="letter")
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)
    for n, line in enumerate([QUOTE, RESULT_QUOTE, *TERM_QUOTES.values()]):
        pdf.text(72, 100 + 20 * n, line)
    path = tmp_path / "project" / "kdb" / "papers" / "2406.09246.pdf"
    path.parent.mkdir(parents=True)
    pdf.output(str(path))
    return path


@pytest.fixture
def project(paper):
    """A student's project folder: kdb.toml copied from the example, and the kDB with one paper."""
    root = paper.parents[2]
    shutil.copyfile(STARTER / "kdb.toml.example", root / "kdb.toml")
    return root


def kdb(project, *args):
    return cli.main(["--config", str(project / "kdb.toml"), "--kdb", str(project / "kdb"), *args])


@pytest.fixture
def initialized(project, tmp_path, monkeypatch):
    """lake init, run from another folder, as a student might."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert kdb(project, "lake", "init", "--team", TEAM) == 0
    return project


@pytest.fixture
def ctx(initialized):
    c = KL.open_context(initialized / "kdb.toml", initialized / "kdb", model="scripted")
    yield c
    c.lake.close()


def action_count(project):
    c = KL.open_context(project / "kdb.toml", project / "kdb")
    try:
        return c.lake.con.execute("SELECT count(*) FROM kdb.action_log").fetchone()[0]
    finally:
        c.lake.close()


# --- the model server ---

def test_config_names_any_openai_compatible_server(tmp_path):
    (tmp_path / "kdb.toml").write_text('base_url = "http://localhost:8000/v1"\nmodel = "qwen3-32b"\ncontext = 32768\n')
    cfg = config.load(tmp_path / "kdb.toml")
    assert cfg.base_url == "http://localhost:8000/v1" and cfg.model == "qwen3-32b" and cfg.context == 32768
    assert config.model_from(cfg).model_name == "qwen3-32b"


def test_the_guard_refuses_a_prompt_the_server_would_cut():
    guard.check("short", context=32768)
    with pytest.raises(guard.PromptTooLong):
        guard.check("word " * 100_000, context=32768)


def test_openrouter_takes_its_key_from_the_environment(tmp_path, monkeypatch):
    (tmp_path / "kdb.toml").write_text('base_url = "https://openrouter.ai/api/v1"\nmodel = "qwen/qwen3-32b:free"\n'
                                       'api_key_env = "OPENROUTER_API_KEY"\n')
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    cfg = config.load(tmp_path / "kdb.toml")
    assert cfg.api_key == "sk-or-test" and config.model_from(cfg).model_name == "qwen/qwen3-32b:free"
    monkeypatch.delenv("OPENROUTER_API_KEY")
    with pytest.raises(config.ConfigError, match="OPENROUTER_API_KEY"):
        config.load(tmp_path / "kdb.toml")


def test_a_key_written_into_the_config_file_is_refused(tmp_path):
    (tmp_path / "kdb.toml").write_text('base_url = "https://openrouter.ai/api/v1"\nmodel = "x"\napi_key = "sk-or-secret"\n')
    with pytest.raises(config.ConfigError, match="api_key_env"):
        config.load(tmp_path / "kdb.toml")


def test_reasoning_effort_reaches_both_agents(tmp_path):
    (tmp_path / "kdb.toml").write_text('base_url = "http://localhost:11434/v1"\nmodel = "gemma4:31b-it-qat"\nreasoning_effort = "none"\n')
    cfg = config.load(tmp_path / "kdb.toml")
    assert config.settings_from(cfg) == {"openai_reasoning_effort": "none"}
    model = scripted({"facts": []})[0]
    assert ingest.make_agent(model, settings=config.settings_from(cfg)).model_settings == {"openai_reasoning_effort": "none"}
    assert ask.make_agent(model, settings=config.settings_from(cfg)).model_settings == {"openai_reasoning_effort": "none"}


def test_without_reasoning_effort_nothing_is_sent(tmp_path):
    (tmp_path / "kdb.toml").write_text('base_url = "http://localhost:11434/v1"\nmodel = "m"\n')
    assert config.settings_from(config.load(tmp_path / "kdb.toml")) == {}


# --- lake init ---

def test_lake_init_leaves_a_lake_you_can_use_at_once(initialized):
    assert config.load(initialized / "kdb.toml").model  # the model settings are still there
    cfg = load_config(initialized / "kdb.toml")
    assert cfg.team == TEAM and cfg.iri_base == f"https://data.aegean.ai/vla/{TEAM}/"
    assert not cfg.data_path.startswith("s3://") and cfg.catalog == initialized / "lake" / "catalog.ducklake"
    assert 'catalog = "lake/catalog.ducklake"' in (initialized / "kdb.toml").read_text()  # relative: the folder can move
    assert (initialized / "compose.yml").read_text() == COMPOSE.read_text()
    lake = Lake.open(cfg)
    try:
        tables = {t for (t,) in lake.con.execute("SELECT table_name FROM information_schema.tables "
                                                 "WHERE table_catalog = 'lake' AND table_schema = 'main'").fetchall()}
        report = V.validate(initialized / "kdb", lake=lake)
    finally:
        lake.close()
    assert {"papers", "models", "datasets", "trained_on", "results", "contested", "computations", "analyses"} <= tables
    assert report.findings == []


def test_lake_init_is_safe_to_run_again(initialized):
    log = (initialized / "kdb" / "log.md").read_text()
    before = action_count(initialized)
    assert kdb(initialized, "lake", "init", "--team", TEAM) == 0
    assert action_count(initialized) == before and (initialized / "kdb" / "log.md").read_text() == log


def test_lake_init_seeds_the_vla_classes_active_and_only_a_person_changes_them(initialized):
    """lake init runs as you, so it may create active classes and bind them. After that an agent may
    write rows but not change a class: adding a column to a table is for a person."""
    import physical_ai_kdb
    from kdb_tools.actions import Failed
    from kdb_tools.tools import NEEDS_A_PERSON

    person = KL.open_context(initialized / "kdb.toml", initialized / "kdb")
    try:
        mine = KdbTools(person.root, [], person)
        assert {c["iri"]: c["status"] for c in mine.list_classes()
                if c["iri"] in physical_ai_kdb.bindings()} == dict.fromkeys(physical_ai_kdb.bindings(), "active")
        binding = physical_ai_kdb.bindings()[MODEL]
        wider = dict(binding, columns=dict(binding["columns"], notes="https://kdb.aegean.ai/core/properties/description"))
        agent = KdbTools(person.root, [], dataclasses.replace(person, model="scripted"))
        with pytest.raises(Failed) as e:
            agent.submit("BindTable", {"class_iri": MODEL, "binding": wider})
        assert e.value.messages == [NEEDS_A_PERSON]
        assert mine.submit("BindTable", {"class_iri": MODEL, "binding": wider})["action_id"]
        assert "notes" in mine.get_class(MODEL)["binding"]["columns"]
    finally:
        person.lake.close()


def test_rerunning_lake_init_keeps_a_binding_a_person_extended(initialized):
    import physical_ai_kdb

    person = KL.open_context(initialized / "kdb.toml", initialized / "kdb")
    try:
        binding = physical_ai_kdb.bindings()[MODEL]
        wider = dict(binding, columns=dict(binding["columns"], notes="https://kdb.aegean.ai/core/properties/description"))
        KdbTools(person.root, [], person).submit("BindTable", {"class_iri": MODEL, "binding": wider})
    finally:
        person.lake.close()
    before = action_count(initialized)
    assert kdb(initialized, "lake", "init", "--team", TEAM) == 0
    assert action_count(initialized) == before
    person = KL.open_context(initialized / "kdb.toml", initialized / "kdb")
    try:
        assert "notes" in KdbTools(person.root, [], person).get_class(MODEL)["binding"]["columns"]
    finally:
        person.lake.close()


def test_lake_init_refuses_another_team_for_the_same_lake(initialized, capsys):
    assert kdb(initialized, "lake", "init", "--team", "team-8") == 1
    assert TEAM in capsys.readouterr().err


def test_lake_init_refuses_a_team_that_cannot_be_part_of_an_iri(project, capsys):
    assert kdb(project, "lake", "init", "--team", "Team 7") == 1
    assert "team" in capsys.readouterr().err


def test_the_example_config_holds_no_secret_and_nothing_reads_cloud_keys():
    live = [ln.split("#", 1)[0].strip() for ln in (STARTER / "kdb.toml.example").read_text().splitlines()]
    assert not any(ln.startswith(("key =", "secret =", "api_key =")) for ln in live)
    code = "".join(p.read_text() for p in (STARTER / "kdbagent").glob("*.py"))
    assert not any(word in code for word in ("R2_", "AWS_", "CLOUDFLARE"))


def test_commands_need_a_lake_first(project, capsys):
    assert kdb(project, "export", str(project / "out")) == 1
    assert "kdb lake init" in capsys.readouterr().err


# --- ingest ---

def test_the_ingest_agent_sends_back_a_quote_that_is_not_on_the_page(paper):
    good = {"entity": "OpenVLA", "kind": "model", "sentence": "OpenVLA was trained on 970k episodes.", "quote": QUOTE, "page": 1}
    bad = dict(good, quote="OpenVLA is trained on one million episodes.")
    model, seen = scripted({"facts": [good, bad]}, {"facts": [good]})
    out = ingest.extract(ingest.make_agent(model), paper, [1], "PAPER text")
    assert [f.quote for f in out.facts] == [QUOTE]
    assert any("one million" in str(s) for s in seen)


def test_the_ingest_agent_can_look_quotes_up_itself(paper):
    agent = ingest.make_agent(scripted({"facts": []})[0], root=paper.parents[1])
    names = {name for ts in agent.toolsets for name in getattr(ts, "tools", {})}
    assert {"find_quote", "find_value", "find_cell", "check_pages"} <= names


FACT = {"entity": "OpenVLA", "kind": "model", "sentence": "OpenVLA reaches 53.7% on LIBERO-Long.", "quote": RESULT_QUOTE,
        "page": 1}


def test_ingest_registers_the_paper_and_writes_model_rows(ctx, paper):
    agent = ingest.make_agent(scripted({"facts": [FACT]})[0])
    done = ingest.ingest(ctx, paper, agent, context=32768)

    assert len(done.rows) == 2
    assert any(row.startswith("papers/") for row in done.rows)
    assert any(row.startswith("models/") for row in done.rows)

    row = M.lookup(ctx.lake, M.sha256_of(paper.read_bytes()))
    assert row["origin"] == "https://arxiv.org/abs/2406.09246"
    assert ctx.store.exists(row["object_key"])


def seed_robotics_terms(ctx):
    """What okf-seed does with the papers of the library, here for four terms of this test's paper."""
    spec = {"domain": "robotics", "base_iri": ROBOTICS, "title": "Robotics", "description": "Test terms.",
            "papers": {"kim": "2406.09246"},
            "terms": [{"slug": slug, "kind": kind, "pref_label": label,
                       "scope": [{"text": f"{label} is a term.", "quote": {"paper": "kim", "page": 1, "text": quote}}]}
                      for (kind, slug, label), quote in TERM_QUOTES.items()]}
    report = Report("test", extra={"written": [], "terms": 0, "types": 0})
    seed_action(ctx, "robotics", spec, report)
    assert report.findings == []


def write_rows(ctx, paper, facts):
    """A student's write_rows, cut down to one Result row: highlight, register the copy, dry run, submit."""
    fact = facts[0]
    match = KdbTools(ctx.root).find_quote(paper.arxiv_id, fact.page, fact.quote)
    bbox = [min(b[0] for b in match.boxes), min(b[1] for b in match.boxes),
            max(b[2] for b in match.boxes), max(b[3] for b in match.boxes)]
    marked = ctx.root / "annotated" / paper.pdf.name
    assert highlight(paper.pdf, marked, [(fact.page, fact.quote, "result-1", bbox)]) == [True]
    RegisterMedia().submit(ctx, {"path": f"annotated/{paper.pdf.name}", "origin": "highlights by kdb ingest",
                                 "annotates": paper.sha256})
    iri = ctx.iri_base + "results/openvla-libero-long"
    row = {"iri": iri, "title": "OpenVLA on LIBERO-Long", "task": ROBOTICS + "tasks/pick-and-place",
           "benchmark": ROBOTICS + "benchmarks/libero", "suite": ROBOTICS + "benchmarks/libero-long",
           "embodiment": ROBOTICS + "embodiments/franka-panda", "trials_reported": False, "value": 53.7,
           "metric": "success rate",
           "evidence": [{"sha256": paper.sha256, "page": fact.page, "bbox": bbox, "quote": fact.quote}]}
    params = {"class_iri": RESULT, "rows": [row]}
    plan = UpsertObjects().dry_run(ctx, params)
    assert [r.op for r in plan.row_edits] == ["insert"]
    UpsertObjects().submit(ctx, params, plan)
    return [f"results/{iri}"]


def test_ingest_then_the_checks_then_export_and_restore(ctx, paper, initialized, monkeypatch, tmp_path):
    seed_robotics_terms(ctx)
    monkeypatch.setattr(ingest, "write_rows", write_rows)
    done = ingest.ingest(ctx, paper, ingest.make_agent(scripted({"facts": [FACT]})[0]), context=32768)
    assert [f.quote for f in done.facts] == [RESULT_QUOTE]
    assert done.rows == [f"results/{ctx.iri_base}results/openvla-libero-long"]
    assert done.checked.errors == [] and done.checked.warnings == []

    root = initialized / "kdb"
    assert V.validate(root, lake=ctx.lake).findings == []
    grounded = G.ground(root, lake=ctx.lake, store=ctx.store)
    assert grounded.findings == [] and grounded.extra["checked"] >= 5  # four term quotes and the row's evidence
    ctx.lake.close()
    assert V.main([str(root)]) == 0  # okf-validate and okf-ground find kdb.toml above the kDB
    assert G.main([str(root)]) == 0

    out = tmp_path / "drive"
    assert kdb(initialized, "export", str(out)) == 0
    [export] = list(out.iterdir())
    cfg = restore(export, tmp_path / "restored")
    lake = Lake.open(cfg)
    try:
        assert lake.con.execute("SELECT value FROM results").fetchall() == [(53.7,)]
        assert lake.con.execute("SELECT count(*) FROM kdb.media").fetchone()[0] == 2
        assert all(store_for(cfg).exists(k) for (k,) in lake.con.execute("SELECT object_key FROM kdb.media").fetchall())
    finally:
        lake.close()
    ctx.lake = Lake.open(load_config(initialized / "kdb.toml"))  # for the fixture to close


def test_kdb_ingest_writes_rows_successfully(initialized, paper, monkeypatch, capsys):
    monkeypatch.setattr(config, "model_from", lambda cfg: scripted({"facts": [FACT]})[0])
    assert kdb(initialized, "ingest", str(paper)) == 0

    captured = capsys.readouterr()
    assert "1 facts, 2 rows written" in captured.out
    assert "not written yet" not in captured.err


# --- ask ---

def test_the_ask_agent_reads_rows_not_pages():
    agent = ask.make_agent(scripted({"answerable": False})[0])
    names = {name for ts in agent.toolsets for name in getattr(ts, "tools", {})}
    assert {"query_objects", "get_object"} <= names and not {"list_pages", "read_page"} & names


def test_the_ask_agent_sends_back_evidence_that_is_not_on_the_row(ctx, paper):
    RegisterMedia().submit(ctx, {"path": "papers/2406.09246.pdf", "origin": "https://arxiv.org/abs/2406.09246"})
    sha = M.sha256_of(paper.read_bytes())
    iri = ctx.iri_base + "models/openvla"
    UpsertObjects().submit(ctx, {"class_iri": MODEL, "rows": [{"iri": iri, "title": "OpenVLA", "evidence": [
        {"sha256": sha, "page": 1, "bbox": [72, 680, 300, 694], "quote": QUOTE}]}]})
    claim = {"text": "OpenVLA was trained on 970k episodes.", "object": iri, "evidence": [0]}
    model, seen = scripted({"answerable": True, "claims": [dict(claim, evidence=[3])]},
                           {"answerable": True, "claims": [dict(claim, object=ctx.iri_base + "models/made-up")]},
                           {"answerable": True, "claims": [claim]})
    answer = ask.answer(ask.make_agent(model, retries=3), ctx, "What was OpenVLA trained on?")
    assert answer.claims[0].evidence == [0]
    assert any("evidence[3]" in str(s) for s in seen) and any("made-up" in str(s) for s in seen)


def test_history_command_works(initialized, capsys):
    assert kdb(initialized, "history") == 0
    captured = capsys.readouterr()
    assert "No questions in history." in captured.out
    assert "not written yet" not in captured.err


def test_a_missing_kdb_toml_says_to_copy_the_example(tmp_path, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()
    assert cli.main(["--config", str(empty / "kdb.toml"), "ask", "What is OpenVLA?"]) == 1
    assert "copy kdb.toml.example to kdb.toml" in capsys.readouterr().err


def test_a_model_run_that_fails_is_a_clear_message(initialized, monkeypatch, capsys):
    from pydantic_ai.exceptions import UnexpectedModelBehavior

    def fails(*args, **kwargs):
        raise UnexpectedModelBehavior("Exceeded maximum retries (1) for output validation")

    monkeypatch.setattr(ask, "answer", fails)
    assert kdb(initialized, "ask", "What is OpenVLA?") == 1
    assert capsys.readouterr().err == ("kdb ask: the model run failed: Exceeded maximum retries (1) for output "
                                       "validation\n")



# --- AI-assisted remediation regression tests ---

def test_remediation_default_chunk_size():
    import inspect

    parameter = inspect.signature(
        ingest.ingest
    ).parameters["pages_per_chunk"]

    assert parameter.default == 1


def test_remediation_empty_extraction_prevents_registration(
    paper, monkeypatch
):
    from pydantic_ai.exceptions import AgentRunError

    registered = []

    def unexpected_register(*args, **kwargs):
        registered.append(True)
        pytest.fail("Registration occurred before accepted extraction")

    monkeypatch.setattr(
        ingest,
        "register",
        unexpected_register,
    )

    agent = ingest.make_agent(
        scripted({"facts": []})[0]
    )

    with pytest.raises(
        AgentRunError,
        match="No scientific facts extracted",
    ):
        ingest.ingest(
            None,
            paper,
            agent,
            context=32768,
        )

    assert registered == []


def test_remediation_extraction_failure_prevents_registration(
    paper, monkeypatch
):
    from pydantic_ai.exceptions import UnexpectedModelBehavior

    def fail_extract(*args, **kwargs):
        raise UnexpectedModelBehavior(
            "Synthetic extraction failure"
        )

    def unexpected_register(*args, **kwargs):
        pytest.fail("Registration occurred after failed extraction")

    monkeypatch.setattr(ingest, "extract", fail_extract)
    monkeypatch.setattr(ingest, "register", unexpected_register)

    with pytest.raises(
        UnexpectedModelBehavior,
        match="Synthetic extraction failure",
    ):
        ingest.ingest(
            None,
            paper,
            None,
            context=32768,
        )


def test_remediation_extraction_exception_logged(
    paper, caplog
):
    import logging

    class FailingAgent:
        def run_sync(self, *args, **kwargs):
            raise RuntimeError("Synthetic diagnostic failure")

    with caplog.at_level(logging.ERROR):
        with pytest.raises(
            RuntimeError,
            match="Synthetic diagnostic failure",
        ):
            ingest.extract(
                FailingAgent(),
                paper,
                [1],
                "Fictional input",
            )

    assert "Extraction failed" in caplog.text


def test_remediation_paper_only_is_not_scientific_success(
    monkeypatch, tmp_path
):
    from types import SimpleNamespace

    fake_result = SimpleNamespace(
        facts=[object()],
        rows=["papers/example"],
        checked=SimpleNamespace(errors=[], warnings=[]),
    )

    fake_context = SimpleNamespace(
        lake=SimpleNamespace(close=lambda: None)
    )

    monkeypatch.setattr(
        cli.config,
        "load",
        lambda *a: SimpleNamespace(
            context=8192,
            model="scripted",
        ),
    )

    monkeypatch.setattr(
        cli.config, "model_from", lambda *a: None
    )

    monkeypatch.setattr(
        cli.config, "settings_from", lambda *a: {}
    )

    monkeypatch.setattr(
        cli.ingest, "make_agent", lambda *a: None
    )

    monkeypatch.setattr(
        cli.KL, "open_context", lambda *a, **k: fake_context
    )

    monkeypatch.setattr(
        cli.ingest, "ingest", lambda *a, **k: fake_result
    )

    args = SimpleNamespace(
        local_hybrid=False,
        pdf=tmp_path / "fictional.pdf",
        origin=None,
    )

    assert cli._ingest(
        tmp_path / "kdb.toml",
        tmp_path,
        args,
    ) == 1



# --- AI-assisted timeout compatibility tests ---

def test_remediation_timeout_preserves_factory_contract():
    model = scripted({"facts": []})[0]

    settings = {
        "openai_reasoning_effort": "none"
    }

    agent = ingest.make_agent(
        model,
        settings=settings,
    )

    assert agent.model_settings == settings


def test_remediation_execution_timeout_defaults(paper):
    from types import SimpleNamespace

    captured = {}

    class FakeAgent:
        model_settings = {}

        def run_sync(self, *args, **kwargs):
            captured.update(kwargs)

            return SimpleNamespace(
                output=ingest.ChunkFacts(facts=[])
            )

    agent = FakeAgent()

    ingest.extract(
        agent,
        paper,
        [1],
        "Fictional input",
    )

    assert captured["model_settings"]["timeout"] == 180.0
    assert captured["timeout"] == 600.0
    assert agent.model_settings == {}


def test_remediation_execution_preserves_custom_settings(paper):
    from types import SimpleNamespace

    captured = {}

    class FakeAgent:
        model_settings = {
            "timeout": 120.0,
            "temperature": 0.0,
            "openai_reasoning_effort": "none",
        }

        def run_sync(self, *args, **kwargs):
            captured.update(kwargs)

            return SimpleNamespace(
                output=ingest.ChunkFacts(facts=[])
            )

    agent = FakeAgent()
    before = dict(agent.model_settings)

    ingest.extract(
        agent,
        paper,
        [1],
        "Fictional input",
    )

    assert captured["model_settings"] == before
    assert captured["timeout"] == 600.0
    assert agent.model_settings == before


def test_remediation_timeout_logged_and_propagated(
    paper, caplog
):
    import logging

    class TimeoutAgent:
        def run_sync(self, *args, **kwargs):
            raise TimeoutError("Synthetic timeout")

    with caplog.at_level(logging.ERROR):
        with pytest.raises(
            TimeoutError,
            match="Synthetic timeout",
        ):
            ingest.extract(
                TimeoutAgent(),
                paper,
                [1],
                "Fictional input",
            )

    assert "Extraction timeout" in caplog.text


def test_incremental_real_contested_persistence(
    ctx, paper, initialized
):
    """Exercise actual DuckLake actions using test fixtures."""

    import json
    import hashlib
    from copy import deepcopy

    import pdfplumber
    import pytest

    from kdb_tools.actions.objects import (
        RegisterMedia,
        UpsertObjects,
    )

    from kdbagent.contested_records import (
        ContradictionDecision,
        persist_verified_contest,
    )

    from kdbagent.incremental_screening import (
        screen_incoming_results,
    )

    from kdbagent.record_merge import evidence_list

    seed_robotics_terms(ctx)

    con = ctx.lake.con

    # Reuse only the existing synthetic test PDF.
    # Never access the actual research corpus.

    RegisterMedia().submit(ctx, {
        "path": str(paper.relative_to(ctx.root)),
        "origin": "synthetic incremental test fixture",
    })

    digest = hashlib.sha256(
        paper.read_bytes()
    ).hexdigest()

    with pdfplumber.open(paper) as document:

        words = document.pages[0].extract_words()

        assert len(words) >= 4

        def make_evidence(word):

            return {
                "sha256": digest,
                "page": 1,
                "bbox": [
                    word["x0"],
                    word["top"],
                    word["x1"],
                    word["bottom"],
                ],
                "quote": word["text"],
            }

        first_word = words[0]

        second_word = next(
            word for word in words[1:]
            if word["text"] != first_word["text"]
        )

        evidence_a = make_evidence(first_word)
        evidence_b = make_evidence(second_word)

    def submit(kind, rows):

        params = {
            "class_iri": (
                "https://kdb.aegean.ai/vla/classes/"
                + kind
            ),
            "rows": rows,
        }

        action = UpsertObjects()

        plan = action.dry_run(ctx, params)

        return action.submit(ctx, params, plan)

    def read_row(table, iri):

        cursor = con.execute(
            "SELECT * FROM main." + table
            + " WHERE iri = ?",
            [iri],
        )

        columns = [
            item[0] for item in cursor.description
        ]

        values = cursor.fetchone()

        assert values is not None

        return dict(zip(columns, values))

    def snapshot():

        tables = (
            "papers",
            "models",
            "datasets",
            "trained_on",
            "results",
            "contested",
            "computations",
            "analyses",
        )

        result = {}

        for table in tables:

            rows = con.execute(
                "SELECT * FROM main." + table
                + " ORDER BY iri"
            ).fetchall()

            encoded = json.dumps(
                rows,
                default=str,
                sort_keys=True,
            ).encode()

            result[table] = {
                "count": len(rows),
                "sha256": hashlib.sha256(
                    encoded
                ).hexdigest(),
            }

        return result

    def action_ids():

        return {
            item[0]
            for item in con.execute(
                "SELECT action_id FROM kdb.action_log"
            ).fetchall()
        }

    model_iri = (
        ctx.iri_base
        + "models/synthetic-incremental-model"
    )

    unrelated_iri = (
        ctx.iri_base
        + "models/synthetic-unrelated-model"
    )

    submit("model", [
        {
            "iri": model_iri,
            "title": "Synthetic Incremental Model",
            "evidence": [evidence_a],
        },
        {
            "iri": unrelated_iri,
            "title": "Synthetic Unrelated Model",
            "evidence": [evidence_b],
        },
    ])

    conditions = {
        "model": model_iri,
        "task": ROBOTICS + "tasks/pick-and-place",
        "benchmark": ROBOTICS + "benchmarks/libero",
        "suite": ROBOTICS + "benchmarks/libero-long",
        "embodiment": (
            ROBOTICS + "embodiments/franka-panda"
        ),
        "metric": "success rate (percent)",
        "trials_reported": False,
    }

    old = {
        **conditions,
        "iri": (
            ctx.iri_base
            + "results/synthetic-incremental-a"
        ),
        "title": "Synthetic test result A",
        "value": 75.0,
        "evidence": [evidence_a],
    }

    new = {
        **conditions,
        "iri": (
            ctx.iri_base
            + "results/synthetic-incremental-b"
        ),
        "title": "Synthetic test result B",
        "value": 65.0,
        "evidence": [evidence_b],
    }

    submit("result", [old])

    # Actual SQL-based screening against the lake.

    candidates = screen_incoming_results(
        ctx, [new]
    )

    assert len(candidates) == 1

    assert candidates[0]["classification"] == (
        "POTENTIAL_CONFLICT"
    )

    assert not candidates[0][
        "scientific_contradiction_verified"
    ]

    assert not candidates[0][
        "persistence_authorized"
    ]

    print("Actual lake conflict screening: PASS")

    submit("result", [new])

    old = read_row("results", old["iri"])
    new = read_row("results", new["iri"])

    before = snapshot()
    history_before = action_ids()

    # Explicit authorization applies ONLY to this
    # synthetic mechanical persistence test.

    decision = ContradictionDecision(
        verified=True,
        reason=(
            "Synthetic persistence test authorization; "
            "not a real scientific contradiction"
        ),
        claim_index=0,
        dispute_index=0,
    )

    contested_iri = persist_verified_contest(
        ctx, old, new, decision
    )

    after = snapshot()
    history_after = action_ids()

    contested = read_row(
        "contested", contested_iri
    )

    assert contested["claim"] == (
        old["iri"] + "#evidence/0"
    )

    disputes = contested["disputed_by"]

    if isinstance(disputes, str):
        disputes = json.loads(disputes)

    assert list(disputes) == [
        new["iri"] + "#evidence/0"
    ]

    assert len(
        evidence_list(contested["evidence"])
    ) == 2

    assert after["contested"]["count"] == (
        before["contested"]["count"] + 1
    )

    assert len(
        history_after - history_before
    ) == 1

    print("Actual contested persistence: PASS")
    print("Both evidence sources preserved: PASS")
    print("Action log insertion: PASS")

    action_id = next(
        iter(history_after - history_before)
    )

    logged = con.execute(
        """
        SELECT row_edits
        FROM kdb.action_log
        WHERE action_id = ?
        """,
        [action_id],
    ).fetchone()

    assert logged is not None
    assert contested_iri in str(logged[0])

    print("Logged contested row identity: PASS")

    for table in before:

        if table != "contested":
            assert before[table] == after[table]

    print("Unrelated scientific tables preserved: PASS")

    # Repeat the identical operation.

    repeated_iri = persist_verified_contest(
        ctx, old, new, decision
    )

    assert repeated_iri == contested_iri
    assert snapshot() == after
    assert action_ids() == history_after

    print("Repeated persistence idempotence: PASS")

    # Reject a decision that has not been verified.

    unverified = ContradictionDecision(
        verified=False,
        reason="Unverified synthetic decision",
        claim_index=0,
        dispute_index=0,
    )

    with pytest.raises(
        ValueError, match="not verified"
    ):
        persist_verified_contest(
            ctx, old, new, unverified
        )

    assert snapshot() == after
    assert action_ids() == history_after

    print("Unverified contradiction rejected: PASS")

    # Reject a reference to a nonexistent row.

    missing = deepcopy(new)

    missing["iri"] = (
        ctx.iri_base
        + "results/nonexistent-synthetic-row"
    )

    with pytest.raises(
        ValueError, match="missing or ambiguous"
    ):
        persist_verified_contest(
            ctx, old, missing, decision
        )

    assert snapshot() == after
    assert action_ids() == history_after

    print("Missing evidence reference rejected: PASS")

    # Reject altered evidence that does not match
    # the evidence already stored in the lake.

    changed = deepcopy(new)

    changed["evidence"] = deepcopy(
        evidence_list(new["evidence"])
    )

    changed["evidence"][0]["quote"] = (
        "Altered synthetic evidence"
    )

    with pytest.raises(
        ValueError, match="differs"
    ):
        persist_verified_contest(
            ctx, old, changed, decision
        )

    assert snapshot() == after
    assert action_ids() == history_after

    print("Altered evidence rejected: PASS")
    print("Rejected operations caused no writes: PASS")

    # Confirm persistence survives reopening.

    ctx.lake.close()

    ctx.lake = Lake.open(
        load_config(initialized / "kdb.toml")
    )

    con = ctx.lake.con

    assert snapshot() == after
    assert action_ids() == history_after

    print("Database reopen persistence: PASS")
    print("REAL DUCKLAKE INTEGRATION: PASS")
