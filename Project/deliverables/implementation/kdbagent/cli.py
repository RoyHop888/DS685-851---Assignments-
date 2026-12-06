"""The kdb command: lake init, ingest, ask, export and history.

kdb finds kdb.toml in the current folder or the nearest folder above it, and the kDB in the kdb
folder next to it, so you can run it from anywhere inside your project.
"""

from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path

import duckdb
from kdb_tools import config, guard
from kdb_tools.actions import Failed
from kdb_tools.actions.objects import UpsertObjects
from kdb_tools.export import ExportError, export
from pydantic_ai.exceptions import AgentRunError

from . import ask, ingest, history
from . import lake as KL


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="kdb")
    p.add_argument("--config", type=Path, help="kdb.toml; default: the nearest one in or above this folder")
    p.add_argument("--kdb", type=Path, help="the kDB bundle; default: the kdb folder next to kdb.toml")
    sub = p.add_subparsers(dest="cmd", required=True)
    lake = sub.add_parser("lake", help="set up your lake").add_subparsers(dest="lake_cmd", required=True)
    init = lake.add_parser("init", help="make the lake, seed the ontologies and bind the tables")
    init.add_argument("--team", required=True, help="your team or student id, such as team-7; it goes into every IRI")
    i = sub.add_parser("ingest", help="add one paper to the lake")
    i.add_argument("pdf", type=Path)
    i.add_argument("--origin", help="where the PDF came from; default: its arXiv page")
    i.add_argument("--local-hybrid", action="store_true", help="use bounded local evidence-grounded model ingestion")
    i.add_argument("--max-pages", type=int, default=5, help="maximum PDF pages for local hybrid ingestion")
    i.add_argument("--max-facts", type=int, default=3, help="maximum candidate attempts for local hybrid ingestion")
    a = sub.add_parser("ask", help="answer a question from the lake")
    a.add_argument("question")
    a.add_argument("--local-constrained", action="store_true", help="use free local constrained evidence retrieval and answering")
    a.add_argument("--show", action="store_true", help="show each cited region with its highlight")
    a.add_argument("--save", action="store_true", help="file the answer back into the lake as an Analysis row")
    e = sub.add_parser("export", help="write the lake into a folder to submit, such as your shared Drive folder")
    e.add_argument("out", type=Path)
    sub.add_parser("history", help="list earlier questions, answers and citations")
    args = p.parse_args(argv)
    toml = args.config or KL.find_config()
    root = args.kdb or toml.absolute().parent / "kdb"
    name = "lake init" if args.cmd == "lake" else args.cmd
    try:
        if args.cmd == "history":
            entries = history.recent(history.history_path(toml))
            if not entries:
                print("No questions in history.")
            for entry in entries:
                print(f"[{entry['id']}] {entry['created_at']}")
                print(f"Question: {entry['question']}")
                print(f"Answer: {entry['answer']}")
                if entry["saved_analysis_iri"]:
                    print(f"Analysis: {entry['saved_analysis_iri']}")
            return 0
        if args.cmd == "lake":
            for line in KL.init(toml, root, args.team):
                print(line)
            print(f"the lake of {args.team} is ready")
        elif args.cmd == "export":
            print(f"exported to {export(KL.lake_config(toml), root, args.out)}")
        elif args.cmd == "ingest":
            return _ingest(toml, root, args)
        else:
            cfg = config.load(toml)
            guard.check(args.question, cfg.context)
            ctx = KL.open_context(toml, root, model=cfg.model)
            analysis_iri = None
            try:
                if args.local_constrained:
                    from kdbagent.constrained_ask import constrained_answer

                    print(
                        "[QA] Database opened; starting constrained retrieval",
                        file=sys.stderr,
                        flush=True,
                    )

                    out = constrained_answer(ctx, args.question)

                    print(
                        "[QA] Answer generation completed",
                        file=sys.stderr,
                        flush=True,
                    )
                else:
                    out = ask.answer(
                        ask.make_agent(
                            config.model_from(cfg),
                            config.settings_from(cfg),
                        ),
                        ctx,
                        args.question,
                    )

                from kdb_tools.tools import KdbTools
                from kdbagent.numerical_citation_guard import enforce_answer

                guard_tools = KdbTools(ctx.root, ctx=ctx)

                out = enforce_answer(
                    out,
                    guard_tools.get_object,
                    emit=lambda status: print(
                        "[CLI CITATION GUARD]",
                        status,
                        file=sys.stderr,
                        flush=True,
                    ),
                )

                if args.save and out.answerable and out.claims:
                    analysis_iri = (
                        ctx.iri_base + "analyses/" + uuid.uuid4().hex
                    )
                    cited_rows = list(dict.fromkeys(
                        claim.object for claim in out.claims
                    ))
                    params = {
                        "class_iri": "https://kdb.aegean.ai/vla/classes/analysis",
                        "rows": [{
                            "iri": analysis_iri,
                            "title": args.question[:200],
                            "question": args.question,
                            "answer": " ".join(
                                claim.text for claim in out.claims
                            ),
                            "drew_on": cited_rows,
                        }],
                    }
                    action = UpsertObjects()
                    plan = action.dry_run(ctx, params)
                    action.submit(ctx, params, plan)
                elif args.save:
                    print(
                        "No supported claims; Analysis not saved.",
                        file=sys.stderr,
                    )
            finally:
                ctx.lake.close()

            history.record(
                history.history_path(toml),
                args.question,
                out.model_dump(mode="json"),
                saved_analysis_iri=analysis_iri,
            )
            print(out.model_dump_json(indent=1))
            if analysis_iri:
                print(f"Saved Analysis: {analysis_iri}")

            if args.show:
                from kdb_tools.tools import KdbTools

                evidence_ctx = KL.open_context(toml, root)
                try:
                    tools = KdbTools(evidence_ctx.root, ctx=evidence_ctx)

                    for number, claim in enumerate(out.claims, 1):
                        print(f"\\nCLAIM {number}: {claim.text}")
                        print(f"Source row: {claim.object}")

                        row = tools.get_object(claim.object)
                        if not row:
                            print("Source row unavailable.")
                            continue

                        entries = row.get("evidence") or []

                        for index in claim.evidence:
                            if not 0 <= index < len(entries):
                                print(f"Evidence {index}: unavailable")
                                continue

                            entry = entries[index]

                            print(f"Evidence index: {index}")
                            print(f"PDF SHA256: {entry.get('sha256')}")
                            print(f"Page: {entry.get('page')}")
                            print(f"Quote: {entry.get('quote')}")
                            print("Evidence value:", entry.get("value"))
                            print(f"Bounding box: {entry.get('bbox')}")
                finally:
                    evidence_ctx.lake.close()
    except NotImplementedError as e:
        print(f"kdb {name}: not written yet: {e}", file=sys.stderr)
        return 2
    except FileNotFoundError as e:
        if Path(e.filename or "") != toml:
            raise
        print(f"kdb {name}: there is no {toml}; copy kdb.toml.example to kdb.toml", file=sys.stderr)
        return 1
    except AgentRunError as e:  # the model gave up, ran out of retries or hit a usage limit
        print(f"kdb {name}: the model run failed: {e}", file=sys.stderr)
        return 1
    except (KL.LakeError, ExportError, Failed, config.ConfigError, guard.PromptTooLong, duckdb.Error) as e:
        print(f"kdb {name}: {e}", file=sys.stderr)
        return 1
    return 0




def _ingest_local_hybrid(toml: Path, root: Path, args) -> int:
    import subprocess
    from kdbagent import hybrid_ingest as h
    if not 1 <= args.max_pages <= 50 or not 1 <= args.max_facts <= 20:
        print("Invalid local hybrid processing limits", file=sys.stderr)
        return 1
    pdf = args.pdf.absolute()
    if not pdf.is_file():
        print("PDF not found:", pdf, file=sys.stderr)
        return 1
    ctx = KL.open_context(toml, root, model="qwen2.5:3b")
    try:
        entities = [dict(iri=iri, title=title, kind="models") for iri, title in ctx.lake.con.execute("SELECT iri,title FROM main.models WHERE title IS NOT NULL").fetchall()]
        print("Known model entities:", len(entities), flush=True)
        candidates = h.match_entities(h.extract_candidates(pdf, args.max_pages), entities)
        print("Matched evidence passages:", len(candidates), flush=True)
        eligible = []
        for record in candidates:
            matches = [entity for entity in record["entities"] if h.verify_numeric_claim(entity["title"], record["quote"], record["quote"])]
            if matches:
                eligible.append(dict(record, entities=matches))
        print("Independently eligible passages:", len(eligible), flush=True)
        if not eligible:
            print("No independently supported parameter claims; no records written")
            return 1
        h.preload_model()
        facts, rejected = h.construct_model_facts(h.make_local_agent(), pdf, eligible, limit=args.max_facts)
        print("Accepted facts:", len(facts), "Rejected candidates:", len(rejected), flush=True)
        if not facts:
            print("No accepted facts; no records written")
            return 1
        from .scientific_ingestion_gate import validate_before_registration
        from .scientific_validation import ScientificValidationError

        try:
            facts = validate_before_registration(ctx, pdf, facts)
        except ScientificValidationError as exc:
            print(f"Scientific hybrid ingestion: FAIL - {exc}")
            return 1

        paper = h.register(ctx, pdf, origin=args.origin)
        rows = h.write_rows(ctx, paper, facts)
        checked = h.check(ctx, rows)
        print("Rows written:", len(rows))
        print("Validation:", checked)
        scientific_rows = {
            row for row in rows
            if row.split("/", 1)[0] in {
                "models", "datasets", "trained_on", "results"
            }
        }
        return 1 if (
            checked.errors
            or checked.warnings
            or not scientific_rows
        ) else 0
    finally:
        ctx.lake.close()
        subprocess.run(["ollama", "stop", "qwen2.5:3b"], timeout=30, check=False)

def _ingest(toml: Path, root: Path, args) -> int:
    if getattr(args, "local_hybrid", False):
        return _ingest_local_hybrid(toml, root, args)
    cfg = config.load(toml)
    agent = ingest.make_agent(config.model_from(cfg), root, config.settings_from(cfg))
    ctx = KL.open_context(toml, root, model=cfg.model)
    from .scientific_validation import ScientificValidationError

    try:
        done = ingest.ingest(ctx, args.pdf, agent, cfg.context, origin=args.origin)
    except ScientificValidationError as exc:
        print(f"Scientific ingestion: FAIL - {exc}")
        return 1
    finally:
        ctx.lake.close()
    print(f"{len(done.facts)} facts, {len(done.rows)} rows written")
    for problem in done.checked.errors + done.checked.warnings:
        print(f"{problem.level} {problem.rule} {problem.path}: {problem.message}")
    scientific_tables = {
        "models", "datasets", "trained_on", "results"
    }
    scientific_rows = {
        row for row in done.rows
        if row.split("/", 1)[0] in scientific_tables
    }

    print("Scientific row paths:", len(scientific_rows))

    if done.checked.errors or done.checked.warnings:
        print("Scientific ingestion: FAIL - validation findings")
        return 1

    if not done.facts or not scientific_rows:
        print("Scientific ingestion: FAIL - no scientific records")
        return 1

    print("Scientific ingestion: candidate acceptance PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
