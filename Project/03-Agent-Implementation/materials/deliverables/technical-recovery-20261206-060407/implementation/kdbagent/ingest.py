"""ingest <pdf>: read one paper and add what it says to your lake.

What the starter does: it registers the PDF in the lake's media table with the RegisterMedia
action, so every row can cite it by its sha256. Then it reads the paper a few pages at a time with
the extraction agent from kdb-tools, whose output is your typed facts. Every fact is a
kdb_tools.agent.Quote, so the agent sends back any quote that is not on the page it names. Last,
it checks the rows you wrote with okf-validate and okf-ground.

What is yours: better instructions, how pages are chunked, table cells, ontology terms, aliases,
contested claims, and write_rows, which turns the facts into rows of the VLA tables.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import logging
from collections import Counter
from pathlib import Path
from typing import Literal

from kdb_tools import guard
from kdb_tools.actions import Context
from kdb_tools.actions.objects import RegisterMedia, UpsertObjects
from kdb_tools.agent import Chunk, Quote, extraction_agent, pdf_chunks
from kdb_tools.media import sha256_of
from kdb_tools.annotate import highlight
from kdb_tools.locate import find_quote
import pdfplumber
from kdb_tools.tools import Checked, KdbTools
from pydantic import BaseModel, Field
from pydantic_ai import Agent, NativeOutput
from pydantic_ai.exceptions import AgentRunError

logger = logging.getLogger(__name__)

MODEL_REQUEST_TIMEOUT_SECONDS = 180.0
CHUNK_RUN_TIMEOUT_SECONDS = 600.0

# Inside the agent construction:



class Fact(Quote):
    entity: str = Field(description="The entity named in the paper")
    kind: Literal["model", "dataset", "benchmark", "trained_on", "result"]
    sentence: str = Field(description="One factual sentence supported by the exact quotation")

    model_name: str | None = Field(default=None, description="Model explicitly named in a training relationship or result")
    dataset_name: str | None = Field(default=None, description="Training dataset explicitly named in the quotation")
    dataset_role: str | None = Field(default=None, description="Training dataset role, when explicitly stated")
    collection_method: str | None = Field(
        default=None,
        description="How the dataset was collected, only when explicitly supported by the quotation"
    )

    benchmark_name: str | None = Field(default=None, description="Benchmark explicitly named in the result")
    task_name: str | None = Field(default=None, description="Task explicitly named in the result")
    suite_name: str | None = Field(
        default=None,
        description="Evaluation suite explicitly identified in the paper"
    )
    embodiment_name: str | None = Field(
        default=None,
        description="Robot embodiment explicitly identified in the paper"
    )
    metric: str | None = Field(default=None, description="Reported evaluation metric")
    value: float | None = Field(default=None, description="Numerical result explicitly reported in the paper")
    trials: int | None = Field(default=None, description="Number of evaluation trials, if reported")


class ChunkFacts(BaseModel):
    facts: list[Fact] = Field(default_factory=list)


INSTRUCTIONS = (
    "Extract verifiable facts from research papers about vision-language-action robotics. "
    "Every fact must contain a short, exact, contiguous quotation copied verbatim "
    "from the provided page text, preserving capitalization, punctuation, "
    "spacing, and line breaks. Do not paraphrase, reconstruct, normalize, "
    "or combine text from different lines in the quote field. "
    "Prefer one short sentence or phrase that directly supports the fact. "
    "Avoid tables unless you can copy an exact contiguous substring. "
    "If you cannot find an exact quotation, omit that fact. "
    "Never invent quotations, entities, numbers, or relationships. "
    "Use kind='model' for descriptions of robotics models and kind='dataset' "
    "for descriptions of datasets. "
    "Use kind='trained_on' only when the paper explicitly identifies a model "
    "and a dataset used to train it. Fill model_name and dataset_name, and "
    "dataset_role only if stated. "
    "Use kind='result' when the paper explicitly reports a numerical evaluation "
    "result. Fill model_name, value, metric, benchmark_name, suite_name, "
    "task_name, and embodiment_name only when supported by the paper. "
    "Include trials only when explicitly reported. "
    "For dataset facts, fill collection_method only when the quotation "
    "explicitly supports how the dataset was collected. "
    "Use kind='benchmark' for benchmark descriptions without numerical results. "
    "Leave unsupported optional fields as null. "
    "Do not interpret a benchmark dataset as a training dataset without evidence. "
    "Do not convert or estimate numerical values. "
    "Each sentence must accurately summarize its supporting quotation."
)

@dataclass
class Paper:
    """The paper being ingested, as the lake knows it."""

    pdf: Path
    sha256: str  # its key in kdb.media; every MediaRef that cites the paper names it

    @property
    def arxiv_id(self) -> str:
        return self.pdf.stem  # the library keeps each paper as papers/<arxiv-id>.pdf


@dataclass
class Ingested:
    paper: Paper
    facts: list[Fact]
    rows: list[str]  # what write_rows wrote, each as <table>/<iri>
    checked: Checked = field(default_factory=Checked)  # okf-validate and okf-ground on those rows only


def make_agent(model, root: Path | None = None, settings: dict | None = None) -> Agent[Chunk, ChunkFacts]:
    """The chunk agent. Given the kDB root, it can also call find_quote, find_value, find_cell and check_pages
    from kdb-tools, so it can look a quote up before it answers instead of being sent back."""
    import os

    if os.environ.get("KDB_RECOVERABLE_EXTRACTION") == "1":
        from .recoverable_extraction import (
            make_recoverable_agent,
        )

        return make_recoverable_agent(
            model,
            ChunkFacts,
            INSTRUCTIONS,
            root=root,
            settings=settings,
        )

    return extraction_agent(model, NativeOutput(ChunkFacts), INSTRUCTIONS, root=root, settings=settings)


def extract(agent: Agent[Chunk, ChunkFacts], pdf: Path, pages: list[int], prompt: str) -> ChunkFacts:
    try:
        effective_settings = dict(
            getattr(agent, "model_settings", None) or {}
        )

        effective_settings.setdefault(
            "timeout",
            MODEL_REQUEST_TIMEOUT_SECONDS,
        )

        result = agent.run_sync(
            prompt,
            deps=Chunk(pdf, pages),
            model_settings=effective_settings,
            timeout=CHUNK_RUN_TIMEOUT_SECONDS,
        )
        logger.info(
            "Extraction completed: pages=%s facts=%d",
            pages,
            len(result.output.facts),
        )
        return result.output
    except TimeoutError:
        logger.exception(
            "Extraction timeout: pages=%s",
            pages,
        )
        raise
    except Exception as exc:
        logger.exception(
            "Extraction failed: pages=%s",
            pages,
        )
        logger.warning(
            "Extraction failure category: %s",
            type(exc).__name__,
        )
        raise


def register(ctx: Context, pdf: Path, origin: str | None = None) -> Paper:
    """The PDF in kdb.media. Registering the same file again changes nothing."""
    pdf = Path(pdf).absolute()
    RegisterMedia().submit(ctx, {"path": str(pdf), "origin": origin or f"https://arxiv.org/abs/{pdf.stem}"})
    return Paper(pdf, sha256_of(pdf.read_bytes()))


def ingest(ctx: Context, pdf: Path, agent: Agent[Chunk, ChunkFacts], context: int, pages_per_chunk: int = 1,
           origin: str | None = None) -> Ingested:
    pdf = Path(pdf).absolute()
    facts: list[Fact] = []

    import os

    checkpoint = None

    if os.environ.get("KDB_RECOVERABLE_EXTRACTION") == "1":

        from .recoverable_extraction import (
            ExtractionCheckpoint,
            checkpointed_extract,
        )

        directory = os.environ.get(
            "KDB_EXTRACTION_CHECKPOINT_DIR"
        )

        identity = os.environ.get(
            "KDB_EXTRACTION_RUN_ID"
        )

        if not directory or not identity:
            raise RuntimeError(
                "Recoverable extraction requires a "
                "checkpoint directory and run identity"
            )

        checkpoint = ExtractionCheckpoint(
            directory,
            pdf,
            identity,
            ChunkFacts,
        )

    for chunk, prompt in pdf_chunks(pdf, pages_per_chunk):

        guard.check(prompt, context)

        if checkpoint is None:

            output = extract(
                agent, pdf, chunk.pages, prompt
            )

        else:

            output = checkpointed_extract(
                checkpoint,
                extract,
                agent,
                pdf,
                chunk.pages,
                prompt,
            )

        facts += output.facts

    if not facts:
        raise AgentRunError("No scientific facts extracted")

    from .scientific_ingestion_gate import validate_before_registration

    # Optional focused numerical extraction.
    import os as _numerical_os
    import logging as _numerical_logging
    import pdfplumber as _numerical_pdfplumber

    if _numerical_os.environ.get(
        "KDB_NUMERICAL_EXTRACTION"
    ) == "1":

        from .numerical_extraction import (
            extract_numerical_candidates,
            merge_candidates,
        )

        from .recoverable_extraction import (
            ExtractionCheckpoint,
            checkpointed_extract,
        )

        from pathlib import Path as _NumericalPath

        _numerical_checkpoint = ExtractionCheckpoint(
            _NumericalPath(
                _numerical_os.environ[
                    "KDB_NUMERICAL_CHECKPOINT_DIR"
                ]
            ),
            pdf,
            _numerical_os.environ[
                "KDB_NUMERICAL_RUN_ID"
            ],
            ChunkFacts,
        )

        with _numerical_pdfplumber.open(pdf) as _doc:
            _numerical_pages = [
                (number, page.extract_text() or "")
                for number, page in enumerate(
                    _doc.pages, 1
                )
            ]

        def _extract_numerical_page(
            document, pages, prompt
        ):
            return checkpointed_extract(
                checkpoint=_numerical_checkpoint,
                extract=extract,
                agent=agent,
                pdf=document,
                pages=pages,
                prompt=prompt,
            )

        _numerical_facts, _numerical_summary = (
            extract_numerical_candidates(
                pdf,
                _numerical_pages,
                _extract_numerical_page,
                lambda prompt: guard.check(
                    prompt, context
                ),
            )
        )

        facts = merge_candidates(
            facts, _numerical_facts
        )

        _numerical_logging.getLogger(__name__).info(
            "Focused numerical extraction: %s",
            _numerical_summary,
        )

    facts = validate_before_registration(ctx, pdf, facts)
    paper = register(ctx, pdf, origin)
    rows = write_rows(ctx, paper, facts)
    return Ingested(paper, facts, rows, check(ctx, rows))


def check(ctx: Context, rows: list[str]) -> Checked:
    """okf-validate and okf-ground on these rows only, so an error an earlier ingest left does not fail this one.

    Name each row <table>/<iri>: that is the path of every finding on it."""
    return KdbTools(ctx.root, ctx=ctx).check_pages(rows) if rows else Checked()



COLLECTION_METHODS = {
    "human-collected": "https://kdb.aegean.ai/datasets/collection/human-collected",
    "pooled": "https://kdb.aegean.ai/datasets/collection/pooled",
    "programmatically-generated": "https://kdb.aegean.ai/datasets/collection/programmatically-generated",
    "simulated": "https://kdb.aegean.ai/datasets/collection/simulated",
    "cross-embodiment-pooling": "https://kdb.aegean.ai/vla-datasets/collection/cross-embodiment-pooling",
    "scripted-policy": "https://kdb.aegean.ai/vla-datasets/collection/scripted-policy",
    "simulated-teleoperation": "https://kdb.aegean.ai/vla-datasets/collection/simulated-teleoperation",
    "teleoperation": "https://kdb.aegean.ai/vla-datasets/collection/teleoperation",
}


RESULT_TERMS = {
    "benchmark": {
        "libero": "https://kdb.aegean.ai/robotics/benchmarks/libero",
    },
    "suite": {
        "libero-long": "https://kdb.aegean.ai/robotics/benchmarks/libero-long",
    },
    "task": {
        "pick-and-place": "https://kdb.aegean.ai/robotics/tasks/pick-and-place",
    },
    "embodiment": {
        "franka-panda": "https://kdb.aegean.ai/robotics/embodiments/franka-panda",
    },
}


def write_rows(ctx: Context, paper: Paper, facts: list[Fact]) -> list[str]:
    """Write grounded paper, model and dataset records."""

    base = "https://kdb.aegean.ai/vla/classes/"
    written = []
    rejections = Counter()

    def slug(value: str) -> str:
        return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")

    def upsert(kind: str, rows: list[dict]) -> None:
        if not rows:
            return
        from kdbagent.record_merge import merge_record
        table = {
            "paper": "papers",
            "model": "models",
            "dataset": "datasets",
            "trained-on": "trained_on",
            "result": "results",
        }[kind]
        consolidated = {}
        for row in rows:
            iri = row["iri"]
            if iri in consolidated:
                consolidated[iri] = merge_record(consolidated[iri], row)
                continue
            cursor = ctx.lake.con.execute("SELECT * FROM main." + table + " WHERE iri = ?", [iri])
            columns = [c[0] for c in cursor.description]
            existing = cursor.fetchone()
            if existing is not None:
                previous = dict(zip(columns, existing))
                merged = merge_record(previous, row)
                consolidated[iri] = {key: merged[key] for key in row}
            else:
                consolidated[iri] = row
        rows = list(consolidated.values())
        action = UpsertObjects()
        params = {"class_iri": base + kind, "rows": rows}
        plan = action.dry_run(ctx, params)
        action.submit(ctx, params, plan)
        written.extend(f"{table}/{row['iri']}" for row in rows)

    paper_iri = ctx.iri_base + "papers/" + paper.arxiv_id

    upsert("paper", [{
        "iri": paper_iri,
        "title": paper.arxiv_id,
        "arxiv_id": paper.arxiv_id,
        "media": paper.sha256,
    }])

    grouped = {}

    with pdfplumber.open(paper.pdf) as pdf:
        for fact in facts:
            if fact.kind not in (
                "model", "dataset", "benchmark", "trained_on", "result"
            ):
                rejections["unsupported_fact_kind"] += 1
                continue
            if fact.kind == "benchmark":
                rejections["benchmark_mapping_not_implemented"] += 1
                continue

            if not 1 <= fact.page <= len(pdf.pages):
                raise ValueError(f"Invalid page {fact.page}: {fact.entity}")

            boxes = find_quote(pdf.pages[fact.page - 1], fact.quote)

            if not boxes:
                raise ValueError(
                    f"Quote not found on page {fact.page}: {fact.quote}"
                )

            bbox = boxes[0]
            key = (fact.kind, fact.entity.strip())
            grouped.setdefault(key, []).append((fact, bbox))

    marks = []
    for (kind, entity), items in grouped.items():
        for fact, bbox in items:
            marks.append((fact.page, fact.quote, entity, bbox))

    if marks:
        annotated = ctx.root / "annotated" / paper.pdf.name
        results = highlight(paper.pdf, annotated, marks)

        if not all(results):
            raise ValueError("One or more PDF highlights failed")

        RegisterMedia().submit(ctx, {
            "path": str(annotated.relative_to(ctx.root)),
            "origin": "highlights by kdb ingest",
            "annotates": paper.sha256,
        })

    for kind in ("model", "dataset"):
        rows = []

        for (fact_kind, entity), items in grouped.items():
            if fact_kind != kind:
                continue

            evidence = [
                {
                    "sha256": paper.sha256,
                    "page": fact.page,
                    "bbox": bbox,
                    "quote": fact.quote,
                }
                for fact, bbox in items
            ]

            description = " ".join(
                dict.fromkeys(fact.sentence for fact, _ in items)
            )

            extra = {}
            if kind == "dataset":
                methods = sorted({
                    COLLECTION_METHODS[fact.collection_method.strip().lower()]
                    for fact, _ in items
                    if fact.collection_method
                    and fact.collection_method.strip().lower() in COLLECTION_METHODS
                })
                if not methods:
                    rejections["missing_collection_method"] += len(items)
                    continue
                extra["collection"] = methods

            rows.append({
                "iri": ctx.iri_base + kind + "s/" + slug(entity),
                "title": entity,
                "description": description,
                "evidence": evidence,
                **extra,
            })

        upsert(kind, rows)


    # Training relationships: only explicitly identified model/dataset pairs.
    training_rows = []
    result_rows = []

    def evidence_for(fact, bbox):
        return [{
            "sha256": paper.sha256,
            "page": fact.page,
            "bbox": bbox,
            "quote": fact.quote,
        }]

    for (kind, entity), items in grouped.items():
        if kind == "trained_on":
            for fact, bbox in items:
                if not fact.model_name or not fact.dataset_name:
                    rejections["missing_training_reference"] += 1
                    continue

                roles = {
                    "pretraining": "https://kdb.aegean.ai/datasets/roles/pretraining",
                    "pre-training": "https://kdb.aegean.ai/datasets/roles/pretraining",
                    "fine-tuning": "https://kdb.aegean.ai/datasets/roles/fine-tuning",
                    "finetuning": "https://kdb.aegean.ai/datasets/roles/fine-tuning",
                    "co-training": "https://kdb.aegean.ai/datasets/roles/co-training",
                    "cross-embodiment pretraining": "https://kdb.aegean.ai/vla-datasets/roles/cross-embodiment-pretraining",
                    "lora fine-tuning": "https://kdb.aegean.ai/vla-datasets/roles/lora-fine-tuning",
                    "web-data co-fine-tuning": "https://kdb.aegean.ai/vla-datasets/roles/web-data-co-fine-tuning",
                }
                role = roles.get((fact.dataset_role or "").strip().lower())
                if role is None:
                    rejections["unknown_dataset_role"] += 1
                    continue

                model_iri = ctx.iri_base + "models/" + slug(fact.model_name)
                dataset_iri = ctx.iri_base + "datasets/" + slug(fact.dataset_name)

                matches = ctx.lake.con.execute(
                    "SELECT iri FROM main.trained_on WHERE model = ? AND dataset = ? AND role = ?",
                    [model_iri, dataset_iri, role],
                ).fetchall()
                if len(matches) > 1:
                    raise ValueError("Ambiguous existing training relationship")
                relationship_iri = matches[0][0] if matches else (
                    ctx.iri_base + "trained-on/"
                    + slug(fact.model_name) + "-"
                    + slug(fact.dataset_name) + "-"
                    + slug(role.rsplit("/", 1)[-1])
                )
                training_rows.append({
                    "iri": relationship_iri,
                    "model": model_iri,
                    "dataset": dataset_iri,
                    "role": role,
                    "evidence": evidence_for(fact, bbox),
                })

        elif kind == "result":
            for index, (fact, bbox) in enumerate(items):
                if not fact.model_name or fact.value is None or not fact.metric:
                    rejections["incomplete_result"] += 1
                    continue

                names = {
                    "benchmark": fact.benchmark_name,
                    "suite": fact.suite_name,
                    "task": fact.task_name,
                    "embodiment": fact.embodiment_name,
                }
                conditions = {
                    key: RESULT_TERMS[key].get((name or "").strip().lower())
                    for key, name in names.items()
                }

                # Never save a result with missing or unknown conditions.
                if not all(conditions.values()):
                    rejections["missing_or_unknown_result_conditions"] += 1
                    continue

                result_rows.append({
                    **conditions,
                    "iri": (
                        ctx.iri_base + "results/"
                        + paper.arxiv_id + "-"
                        + slug(fact.model_name) + "-"
                        + slug(fact.benchmark_name or fact.task_name or entity)
                        + "-" + str(fact.page) + "-" + str(index)
                    ),
                    "title": fact.sentence,
                    "model": ctx.iri_base + "models/" + slug(fact.model_name),
                    "value": fact.value,
                    "metric": fact.metric,
                    "trials": fact.trials,
                    "trials_reported": fact.trials is not None,
                    "evidence": evidence_for(fact, bbox),
                })

    # Relationships must reference existing model and dataset records.
    existing_models = {
        row[0] for row in ctx.lake.con.execute(
            "SELECT iri FROM models"
        ).fetchall()
    }
    existing_datasets = {
        row[0] for row in ctx.lake.con.execute(
            "SELECT iri FROM datasets"
        ).fetchall()
    }

    training_before = len(training_rows)
    training_rows = [
        row for row in training_rows
        if row["model"] in existing_models
        and row["dataset"] in existing_datasets
    ]
    if training_before != len(training_rows):
        rejections["missing_relationship_reference"] += (
            training_before - len(training_rows)
        )

    result_before = len(result_rows)

    result_rows = [
        row for row in result_rows
        if row["model"] in existing_models
    ]

    if result_before != len(result_rows):
        rejections["missing_result_model_reference"] += (
            result_before - len(result_rows)
        )

    upsert("trained-on", training_rows)
    from .incremental_screening import (
        screen_incoming_results,
    )

    potential_conflicts = screen_incoming_results(
        ctx, result_rows
    )

    if potential_conflicts:
        logger.warning(
            "Potential incremental scientific conflicts: %d; "
            "scientific verification required",
            len(potential_conflicts),
        )

    upsert("result", result_rows)

    logger.warning(
        "Rejected fact summary: %s",
        dict(sorted(rejections.items())),
    )
    return written
