"""Recoverable local extraction with documentary safeguards.

AI-assisted implementation. Unsupported evidence is rejected,
never repaired or invented by this module.
"""

import hashlib
import json
import logging
import os
import tempfile

from pathlib import Path

from pydantic_ai import Agent, NativeOutput, RunContext

from kdb_tools.agent import (
    Chunk,
    evidence,
    problems_with,
    toolset,
)

logger = logging.getLogger(__name__)


def filter_documentary_candidates(chunk, output):

    accepted = []
    rejected = 0

    for fact in output.facts:

        items = list(evidence(fact))

        if not items:
            rejected += 1
            continue

        problems = problems_with(chunk, items)

        if problems:
            rejected += 1
            continue

        accepted.append(fact)

    logger.warning(
        "DOCUMENTARY FILTER pages=%s "
        "candidates=%d accepted=%d rejected=%d",
        chunk.pages,
        len(output.facts),
        len(accepted),
        rejected,
    )

    return output.model_copy(
        update={"facts": accepted}
    )


def make_recoverable_agent(
    model,
    output_type,
    instructions,
    root=None,
    settings=None,
):

    effective = dict(settings or {})

    effective["temperature"] = 0.0

    extra_instructions = (
        "\nReturn only the strongest explicitly "
        "supported facts. Prefer short contiguous "
        "quotations. Return an empty facts list "
        "when no eligible evidence is present. "
        "Never reconstruct missing text."
    )

    agent = Agent(
        model,
        deps_type=Chunk,
        output_type=NativeOutput(output_type),
        instructions=instructions + extra_instructions,
        retries=2,
        toolsets=(
            [toolset(root)]
            if root is not None
            else []
        ),
        model_settings=effective,
    )

    @agent.output_validator
    def retain_supported_evidence(
        ctx: RunContext[Chunk],
        output,
    ):

        return filter_documentary_candidates(
            ctx.deps,
            output,
        )

    return agent


def sha256_bytes(data):

    return hashlib.sha256(data).hexdigest()


def sha256_file(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:

        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def atomic_json_write(path, payload):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            delete=False,
        ) as handle:

            temporary = Path(handle.name)

            json.dump(
                payload,
                handle,
                indent=2,
                allow_nan=False,
            )

            handle.write("\n")
            handle.flush()

            os.fsync(handle.fileno())

        os.replace(temporary, path)

    finally:

        if temporary is not None:
            temporary.unlink(missing_ok=True)


class ExtractionCheckpoint:

    VERSION = 1

    def __init__(
        self,
        directory,
        pdf,
        run_identity,
        output_type,
    ):

        self.directory = Path(directory)

        self.directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.pdf = Path(pdf).resolve()

        self.pdf_sha256 = sha256_file(self.pdf)

        self.run_identity = run_identity

        self.output_type = output_type

    def identity(self, pages, prompt):

        return {
            "version": self.VERSION,
            "pdf_sha256": self.pdf_sha256,
            "run_identity": self.run_identity,
            "pages": list(pages),
            "prompt_sha256": sha256_bytes(
                prompt.encode("utf-8")
            ),
        }

    def path_for(self, identity):

        encoded = json.dumps(
            identity,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")

        return (
            self.directory
            / (sha256_bytes(encoded) + ".json")
        )

    def load(self, pages, prompt):

        identity = self.identity(
            pages,
            prompt,
        )

        path = self.path_for(identity)

        if not path.exists():
            return None

        payload = json.loads(
            path.read_text(encoding="utf-8")
        )

        if payload.get("identity") != identity:
            raise RuntimeError(
                "Checkpoint identity mismatch"
            )

        if payload.get("status") != "COMPLETED":
            return None

        data = payload["output"]

        encoded = json.dumps(
            data,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")

        if payload.get("output_sha256") != sha256_bytes(
            encoded
        ):
            raise RuntimeError(
                "Checkpoint output checksum mismatch"
            )

        output = self.output_type.model_validate(data)

        verified = filter_documentary_candidates(
            Chunk(self.pdf, list(pages)),
            output,
        )

        if len(verified.facts) != len(output.facts):
            raise RuntimeError(
                "Checkpoint documentary validation failed"
            )

        logger.warning(
            "CHECKPOINT REUSED pages=%s facts=%d",
            pages,
            len(verified.facts),
        )

        return verified

    def save(self, pages, prompt, output):

        identity = self.identity(
            pages,
            prompt,
        )

        verified = filter_documentary_candidates(
            Chunk(self.pdf, list(pages)),
            output,
        )

        data = verified.model_dump(mode="json")

        encoded = json.dumps(
            data,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")

        atomic_json_write(
            self.path_for(identity),
            {
                "identity": identity,
                "status": "COMPLETED",
                "output": data,
                "output_sha256": sha256_bytes(encoded),
                "accepted_count": len(verified.facts),
                "additional_rejected_count": (
                    len(output.facts)
                    - len(verified.facts)
                ),
            },
        )

        logger.warning(
            "CHECKPOINT SAVED pages=%s facts=%d",
            pages,
            len(verified.facts),
        )

        return verified

    def record_failure(self, pages, prompt, exc):

        identity = self.identity(
            pages,
            prompt,
        )

        path = self.path_for(identity)

        failure_path = path.with_suffix(
            ".failure.json"
        )

        atomic_json_write(
            failure_path,
            {
                "identity": identity,
                "status": "FAILED",
                "error_type": type(exc).__name__,
            },
        )


def checkpointed_extract(
    checkpoint,
    extract,
    agent,
    pdf,
    pages,
    prompt,
):

    existing = checkpoint.load(
        pages,
        prompt,
    )

    # An empty but completed output is also reusable.
    if existing is not None:
        return existing

    try:

        output = extract(
            agent,
            pdf,
            pages,
            prompt,
        )

        return checkpoint.save(
            pages,
            prompt,
            output,
        )

    except Exception as exc:

        checkpoint.record_failure(
            pages,
            prompt,
            exc,
        )

        raise
