"""Select PDF evidence IDs using a local language model."""

from typing import Literal

from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_ai.output import NativeOutput


class EvidenceSelection(BaseModel):
    evidence_id: int = Field(description="ID of the selected PDF snippet")
    kind: Literal["model", "dataset", "benchmark"] = Field(
        description="Type of fact directly supported by the snippet"
    )
    entity: str = Field(description="Name explicitly present in the snippet")


def make_selector(model):
    return Agent(
        model,
        output_type=NativeOutput(EvidenceSelection),
        instructions=(
            "Select one numbered PDF evidence snippet describing a "
            "robotics model, dataset, or benchmark. "
            "Choose only information explicitly supported by that snippet. "
            "Return its evidence ID, fact kind, and entity name. "
            "Do not invent names or relationships. "
            "Do not classify a benchmark as a training dataset. "
            "Do not generate or paraphrase quotations."
        ),
        retries=1,
    )


def select_evidence(agent, snippets: dict[int, str], timeout=120):
    if not snippets:
        raise ValueError("No evidence snippets provided")

    prompt = "Select the strongest factual evidence:\n\n"
    prompt += "\n".join(
        f"[{number}] {quote}"
        for number, quote in snippets.items()
    )

    selection = agent.run_sync(prompt, timeout=timeout).output

    if selection.evidence_id not in snippets:
        raise ValueError(
            f"Invalid evidence ID: {selection.evidence_id}"
        )

    quote = snippets[selection.evidence_id]

    if selection.entity.lower() not in quote.lower():
        raise ValueError(
            f"Entity {selection.entity!r} is not in the selected quotation"
        )

    return selection, quote


def verified_kind(selection, quote: str):
    """Apply conservative checks to model-generated classifications."""
    text = quote.lower()
    kind = selection.kind

    # Explicit benchmark descriptions override model guesses.
    if " is a benchmark" in text or " benchmark for " in text:
        return "benchmark"

    # Do not accept a dataset classification merely because
    # a benchmark includes training or evaluation data.
    if kind == "dataset":
        if "dataset" not in text and "data set" not in text:
            raise ValueError(
                "Dataset classification lacks explicit dataset evidence"
            )

    if kind == "model":
        model_indicators = (
            "model", "policy", "architecture", "network"
        )
        if not any(word in text for word in model_indicators):
            raise ValueError(
                "Model classification lacks explicit model evidence"
            )

    if kind == "benchmark" and "benchmark" not in text:
        raise ValueError(
            "Benchmark classification lacks explicit benchmark evidence"
        )

    return kind
