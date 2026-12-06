from pathlib import Path
import re
import pdfplumber
from kdb_tools.locate import find_quote

def normalize(text):
    return re.sub(r"[^a-z0-9]", "", text.casefold())

def extract_candidates(pdf, max_pages=None):
    records = []
    seen = set()
    with pdfplumber.open(pdf) as doc:
        pages = doc.pages if max_pages is None else doc.pages[:max_pages]
        for number, page in enumerate(pages, 1):
            text = page.extract_text() or ""
            for quote in re.split(r"(?<=[.!?])\s+", text):
                quote = quote.strip()
                if not 45 <= len(quote) <= 650:
                    continue
                if not re.search(r"[.!?]$", quote):
                    continue
                if not find_quote(page, quote):
                    continue
                key = (number, quote)
                if key not in seen:
                    seen.add(key)
                    records.append(dict(page=number, quote=quote))
    return records

def match_entities(records, entities):
    matched = []
    for record in records:
        text = normalize(record["quote"])
        found = [entity for entity in entities if len(normalize(entity["title"])) >= 3 and normalize(entity["title"]) in text]
        if found:
            matched.append(dict(record, entities=found))
    return matched

def evidence_types(quote):
    text = normalize(quote)
    kinds = []
    if any(term in text for term in ("finetunedon", "trainedon", "pretrainedon")):
        kinds.append("training_candidate")
    if any(term in text for term in ("successrate", "outperforms", "accuracy")) and re.search(r"\d+(?:\.\d+)?\s*%", quote):
        kinds.append("evaluation_candidate")
    if any(term in text for term in ("parameter", "architecture", "backbone")):
        kinds.append("model_candidate")
    return kinds


from typing import Literal
from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.output import NativeOutput
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.profiles.openai import OpenAIModelProfile

class EvidenceDecision(BaseModel):
    decision: Literal["supported", "unsupported"]

def make_local_agent():
    model = OpenAIChatModel("qwen2.5:3b", provider=OpenAIProvider(base_url="http://localhost:11434/v1", api_key="ollama"), profile=OpenAIModelProfile(supports_json_schema_output=True))
    return Agent(model, output_type=NativeOutput(EvidenceDecision, strict=False), retries=1, model_settings=dict(temperature=0, max_tokens=80, timeout=90))

def assess_evidence(agent, claim, quote):
    prompt = "Does the evidence explicitly support the claim? Return supported or unsupported. Do not infer missing facts.\nCLAIM: " + claim + "\nEVIDENCE: " + quote
    return agent.run_sync(prompt).output.decision == "supported"


from kdbagent.ingest import Fact, register, write_rows, check

def build_model_fact(agent, pdf, record, entity):
    if entity["kind"] != "models":
        raise ValueError("Expected model entity")
    quote = record["quote"]
    page = record["page"]
    name = entity["title"]
    if normalize(name) not in normalize(quote):
        raise ValueError("Entity absent from evidence")
    if "model_candidate" not in evidence_types(quote):
        raise ValueError("No model description indicators")
    with pdfplumber.open(pdf) as doc:
        if not 1 <= page <= len(doc.pages):
            raise ValueError("Invalid evidence page")
        if not find_quote(doc.pages[page-1], quote):
            raise ValueError("Evidence not locatable")
    claim = name + " is explicitly described by this passage in terms of its architecture, components or parameter count."
    counts = parameter_counts(quote)
    if len(counts) != 1:
        raise ValueError("Missing or ambiguous parameter count")
    count = next(iter(counts))
    numeric_claim = str(count / 10**9) + " billion parameters"
    if not verify_numeric_claim(name, numeric_claim, quote):
        raise ValueError("Independent entity and numerical validation failed")
    if not assess_evidence(agent, name + " has " + numeric_claim, quote):
        raise ValueError("Local agent rejected independently validated evidence")
    return Fact(page=page, quote=quote, entity=name, kind="model", sentence=quote)

def construct_model_facts(agent, pdf, candidates, limit=3):
    facts = []
    rejected = []
    attempted = 0
    for record in candidates:
        if "model_candidate" not in evidence_types(record["quote"]):
            continue
        for entity in record["entities"]:
            if entity["kind"] != "models":
                continue
            if attempted >= limit:
                return facts, rejected
            attempted += 1
            try:
                facts.append(build_model_fact(agent, pdf, record, entity))
            except ValueError as exc:
                rejected.append(dict(page=record["page"], entity=entity["title"], reason=str(exc)))
    return facts, rejected

def register_verified_facts(ctx, pdf, facts):
    if not facts:
        raise ValueError("No accepted facts to register")
    from .scientific_ingestion_gate import validate_before_registration
    facts = validate_before_registration(ctx, pdf, facts)
    paper = register(ctx, pdf)
    rows = write_rows(ctx, paper, facts)
    return rows, check(ctx, rows)


import json
import time
import urllib.request

def preload_model():
    payload = json.dumps(dict(model="qwen2.5:3b", prompt="", stream=False, keep_alive="10m")).encode()
    req = urllib.request.Request("http://127.0.0.1:11434/api/generate", data=payload, headers={"Content-Type":"application/json"})
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=180) as response:
        result = json.load(response)
    if not result.get("done"):
        raise RuntimeError("Model preload incomplete")
    print("MODEL PRELOAD SECONDS:", round(time.monotonic()-start,2), flush=True)
    return result


from kdbagent.numeric_validation import verify_parameter_count, parameter_counts

def verify_entity_parameter_claim(entity, claim, evidence):
    if not verify_parameter_count(claim, evidence):
        return False
    name = re.escape(entity)
    pattern = r"(?<![\w-])" + name + r"(?![\w-])\s*(?:,\s*)?(?:a\s+|an\s+|has\s+|with\s+)?(\d+(?:\.\d+)?\s*[- ]?\s*(?:billion|million|trillion|[BMT])\s*[- ]?\s*parameters?)\b"
    matches = re.findall(pattern, evidence, re.IGNORECASE)
    return len(matches)==1 and parameter_counts(matches[0])==parameter_counts(claim)

def verify_numeric_claim(entity, claim, evidence):
    if parameter_counts(claim):
        return verify_entity_parameter_claim(entity, claim, evidence)
    return False
