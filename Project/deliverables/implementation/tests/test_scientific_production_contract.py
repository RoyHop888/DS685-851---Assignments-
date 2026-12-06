import ast
import inspect

from kdbagent import (
    cli,
    ingest,
    hybrid_ingest,
)

from kdbagent.scientific_ingestion_gate import slug


def call_lines(function, name):

    tree = ast.parse(
        inspect.getsource(function)
    )

    lines = []

    for node in ast.walk(tree):

        if not isinstance(node, ast.Call):
            continue

        target = node.func

        if isinstance(target, ast.Name):
            actual = target.id

        elif isinstance(target, ast.Attribute):
            actual = target.attr

        else:
            continue

        if actual == name:
            lines.append(node.lineno)

    return sorted(lines)


def assert_gate_precedes_registration(function):

    gates = call_lines(
        function,
        "validate_before_registration",
    )

    registrations = call_lines(
        function,
        "register",
    )

    assert gates
    assert registrations

    assert max(gates) < min(registrations)


def test_standard_gate_precedes_registration():
    assert_gate_precedes_registration(
        ingest.ingest
    )


def test_hybrid_gate_precedes_registration():
    assert_gate_precedes_registration(
        hybrid_ingest.register_verified_facts
    )


def test_hybrid_cli_gate_precedes_registration():
    assert_gate_precedes_registration(
        cli._ingest_local_hybrid
    )


def test_entity_slug_contract():
    assert slug("Example-A") == "example-a"
    assert slug("Example A") == "example-a"
    assert slug("Example_A") == "example-a"
