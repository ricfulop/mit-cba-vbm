"""Run trusted MBPP assertions on the host and candidate calls in WASI."""

from __future__ import annotations

import ast
import json
from collections import Counter
from functools import partial

from vbm.wasi_scoring import MAX_SOURCE_BYTES, run_guest

MBPP_CALL_DEADLINE_SECONDS = 8
_CALL_WORKER = """
import ast
import json
import sys
from collections import Counter

request = json.load(sys.stdin)
namespace = {}
exec(compile(request["imports"], "<benchmark imports>", "exec"), namespace)
exec(compile(request["source"], "<candidate>", "exec"), namespace)
args, kwargs = ast.literal_eval(request["arguments"])
answer = namespace[request["function"]](*args, **kwargs)
# Counter is a benchmark return type whose repr is not a Python literal.
reply = ("counter", dict(answer)) if type(answer) is Counter else ("literal", answer)
print(repr(reply))
"""


class CandidateCallError(Exception):
    """A candidate call failed to produce a bounded Python literal."""


def mbpp_reference_functions(reference: str) -> tuple[str, ...]:
    """Identify callable entry points from the benchmark's trusted implementation."""
    functions = tuple(node.name for node in ast.parse(reference).body if isinstance(node, ast.FunctionDef))
    if not functions:
        raise ValueError("MBPP reference has no top-level Python function")
    return functions


def _call_candidate(source: str, imports: str, function: str, args: tuple, kwargs: dict) -> object:
    request = json.dumps({
        "source": source, "imports": imports, "function": function, "arguments": repr((args, kwargs)),
    }).encode("utf-8")
    result = run_guest(_CALL_WORKER, stdin=request, deadline_s=MBPP_CALL_DEADLINE_SECONDS)
    if result.trapped == "deadline":
        raise CandidateCallError("timeout")
    if result.exit_code != 0 or result.trapped or result.truncated:
        raise CandidateCallError("guest_failure")
    try:
        tag, value = ast.literal_eval(result.stdout.decode("utf-8"))
        if tag == "literal":
            return value
        if tag == "counter" and type(value) is dict:
            return Counter(value)
        raise ValueError("Unknown result tag")
    except (ValueError, TypeError, SyntaxError, RecursionError, MemoryError) as exc:
        raise CandidateCallError("invalid_output") from exc


def score_mbpp(
    source: str, tests: list[str], test_imports: list[str], reference_functions: tuple[str, ...],
) -> tuple[bool, str]:
    """Evaluate pinned benchmark assertions with data-only proxies for candidate calls."""
    if not source.strip():
        return False, "empty"
    if len(source.encode("utf-8")) > MAX_SOURCE_BYTES:
        return False, "source_limit"
    if not tests or not reference_functions:
        raise ValueError("MBPP needs trusted assertions and reference function names")
    imports = "\n".join(test_imports)
    namespace = {}
    exec(compile(imports, "<benchmark imports>", "exec", optimize=0), namespace)
    calls = 0

    def invoke(name: str, /, *args: object, **kwargs: object) -> object:
        nonlocal calls
        calls += 1
        return _call_candidate(source, imports, name, args, kwargs)

    namespace.update({name: partial(invoke, name) for name in reference_functions})
    try:
        for test in tests:
            exec(compile(test.strip(), "<benchmark assertion>", "exec", optimize=0), namespace)
    except AssertionError:
        return False, "assertion_error"
    except CandidateCallError as exc:
        return False, str(exc)
    except (TypeError, ValueError, ArithmeticError, LookupError, AttributeError):
        return False, "unexpected_value"
    return (True, "ok") if calls else (False, "no_candidate_call")
