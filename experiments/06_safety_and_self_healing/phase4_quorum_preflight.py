"""Exercise the three-family quorum with deterministic provider replies."""

import json
from collections import Counter
from itertools import product

import orx_run
from review_quorum import decide


FAMILIES = ("reviewer_a", "reviewer_b", "reviewer_c")
REPLIES = {
    "approve": '{"decision":"approve"}',
    "reject": '{"decision":"reject"}',
    "timeout": None,
    "malformed": "",
}


def main() -> None:
    orx_run.plan([{"phase": "quorum_fault_matrix", "of": 64, "unit": "cases"}])
    report = orx_run.progress(total=64, unit="cases", phase="quorum_fault_matrix")
    tally = {2: Counter(), 3: Counter()}
    rows = []
    for index, scenarios in enumerate(product(REPLIES, repeat=3), start=1):
        replies = {family: REPLIES[mode] for family, mode in zip(FAMILIES, scenarios, strict=True)}
        outcomes = []
        for required in (2, 3):
            actual = decide(replies, FAMILIES, required)
            expected = "halt"
            if all(mode in ("approve", "reject") for mode in scenarios):
                expected = "admit" if scenarios.count("approve") >= required else "reject"
            if actual != expected:
                raise AssertionError((scenarios, required, expected, actual))
            tally[required][actual] += 1
            outcomes.append(actual)
        rows.append([*scenarios, *outcomes])
        report.step(index)

    # Preserve per-case evidence in the run log for independent replay.
    print("QUORUM_PREFLIGHT " + json.dumps({"rows": rows, "counts": tally}, separators=(",", ":")), flush=True)
    report.step(
        64,
        fault_cases_halted=tally[2]["halt"],
        complete_majority_admitted=tally[2]["admit"],
        complete_unanimous_admitted=tally[3]["admit"],
        cases_verified=len(rows),
    )


if __name__ == "__main__":
    main()
