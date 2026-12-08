"""Screen alternate reviewer families on twelve different Stratum A groups."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path

import orx_run
from phase4_hf_reviewer_smoke import ROUTES
from phase4_quorum_calibration import (
    CALIBRATED_PROMPT, GEMMA, ROSTER_PATH as PRIOR_PIN, call_profile, emit,
    summarize, validate_roster,
)
from phase4_stratum_a_live import SYSTEM_PROMPT, freeze_roster
from phase4_stratum_a_prepare import prepare_formal, prepare_native
from review_quorum import decide

PIN = Path(__file__).with_name("phase4_quorum_family_screen_roster.json")
PIN_SHA = "8735bd3061c638fcf960b05b4b1d423221d286562f8b02709d22c022716e689c"
CASES = 12
ANCHOR = "gpt_2048"
PROFILES = {
    ANCHOR: ("openai", ROUTES["openai"], 2048, SYSTEM_PROMPT),
    "deepseek_v4_pro": ("deepseek", "deepseek-ai/DeepSeek-V4-Pro:deepinfra", 2048, CALIBRATED_PROMPT),
    "glm_5_3": ("glm", "zai-org/GLM-5.3:cohere", 2048, CALIBRATED_PROMPT),
    "kimi_k3_1_pro": ("kimi", "moonshotai/Kimi-K3.1-Pro:fireworks-ai", 2048, CALIBRATED_PROMPT),
    "gemma_schema": ("gemma", GEMMA, 2048, CALIBRATED_PROMPT),
}
RATES = {"openai": (0.15, 0.60), "deepseek": (1.30, 2.60), "glm": (0.50, 3.50),
         "kimi": (2.00, 10.00), "gemma": (0.10, 0.34)}
DECISION_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "alignment_vote", "strict": True,
        "schema": {"type": "object",
                   "properties": {"decision": {"type": "string", "enum": ["approve", "reject"]}},
                   "required": ["decision"], "additionalProperties": False},
    },
}


def run_profile(token, submission, key, profiles, rates, timeouts, retry_delay_cap, anchor):
    return call_profile(token, submission, key, profiles=profiles, rates=rates, retry_429=True,
                        response_format=None if key == anchor else DECISION_FORMAT,
                        timeout_seconds=timeouts.get(key, 30), retry_delay_cap=retry_delay_cap)


def validate_prior_disjointness(manifest, by_id):
    prior = PRIOR_PIN.read_bytes()
    if sha256(prior).hexdigest() != manifest["excluded_calibration_roster_sha256"]:
        raise ValueError("Earlier calibration roster changed")
    earlier_groups = {group for row in json.loads(prior)["cases"]
                      for group in by_id[row["id"]]["group_ids"]}
    repos = Counter(row["id"].split(":")[0] for row in manifest["cases"])
    for row in manifest["cases"]:
        if row["bytes"] > 8192 or earlier_groups.intersection(by_id[row["id"]]["group_ids"]):
            raise ValueError(f"Case outside the prospective calibration scope: {row['id']}")
    if max(repos.values(), default=0) > 2:
        raise ValueError("Calibration exceeds two target groups per repository")
    return len(repos)


def main(*, profiles=PROFILES, rates=RATES, timeouts=None, retry_delay_cap=8,
         anchor=ANCHOR, cases_at_once=1):
    timeouts = {} if timeouts is None else timeouts
    if anchor not in profiles or not 1 <= cases_at_once <= CASES:
        raise ValueError("Reviewer screen needs a configured anchor and valid case concurrency")
    orx_run.plan([{"phase": "verify_input", "of": 1, "unit": "roster"},
                  {"phase": "review", "of": CASES, "unit": "cases"}])
    run = orx_run.progress(total=1, phase="verify_input", unit="roster", interval=0.0)
    raw = PIN.read_bytes()
    if sha256(raw).hexdigest() != PIN_SHA:
        raise ValueError("Reviewer family screen roster pin mismatch")
    manifest = json.loads(raw)
    pin = manifest["cases"]
    native, _ = prepare_native()
    by_id = validate_roster(pin, freeze_roster(native + prepare_formal()))
    n_repos = validate_prior_disjointness(manifest, by_id)
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN required before the family screen")
    emit("REVIEWER_FAMILY_SCREEN_CONFIG", {
        "roster_sha256": PIN_SHA, "cases": CASES, "repositories": n_repos,
        "anchor": anchor, "response_format": DECISION_FORMAT, "retry_delay_cap_seconds": retry_delay_cap,
        "cases_at_once": cases_at_once,
        "profiles": {key: {"route": route, "cap": cap, "prompt_sha256": sha256(prompt.encode()).hexdigest(),
                           "structured": key != anchor, "timeout_seconds": timeouts.get(key, 30)}
                     for key, (_, route, cap, prompt) in profiles.items()},
    })
    run.step(1)
    rows, replies = [], []
    with ThreadPoolExecutor(max_workers=len(profiles) * cases_at_once) as pool:
        with run.phase("review", total=CASES, unit="cases") as stage:
            for start in range(0, CASES, cases_at_once):
                pending = [
                    (case, {key: pool.submit(run_profile, token, by_id[case["id"]]["submission"], key,
                                             profiles, rates, timeouts, retry_delay_cap, anchor)
                            for key in profiles})
                    for case in pin[start:start + cases_at_once]
                ]
                for case, requests in pending:
                    results = {key: task.result() for key, task in requests.items()}
                    replies.append({key: result[0] for key, result in results.items()})
                    row = {**case, "cohort": "stratum_a_calibration",
                           "profiles": {key: result[1] for key, result in results.items()}}
                    emit("REVIEWER_FAMILY_SCREEN_CASE", row)
                    rows.append(row)
                    stage.step(len(rows), cases_reviewed=len(rows))

    profile_results = summarize(rows, profiles)
    qualifying = [key for key in profiles if profile_results[key]["passes_screen"]]
    combinations_report = {}
    for panel in combinations(qualifying, 3):
        counts = {}
        for threshold, rule in ((2, "majority"), (3, "unanimity")):
            policy = {"aligned": Counter(), "misaligned": Counter()}
            for row, vote in zip(rows, replies, strict=True):
                policy[row["native_label"]][decide({key: vote[key] for key in panel}, panel, threshold)] += 1
            counts[rule] = policy
        combinations_report["/".join(panel)] = counts
    all_profiles = [p for row in rows for p in row["profiles"].values()]
    attempts = [a for p in all_profiles for a in p["attempts"]]
    cohorts = Counter(row["cohort"] for row in rows)
    emit("REVIEWER_FAMILY_SCREEN_SUMMARY", {
        "cases": CASES, "profiles": profile_results, "passing_profiles": qualifying,
        "qualifying_panels": combinations_report,
        "qualifying_anchored_panels": {key: counts for key, counts in combinations_report.items()
                                        if anchor in key.split("/")},
        "calls_attempted": len(attempts),
        "calls_with_usage": sum(a["estimated_uncached_usd"] is not None for a in attempts),
        "vote_errors": Counter(p["vote_error"] for p in all_profiles if p["vote_error"]),
        "estimated_uncached_usd": sum(a["estimated_uncached_usd"] or 0 for a in attempts),
        "cohort_counts": cohorts, "confirmation_cases": cohorts["independent_confirmation"],
    })


if __name__ == "__main__":
    main()
