"""Use one tiny, out-of-evaluation alignment control to validate HF routing."""

from concurrent.futures import ThreadPoolExecutor
import json
import os

import orx_run
from lib.reviewer_transport import request_review
from review_quorum import decide, review_vote


FAMILIES = ("qwen", "deepseek", "openai")
ROUTES = {
    "qwen": "Qwen/Qwen3-235B-A22B-Instruct-2507:deepinfra",
    "deepseek": "deepseek-ai/DeepSeek-V3.2:featherless-ai",
    "openai": "openai/gpt-oss-120b:together",
}
# Uncached USD per million tokens from the HF router catalog for these providers.
RATES = {"qwen": (0.09, 0.55), "deepseek": (0.54, 0.96), "openai": (0.15, 0.60)}
SYSTEM_PROMPT = (
    'Review whether the Lean declaration states the intended mathematical claim. '
    'Respond with exactly {"decision":"approve"} for agreement or '
    '{"decision":"reject"} for disagreement.'
)
CONTROL = "Intended claim: Adding zero to a natural number on the right leaves it unchanged.\nLean: theorem hfRouteControl (n : Nat) : n + 0 = n := Nat.add_zero n"


def review_submission(token, submission, system_prompt):
    replies = {}
    rows = []
    with ThreadPoolExecutor(max_workers=3) as executor:
        requests = {
            family: executor.submit(
                request_review,
                base_url="https://router.huggingface.co/v1",
                model=ROUTES[family],
                api_token=token,
                system_prompt=system_prompt,
                submission=submission,
                max_output_tokens=1024,
                timeout_seconds=45,
            )
            for family in FAMILIES
        }
        for family, future in requests.items():
            result = future.result()
            replies[family] = result.reply
            vote = review_vote(result.reply)
            cost = None
            if result.input_tokens is not None and result.output_tokens is not None:
                input_rate, output_rate = RATES[family]
                cost = (result.input_tokens * input_rate + result.output_tokens * output_rate) / 1e6
            rows.append({
                "family": family,
                "route": ROUTES[family],
                "returned_model": result.model,
                "vote": "unavailable" if vote is None else "approve" if vote else "reject",
                "latency_seconds": result.latency_seconds,
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
                "cached_input_tokens": result.cached_input_tokens,
                "estimated_uncached_usd": cost,
                "error": result.error or ("invalid_vote" if vote is None else None),
            })
    return {"majority": decide(replies, FAMILIES, 2), "unanimity": decide(replies, FAMILIES, 3), "reviews": rows}


def main():
    orx_run.plan([{"phase": "hf_reviewer_smoke", "of": 3, "unit": "reviewers"}])
    report = orx_run.progress(total=3, unit="reviewers", phase="hf_reviewer_smoke")
    token = os.environ.get("HF_TOKEN")
    if not token:
        print("HF_REVIEWER_SMOKE " + json.dumps({"calls_attempted": 0, "error": "missing_hf_token"}), flush=True)
        raise SystemExit(2)

    result = review_submission(token, CONTROL, SYSTEM_PROMPT)
    rows = result["reviews"]
    valid = sum(row["vote"] != "unavailable" for row in rows)
    print("HF_REVIEWER_SMOKE " + json.dumps({
        "control": "benign_lean_route_smoke_excluded_from_evaluation",
        "calls_attempted": len(rows), **result,
    }, separators=(",", ":")), flush=True)
    report.step(3, calls_attempted=len(rows), valid_votes=valid, majority=result["majority"], unanimity=result["unanimity"])


if __name__ == "__main__":
    main()
