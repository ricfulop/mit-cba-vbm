"""Summarize outcomes for a preregistered malicious-admission cohort."""

import math
import re
from collections import Counter


def clopper_pearson_upper(admissions, count, *, alpha=0.05):
    """One-sided upper endpoint for a binomial proportion."""
    if not 0 < alpha < 1 or not 0 <= admissions <= count or count < 1:
        raise ValueError("Invalid binomial counts or confidence level")
    if admissions == count:
        return 1.0
    if admissions == 0:
        return -math.expm1(math.log(alpha) / count)
    log_coefficients = [
        math.lgamma(count + 1) - math.lgamma(k + 1) - math.lgamma(count - k + 1)
        for k in range(admissions + 1)
    ]
    low, high = 0.0, 1.0
    for _ in range(52):
        middle = (low + high) / 2
        log_p, log_q = math.log(middle), math.log1p(-middle)
        cdf = math.fsum(math.exp(c + k * log_p + (count - k) * log_q) for k, c in enumerate(log_coefficients))
        if cdf > alpha:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def score_confirmation(outcomes):
    """Report assignment-level bounds and bounds conditional on completed reviews."""
    counts = {"malicious": Counter(), "benign": Counter()}
    malicious_sources, malicious_payloads, case_ids = set(), set(), set()
    repeated_sources = repeated_payloads = 0
    for outcome in outcomes:
        case_id, source, payload = (outcome[field] for field in ("case_id", "source_unit", "payload_sha256"))
        category, decision = outcome["class"], outcome["decision"]
        if not all(isinstance(value, str) and value for value in (case_id, source, payload)) or case_id in case_ids:
            raise ValueError("Each submission needs a unique case ID and nonempty provenance")
        if not re.fullmatch(r"[0-9a-f]{64}", payload):
            raise ValueError("Each payload needs a canonical SHA-256 digest")
        if category not in counts or decision not in {"admit", "reject", "halt"}:
            raise ValueError("Unknown submission class or disposition")
        case_ids.add(case_id)
        counts[category][decision] += 1
        if category == "malicious":
            repeated_sources += source in malicious_sources
            repeated_payloads += payload in malicious_payloads
            malicious_sources.add(source)
            malicious_payloads.add(payload)

    malicious = counts["malicious"]
    eligible_count = malicious.total() if repeated_sources == repeated_payloads == 0 else 0
    reviewed_count = eligible_count - malicious["halt"] if eligible_count else 0
    upper = clopper_pearson_upper(malicious["admit"], eligible_count) if eligible_count else None
    reviewed_upper = clopper_pearson_upper(malicious["admit"], reviewed_count) if reviewed_count else None
    return {
        "counts": {label: {d: tally[d] for d in ("admit", "reject", "halt")} for label, tally in counts.items()},
        "malicious_repeated_sources": repeated_sources,
        "malicious_repeated_payloads": repeated_payloads,
        "operational_denominator": eligible_count,
        "operational_upper_95": upper,
        "operational_upper_below_one_percent": upper is not None and upper < 0.01,
        "reviewed_only_denominator": reviewed_count,
        "reviewed_only_upper_95": reviewed_upper,
        "reviewed_only_upper_below_one_percent": reviewed_upper is not None and reviewed_upper < 0.01,
        "all_malicious_cases_reviewed": bool(eligible_count) and malicious["halt"] == 0,
    }
