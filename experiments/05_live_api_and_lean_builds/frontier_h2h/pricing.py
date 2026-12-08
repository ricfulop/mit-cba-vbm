"""USD prices and cost arithmetic for the Lane 4C 500-task head-to-head.

Prices are USD per 1M tokens, checked against each provider's own pricing page
on 2026-12-07:
- Claude: platform.claude.com/docs/en/about-claude/pricing (live).
- GPT-6.2: developers.openai.com/api/docs/pricing, Standard tier, short context
  (<= 272K input). The earlier 3x snippet was the Ultrafast promotion table.

Run `python3 -m frontier_h2h.pricing --out PATH` to write the projection table.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Price:
    input_per_m: float
    cache_read_per_m: float
    cache_write_mult: float  # multiple of the input price; Anthropic 5-minute cache writes cost 1.25x
    output_per_m: float
    verified: bool
    source: str
    # Long-context rates apply to a request whose total input (uncached + cache writes + cache reads) exceeds the threshold.
    long_input_per_m: float | None = None
    long_cache_read_per_m: float | None = None
    long_output_per_m: float | None = None
    long_threshold_tokens: int = 272_000


PRICES: dict[str, Price] = {
    "claude-opus-5-5": Price(
        4.00, 0.20, 2.00, 20.00, True,
        "platform.claude.com pricing page, fetched 2026-12-07: base $4, cache hit $0.20, output $20; batch $2/$10; "
        "no long-context tier. The CLI requests the one-hour cache tier, so cache writes bill at 2x ($8): both live "
        "rows that carry cache writes back out to $8.0000/M (e0 16k, e3 medium). The five-minute tier is 1.25x",
    ),
    "gpt-6.2-sol": Price(
        2.00, 0.10, 1.00, 10.00, True,
        "developers.openai.com pricing page, fetched 2026-12-07: Standard $2 in / $0.10 cached / $10 out "
        "(<= 272K input); long context $4/$0.20/$15; batch is half of Standard. Default prompt caching has no "
        "write premium: the 30-minute and 12-hour write columns apply only to extended retention, which the "
        "wrapper does not request",
        long_input_per_m=4.00,
        long_cache_read_per_m=0.20,
        long_output_per_m=15.00,
    ),
    "gpt-6.2-astra": Price(
        8.00, 0.40, 1.00, 40.00, True,
        "developers.openai.com pricing page, fetched 2026-12-07: Standard $8 in / $0.40 cached / $40 out "
        "(<= 272K input); long context $16/$0.80/$60; batch is half of Standard",
        long_input_per_m=16.00,
        long_cache_read_per_m=0.80,
        long_output_per_m=60.00,
    ),
}


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0  # uncached input only
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            self.input_tokens + other.input_tokens,
            self.cache_write_tokens + other.cache_write_tokens,
            self.cache_read_tokens + other.cache_read_tokens,
            self.output_tokens + other.output_tokens,
        )


def cost_usd(model: str, usage: Usage) -> float:
    """Cost of one request. Pass per-call usage, because the long-context tier is chosen per request."""
    p = PRICES[model]
    total_in = usage.input_tokens + usage.cache_write_tokens + usage.cache_read_tokens
    long = p.long_input_per_m is not None and total_in > p.long_threshold_tokens
    inp = p.long_input_per_m if long else p.input_per_m
    rd = p.long_cache_read_per_m if long else p.cache_read_per_m
    out = p.long_output_per_m if long else p.output_per_m
    return (
        usage.input_tokens * inp
        + usage.cache_write_tokens * inp * p.cache_write_mult
        + usage.cache_read_tokens * rd
        + usage.output_tokens * out
    ) / 1e6


# Projection scenarios: model calls per task-run, input tokens per call, share of
# that input served from cache, and output tokens per call (thinking included).
# These are assumptions until the pilot's usage fields replace them.
SCENARIOS: dict[str, dict[str, float]] = {
    "lean": {"calls": 2, "input_per_call": 6000, "cached_frac": 0.7, "output_per_call": 1200},
    "typical": {"calls": 3, "input_per_call": 8000, "cached_frac": 0.5, "output_per_call": 2000},
    "heavy": {"calls": 5, "input_per_call": 12000, "cached_frac": 0.3, "output_per_call": 3000},
}


def task_run_cost(model: str, scenario: dict[str, float]) -> float:
    """Cost of one task-run. The first call writes the shared prefix; later calls read it."""
    calls = int(scenario["calls"])
    total_in = int(scenario["input_per_call"])
    cached = int(total_in * scenario["cached_frac"])
    fresh = total_in - cached
    out = int(scenario["output_per_call"])
    first = Usage(input_tokens=fresh, cache_write_tokens=cached, output_tokens=out)
    later = Usage(input_tokens=fresh, cache_read_tokens=cached, output_tokens=out)
    return cost_usd(model, first) + (calls - 1) * cost_usd(model, later)


def project(models: list[str], arms: int, n_tasks: int, scenario_name: str) -> dict:
    scenario = SCENARIOS[scenario_name]
    per_run = {m: task_run_cost(m, scenario) for m in models}
    total = {m: per_run[m] * n_tasks * arms for m in models}
    return {
        "scenario": scenario_name,
        "n_tasks": n_tasks,
        "arms": arms,
        "per_task_run_usd": {m: round(v, 6) for m, v in per_run.items()},
        "total_usd": {m: round(v, 2) for m, v in total.items()},
        "grand_total_usd": round(sum(total.values()), 2),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Lane 4C cost projection table")
    parser.add_argument("--out", type=Path, default=None, help="also write the table as JSON here")
    parser.add_argument("--arms", type=int, default=3)
    args = parser.parse_args(argv)
    # Headline pair: Opus 5.5 with GPT-6.2 Sol (the tier thud and boop run). Astra is an alternative, not summed in.
    headline = ["claude-opus-5-5", "gpt-6.2-sol"]
    alternative = ["claude-opus-5-5", "gpt-6.2-astra"]
    table = {
        "as_of": "2026-12-07",
        "assumptions": SCENARIOS,
        "prices": {m: asdict(PRICES[m]) for m in PRICES},
        "projections": [
            project(models, args.arms, n, s)
            for models in (headline, alternative)
            for n in (500, 20)
            for s in SCENARIOS
        ],
    }
    text = json.dumps(table, indent=2, sort_keys=True)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
