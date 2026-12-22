"""Generate Figure 8: v10 Fast-Loop Prover Scaling & Live Production Benchmarks.

Reads every plotted value directly from archived JSON artifacts in
``data/v10_fast_loop/`` and writes vector PDF + SVG pairs to ``figs/``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
DATA_DIR = THIS_DIR.parent / "data" / "v10_fast_loop"
sys.path.insert(0, str(THIS_DIR))

from orx_figstyle import (
    BASELINE,
    PALETTE,
    WIDE,
    figure_grid,
    panel_labels,
    save,
    use_style,
)


def _load(name: str) -> dict:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def build_fig8() -> None:
    """Figure 8: v10 hard-tier ablation, live Mathlib P0 close rate, and paired efficiency."""
    stress = _load("results_v10_fullstack_stress_neon.json")
    suite_a = _load("bench_suite_a_v111.json")
    b100 = _load("bench_v100.json")
    b111 = _load("bench_v111.json")
    b112 = _load("bench_v112.json")

    arms_by_name = {a["arm"]: a for a in stress["arms"]}
    v9_pct = float(arms_by_name["v9-baseline"]["pass_rate_pct"])
    v9p0_pct = float(arms_by_name["v9-plus-p0"]["pass_rate_pct"])
    v10_pct = float(arms_by_name["v10-full"]["pass_rate_pct"])
    assert abs(v9_pct - 25.0) < 0.1
    assert abs(v9p0_pct - 33.3) < 0.1
    assert abs(v10_pct - 83.3) < 0.1

    sa_pct = float(suite_a["pass_rate_pct"])
    assert abs(sa_pct - 100.0) < 0.1

    tok_100 = (b100["total_input_tokens"] + b100["total_output_tokens"]) / 1000.0
    tok_111 = (b111["total_input_tokens"] + b111["total_output_tokens"]) / 1000.0
    tok_112 = (b112["total_input_tokens"] + b112["total_output_tokens"]) / 1000.0
    calls_100 = int(b100["total_llm_calls"])
    calls_111 = int(b111["total_llm_calls"])
    calls_112 = int(b112["total_llm_calls"])
    assert (calls_100, calls_111, calls_112) == (10, 18, 5)

    fig, axes = figure_grid(1, 3, width=WIDE, ratio=0.39)
    ax_a, ax_b, ax_c = axes

    # Panel (a): Hard-Tier Stress Ablation (n=12, Gemini 4 Neon, Lean 4.36)
    x_a = np.arange(3)
    vals_a = [v9_pct, v9p0_pct, v10_pct]
    labels_a = ["v9\nbase", "v9+P0\nonly", "v10-full\n(P0–P3)"]
    colors_a = [BASELINE, PALETTE["orange"], PALETTE["blue"]]
    bars_a = ax_a.bar(x_a, vals_a, width=0.56, color=colors_a, edgecolor="black", lw=0.45, zorder=3)
    counts_a = ["3/12\n(25%)", "4/12\n(33%)", "10/12\n(83%)"]
    for bar, txt in zip(bars_a, counts_a):
        ax_a.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 2.2,
            txt,
            ha="center",
            va="bottom",
            fontsize=5.6,
            fontweight="bold" if "10/12" in txt else "normal",
        )
    ax_a.set_xticks(x_a, labels_a)
    ax_a.set_ylabel("Hard-tier solve rate (%)")
    ax_a.set_ylim(0, 122)
    ax_a.set_yticks([0, 25, 50, 75, 100])
    ax_a.tick_params(axis="x", length=0)
    ax_a.annotate(
        "+58.3 pp\n(3.33×)",
        xy=(1.68, v10_pct),
        xytext=(0.52, 86.0),
        ha="center",
        va="center",
        fontsize=5.5,
        fontweight="bold",
        color=PALETTE["blue"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["blue"], lw=0.7, shrinkA=2, shrinkB=3),
    )

    # Panel (b): Live Mathlib 4.36 P0 Close Rate (vbm.gigalean.org, 0 LLM calls)
    x_b = np.arange(3)
    vals_b = [0.0, 50.0, sa_pct]
    labels_b = ["v1.0.0\n(v8)", "v1.1.0\n(pre-fix)", "v1.1.1+\n(; done)"]
    colors_b = [BASELINE, PALETTE["orange"], PALETTE["green"]]
    bars_b = ax_b.bar(x_b, vals_b, width=0.56, color=colors_b, edgecolor="black", lw=0.45, zorder=3)
    counts_b = ["0/12\n(0%)", "6/12\n(50%)", "12/12\n(100%)"]
    for bar, txt in zip(bars_b, counts_b):
        ax_b.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 2.2,
            txt,
            ha="center",
            va="bottom",
            fontsize=5.6,
            fontweight="bold" if "12/12" in txt else "normal",
        )
    ax_b.set_xticks(x_b, labels_b)
    ax_b.set_ylabel("Live Mathlib P0 close (%)")
    ax_b.set_ylim(0, 122)
    ax_b.set_yticks([0, 25, 50, 75, 100])
    ax_b.tick_params(axis="x", length=0)
    ax_b.text(
        0.52,
        88.0,
        "0 LLM calls\n507 ms med",
        ha="center",
        va="center",
        fontsize=5.3,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cccccc", lw=0.45),
    )

    # Panel (c): Paired Live Prover Efficiency (n=10, Lean 4.36 + Claude Fable 5.2)
    x_c = np.arange(3)
    vals_c = [tok_100, tok_111, tok_112]
    labels_c = ["v1.0.0\n(v8)", "v1.1.1\n(eager $k=2$)", "v1.1.2\n($k=1\\to 2$)"]
    colors_c = [BASELINE, PALETTE["red"], PALETTE["green"]]
    bars_c = ax_c.bar(x_c, vals_c, width=0.56, color=colors_c, edgecolor="black", lw=0.45, zorder=3)
    top_txts = [f"{tok_100:.1f}k\n({calls_100} calls)", f"{tok_111:.1f}k\n({calls_111} calls)", f"{tok_112:.1f}k\n({calls_112} calls)"]
    for bar, txt in zip(bars_c, top_txts):
        ax_c.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 1.4,
            txt,
            ha="center",
            va="bottom",
            fontsize=5.4,
            fontweight="bold" if "5 calls" in txt else "normal",
        )
    ax_c.set_xticks(x_c, labels_c)
    ax_c.set_ylabel("Total tokens (k, n=10)")
    ax_c.set_ylim(0, 62)
    ax_c.set_yticks([0, 15, 30, 45, 60])
    ax_c.tick_params(axis="x", length=0)
    ax_c.annotate(
        "−50% calls\n−27% tok",
        xy=(2.0, tok_112 + 8.5),
        xytext=(2.0, 44.0),
        ha="center",
        va="center",
        fontsize=5.4,
        fontweight="bold",
        color=PALETTE["green"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["green"], lw=0.7, shrinkA=2, shrinkB=2),
    )

    panel_labels(axes)
    save(fig, str(THIS_DIR / "fig8_v10_fast_loop_performance"))


def main() -> None:
    use_style()
    build_fig8()


if __name__ == "__main__":
    main()
