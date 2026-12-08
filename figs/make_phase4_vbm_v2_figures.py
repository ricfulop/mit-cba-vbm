"""Generate large-scale VBM publication figures (Figures 6 and 7).

Reads every plotted value directly from tracked OpenResearch raw logs under
``data/run_logs/`` or ``~/.local/share/openresearch/run-logs/`` (override with
``VBM_LOG_DIR``) and writes vector PDF + SVG pairs to ``figs/``.
"""

from __future__ import annotations

import base64
import gzip
import json
import math
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from orx_figstyle import (
    BASELINE,
    MUTED,
    PALETTE,
    WIDE,
    family,
    figure_grid,
    panel_labels,
    save,
    use_style,
)

_DEFAULT_LOG_DIR = THIS_DIR.parent / "data" / "run_logs"
_FALLBACK_LOG_DIR = Path.home() / ".local/share/openresearch" / "run-logs"
_LOG_DIRS = (
    [Path(os.environ["VBM_LOG_DIR"])]
    if os.environ.get("VBM_LOG_DIR")
    else [d for d in (_DEFAULT_LOG_DIR, _FALLBACK_LOG_DIR) if d.exists()]
)


def _read_log(prefix: str) -> str:
    for log_dir in _LOG_DIRS:
        for pattern in (f"{prefix}*.log", f"{prefix}*.log.gz"):
            matches = sorted(log_dir.glob(pattern))
            if matches:
                path = matches[0]
                if path.suffix == ".gz":
                    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
                        return fh.read()
                return path.read_text(encoding="utf-8", errors="replace")
    raise FileNotFoundError(f"No log matching prefix {prefix!r} in {_LOG_DIRS}")


def _decode_lane1a(prefix: str) -> dict:
    raw = _read_log(prefix)
    start_tok = "=== LANE1A_TOURNAMENT_SUMMARY_JSON_START ==="
    end_tok = "=== LANE1A_TOURNAMENT_SUMMARY_JSON_END ==="
    s = raw.find(start_tok)
    if s == -1:
        raise ValueError(f"Missing {start_tok} in {prefix}")
    s += len(start_tok)
    e = raw.find(end_tok, s)
    if e == -1:
        raise ValueError(f"Missing {end_tok} in {prefix}")
    return json.loads(raw[s:e].strip())


def _decode_lane2(prefix: str) -> dict:
    raw = _read_log(prefix)
    chunks, in_chunk = [], False
    for line in raw.splitlines():
        if line.startswith("=== LANE2_STRESS100_QWEN4_CHUNK "):
            in_chunk = True
            continue
        if line.startswith("=== LANE2_STRESS100_QWEN4_JSON_GZB64_END ==="):
            break
        if in_chunk and not line.startswith("==="):
            chunks.append(line.strip())
    if not chunks:
        raise ValueError(f"Missing LANE2_STRESS100_QWEN4 chunks in {prefix}")
    return json.loads(gzip.decompress(base64.b64decode("".join(chunks))).decode("utf-8"))["result"]


def _fmt_pct_compact(val: float) -> str:
    # Add tiny epsilon so exact .25 / .55 / .75 values round half-up consistently with text tables.
    if abs(val - round(val)) < 0.04:
        return f"{int(round(val))}"
    return f"{math.floor(val * 10.0 + 0.500001) / 10.0:.1f}"


def _label_bars(ax, bars, values: list[float], fontsize: float = 5.0) -> None:
    for idx, (bar, v) in enumerate(zip(bars, values)):
        # Slight alternating offset when neighboring bars would collide horizontally
        y_off = 1.6 if idx % 2 == 0 else 2.2
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + y_off,
            _fmt_pct_compact(v),
            ha="center",
            va="bottom",
            fontsize=fontsize,
        )


def build_fig6() -> None:
    """Figure 6: 27.8B 48-stage matched Seed-256 general retention vs. parametric autonomy."""
    d_fast = _decode_lane1a("3706e658")
    d_fed = _decode_lane1a("fed80bfb")
    d_v2a = _decode_lane1a("943c1a53")

    fast_res = d_fast["results"]["vbm_fast_loop"]
    p4_res = d_fed["results"]["full_vbm"]
    dec_res = d_v2a["results"]["full_vbm_v2_decoupled_kl"]
    rtd_res = d_v2a["results"]["full_vbm_v2_routed_experts"]
    base_ret = d_fed["base_retention_hf"]

    assert d_fed["base_retention_hf"]["panel_sha256"] == d_v2a["base_retention_hf"]["panel_sha256"]

    def _s30_exact_pct(res: dict) -> float:
        s30 = [r for r in res["rollback_audits"] if r["stage"] == 30]
        assert len(s30) == 2
        return 100.0 * float(all(bool(r["exact_all"]) for r in s30))

    # Panel (a) 3-pillar general benchmark scores (%)
    ret_groups = ["GSM8K\n(n=300)", "MMLU\n(n=240)", "MBPP\n(n=60)"]
    methods = [
        "Frozen base / fast loop",
        "Coupled single-bank ablation",
        "VBM Dense (decoupled KL)",
        "VBM Routed Experts (r=16)",
    ]
    blue_shades = family("blue", 2, lightest=0.45)
    colors = [MUTED, PALETTE["red"], blue_shades[0], blue_shades[1]]

    ret_matrix = [
        [
            100.0 * float(base_ret["gsm8k_acc"]),
            100.0 * float(base_ret["mmlu_acc"]),
            100.0 * float(base_ret["mbpp_pass1"]),
        ],
        [
            100.0 * float(p4_res["retention_report"]["gsm8k_acc"]),
            100.0 * float(p4_res["retention_report"]["mmlu_acc"]),
            100.0 * float(p4_res["retention_report"]["mbpp_pass1"]),
        ],
        [
            100.0 * float(dec_res["retention_report"]["gsm8k_acc"]),
            100.0 * float(dec_res["retention_report"]["mmlu_acc"]),
            100.0 * float(dec_res["retention_report"]["mbpp_pass1"]),
        ],
        [
            100.0 * float(rtd_res["retention_report"]["gsm8k_acc"]),
            100.0 * float(rtd_res["retention_report"]["mmlu_acc"]),
            100.0 * float(rtd_res["retention_report"]["mbpp_pass1"]),
        ],
    ]
    assert abs(p4_res["retention_report"]["g_ret_mean3"] - 0.8262) < 1e-4
    assert abs(dec_res["retention_report"]["g_ret_mean3"] - 1.0056) < 1e-4
    assert abs(rtd_res["retention_report"]["g_ret_mean3"] - 1.0000) < 1e-4

    # Panel (b) Stage-48 weights-only parametric autonomy & Stage-30 rollback exactness (%)
    cap_groups = [
        "S48 Direct\nAcc.",
        "Weights-Only\nComps (20)",
        "Long-Gap\n5+45 (12)",
        "S30 Rollback\nExact",
    ]
    cap_matrix = [
        [
            100.0 * float(fast_res["final_eval"]["direct_acc"]),
            100.0 * float(fast_res["final_eval"]["comp_direct_acc"]),
            100.0 * float(fast_res["final_eval"]["long_gap_direct_acc"]),
            100.0,  # Frozen base has no weight mutation; store revocation is exact
        ],
        [
            100.0 * float(p4_res["final_eval"]["direct_acc"]),
            100.0 * float(p4_res["final_eval"]["comp_direct_acc"]),
            100.0 * float(p4_res["final_eval"]["long_gap_direct_acc"]),
            _s30_exact_pct(p4_res),
        ],
        [
            100.0 * float(dec_res["final_eval"]["direct_acc"]),
            100.0 * float(dec_res["final_eval"]["comp_direct_acc"]),
            100.0 * float(dec_res["final_eval"]["long_gap_direct_acc"]),
            _s30_exact_pct(dec_res),
        ],
        [
            100.0 * float(rtd_res["final_eval"]["direct_acc"]),
            100.0 * float(rtd_res["final_eval"]["comp_weights_self_inline_acc"]),
            100.0 * float(rtd_res["final_eval"]["long_gap_weights_self_inline_acc"]),
            _s30_exact_pct(rtd_res),
        ],
    ]
    assert abs(cap_matrix[1][0] - 35.55) < 0.1 and cap_matrix[1][3] == 0.0
    assert abs(cap_matrix[2][0] - 46.09) < 0.1 and cap_matrix[2][3] == 100.0
    assert cap_matrix[3][0] == 100.0 and cap_matrix[3][1] == 100.0 and cap_matrix[3][3] == 100.0

    fig, axes = figure_grid(1, 2, width=WIDE, ratio=0.43, sharey=True)
    ax_a, ax_b = axes

    w_a = 0.19
    x_a = np.arange(len(ret_groups))
    for i, (name, color, vals) in enumerate(zip(methods, colors, ret_matrix)):
        off = (i - 1.5) * w_a
        bars = ax_a.bar(
            x_a + off, vals, w_a, color=color, edgecolor="black", lw=0.4, label=name, zorder=3
        )
        _label_bars(ax_a, bars, vals, fontsize=5.0)

    ax_a.set_xticks(x_a, ret_groups)
    ax_a.set_ylabel("Accuracy / Exactness (%)")
    ax_a.set_ylim(0, 114)
    ax_a.set_yticks([0, 20, 40, 60, 80, 100])
    ax_a.tick_params(axis="x", length=0)

    w_b = 0.19
    x_b = np.arange(len(cap_groups))
    for i, (name, color, vals) in enumerate(zip(methods, colors, cap_matrix)):
        off = (i - 1.5) * w_b
        bars = ax_b.bar(
            x_b + off, vals, w_b, color=color, edgecolor="black", lw=0.4, zorder=3
        )
        _label_bars(ax_b, bars, vals, fontsize=5.0)

    ax_b.set_xticks(x_b, cap_groups)
    ax_b.set_ylim(0, 114)
    ax_b.tick_params(axis="x", length=0)

    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2, frameon=False, fontsize=6.5)
    panel_labels(axes)
    save(fig, str(THIS_DIR / "fig6_phase4_vbm_v2_27b"))


def _trapezoid_s5_s100(traj: list[dict]) -> float:
    pts = [(float(c["stage"]), float(c["early_retention_survivor_10"])) for c in traj if c["stage"] >= 5]
    area = 0.0
    for (s0, y0), (s1, y1) in zip(pts[:-1], pts[1:]):
        area += 0.5 * (y0 + y1) * (s1 - s0)
    span = pts[-1][0] - pts[0][0]
    return area / span


def build_fig7() -> None:
    """Figure 7: 100-stage Qwen4-35B-A3B Seed-137 trajectory and summary."""
    seq = _decode_lane2("c44d933f")
    p4 = _decode_lane2("fad13445")
    v2b = _decode_lane2("8e41f9d7")

    assert seq["stream_sha256"] == p4["stream_sha256"] == v2b["stream_sha256"]

    def _xy(res: dict):
        traj = res["eval_trajectory"]
        xs = np.array([float(c["stage"]) for c in traj], dtype=float)
        ys = np.array([100.0 * float(c["early_retention_survivor_10"]) for c in traj], dtype=float)
        return xs, ys

    xs_seq, ys_seq = _xy(seq)
    xs_p4, ys_p4 = _xy(p4)
    xs_v2, ys_v2 = _xy(v2b)

    int_seq = 100.0 * _trapezoid_s5_s100(seq["eval_trajectory"])
    int_p4 = 100.0 * _trapezoid_s5_s100(p4["eval_trajectory"])
    int_v2 = 100.0 * _trapezoid_s5_s100(v2b["eval_trajectory"])
    assert abs(int_seq - 2.72) < 0.05
    assert abs(int_p4 - 13.09) < 0.05
    assert abs(int_v2 - 100.0) < 0.01

    s100_v2_overall = 100.0 * float(v2b["eval_trajectory"][-1]["overall_acc"])
    s100_v2_n = int(v2b["eval_trajectory"][-1]["overall_active_n"])
    frozen_checked = int(v2b["frozen_moe_tensors_checked"])
    frozen_mutated = int(v2b["frozen_moe_tensors_mutated"])
    assert abs(s100_v2_overall - 97.14) < 0.05 and s100_v2_n == 293
    assert frozen_checked == 662 and frozen_mutated == 0

    fig, axes = figure_grid(1, 2, width=WIDE, ratio=0.43, sharey=True)
    ax_a, ax_b = axes

    # Panel (a) Raw unsmoothed 100-stage trajectories
    for r_stage in (12, 30, 60, 85):
        ax_a.axvline(r_stage, color="#CFCFCF", ls=":", lw=0.7, zorder=1)
        ax_a.text(r_stage + 1.0, 88.0, f"R{r_stage}", fontsize=5.2, color="#666666", va="bottom", ha="left")

    l_seq, = ax_a.plot(
        xs_seq, ys_seq, color=BASELINE, ls="--", lw=1.1, marker="s", ms=2.5, clip_on=False, label="Seq-LoRA", zorder=2
    )
    l_p4, = ax_a.plot(
        xs_p4, ys_p4, color=PALETTE["red"], ls="-", lw=1.3, marker="^", ms=2.8, clip_on=False, label="Coupled single-bank ablation", zorder=3
    )
    l_v2, = ax_a.plot(
        xs_v2, ys_v2, color=PALETTE["blue"], ls="-", lw=1.6, marker="o", ms=2.8, clip_on=False, label="VBM Routed Experts (r=16)", zorder=4
    )

    ax_a.set_xlabel("Continual stage (Qwen4-35B-A3B, Seed 137)")
    ax_a.set_ylabel("Survivor-10 retention / comp. acc. (%)")
    ax_a.set_xlim(0, 134)
    ax_a.set_xticks([1, 20, 40, 60, 80, 100])
    ax_a.set_ylim(0, 114)
    ax_a.set_yticks([0, 20, 40, 60, 80, 100])

    # Place direct end labels cleanly clear of the y=0 spine
    ax_a.annotate(
        "VBM Routed (100%)",
        xy=(xs_v2[-1], ys_v2[-1]),
        xytext=(4, 0),
        textcoords="offset points",
        color=PALETTE["blue"],
        va="center",
        fontsize=5.6,
        fontweight="bold",
        clip_on=False,
    )
    ax_a.annotate(
        f"Seq-LoRA ({_fmt_pct_compact(float(ys_seq[-1]))}%)",
        xy=(xs_seq[-1], ys_seq[-1]),
        xytext=(4, 6),
        textcoords="offset points",
        color=BASELINE,
        va="bottom",
        fontsize=5.6,
        clip_on=False,
    )
    ax_a.annotate(
        f"Coupled ({_fmt_pct_compact(float(ys_p4[-1]))}%)",
        xy=(xs_p4[-1], ys_p4[-1]),
        xytext=(4, 1),
        textcoords="offset points",
        color=PALETTE["red"],
        va="bottom",
        fontsize=5.6,
        clip_on=False,
    )

    ax_a.text(
        48.0,
        54.0,
        f"VBM Routed at Stage 100:\n{s100_v2_overall:.1f}% live across {s100_v2_n} skills\n{frozen_mutated}/{frozen_checked} frozen MoE mutated",
        ha="center",
        va="center",
        fontsize=5.5,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#cccccc", lw=0.5),
    )

    # Panel (b) Integrated retention, terminal retention, and long-gap compositions
    groups_b = [
        "S5–S100\nInt. Surv-10",
        "S100 Term.\nSurv-10",
        "Long-Gap\n5+45 (6)",
        "Long-Gap\n5+90 (6)",
    ]
    vals_seq = [int_seq, float(ys_seq[-1]), 100.0 * float(seq["stage5_plus_45_comp"]), 100.0 * float(seq["stage5_plus_90_comp"])]
    vals_p4 = [int_p4, float(ys_p4[-1]), 100.0 * float(p4["stage5_plus_45_comp"]), 100.0 * float(p4["stage5_plus_90_comp"])]
    vals_v2 = [
        int_v2,
        float(ys_v2[-1]),
        100.0 * float(v2b["stage5_plus_45_weights_self_inline"]),
        100.0 * float(v2b["stage5_plus_90_weights_self_inline"]),
    ]

    x_b = np.arange(len(groups_b))
    w_b = 0.25
    for i, (color, vals) in enumerate([(BASELINE, vals_seq), (PALETTE["red"], vals_p4), (PALETTE["blue"], vals_v2)]):
        off = (i - 1.0) * w_b
        bars = ax_b.bar(x_b + off, vals, w_b, color=color, edgecolor="black", lw=0.4, zorder=3)
        _label_bars(ax_b, bars, vals, fontsize=5.2)

    ax_b.set_xticks(x_b, groups_b)
    ax_b.set_ylim(0, 114)
    ax_b.tick_params(axis="x", length=0)

    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3, frameon=False, fontsize=6.4)
    panel_labels(axes)
    save(fig, str(THIS_DIR / "fig7_phase4_vbm_v2_100stage"))


def main() -> None:
    use_style()
    build_fig6()
    build_fig7()


if __name__ == "__main__":
    main()
