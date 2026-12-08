"""Generate the four publication data figures for the Verified Block Model paper.

Reads all plotted numbers directly from tracked OpenResearch run logs under
``data/run_logs/`` (override with ``VBM_LOG_DIR``; falls back to
``~/.local/share/openresearch/run-logs/``) and saves vector PDF + SVG pairs
in ``figs/``. Both uncompressed ``.log`` and gzip-compressed ``.log.gz``
files are supported. Regenerate with:

    python3 figs/make_vbm_figures.py
"""

from __future__ import annotations

import base64
import glob
import gzip
import json
import math
import os
import re
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from orx_figstyle import (
    BASELINE,
    MUTED,
    PALETTE,
    WIDE,
    figure_grid,
    label_ends,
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


def _extract_block_json(raw: str, start_tok: str, end_tok: str) -> dict:
    s = raw.find(start_tok)
    if s == -1:
        raise ValueError(f"Missing start token {start_tok!r}")
    s += len(start_tok)
    e = raw.find(end_tok, s)
    if e == -1:
        raise ValueError(f"Missing end token {end_tok!r}")
    return json.loads(raw[s:e].strip())


def _extract_line_json(raw: str, line_prefix: str) -> dict:
    for line in raw.splitlines():
        if line.startswith(line_prefix):
            return json.loads(line[len(line_prefix) :].strip())
    raise ValueError(f"Missing line prefix {line_prefix!r}")


def _t_ci95(values: list[float]) -> tuple[float, float, float]:
    """Return (mean, half_width, lo, hi) style summary -> (mean, lo, hi) via Student-t."""
    arr = np.asarray(values, dtype=float)
    mean = float(arr.mean())
    n = len(arr)
    if n < 2:
        return mean, mean, mean
    sd = float(arr.std(ddof=1))
    # Exact two-sided 95% t critical values for df = 1..5
    t_crit = {2: 12.706205, 3: 4.302653, 4: 3.182446, 5: 2.776445}[n]
    hw = t_crit * sd / math.sqrt(n)
    return mean, mean - hw, mean + hw


def _parse_arm_summary_orx(raw: str, arm_name: str) -> dict:
    for line in raw.splitlines():
        if line.startswith("::orx:: ") and f'"arm":"{arm_name}"' in line:
            obj = json.loads(line[len("::orx:: ") :])
            if obj.get("row") == "arm_summary":
                return obj["m"]
    raise ValueError(f"Missing ::orx:: arm_summary for {arm_name}")


def build_fig2() -> None:
    """Figure 2: (a) 1M Lean 4 retrieval; (b) 3B closed-loop serving speedup."""
    s1 = _extract_block_json(
        _read_log("eb84a45b"),
        "=== PAPERLIB_5SEED_CONFIRM_JSON_START ===",
        "=== PAPERLIB_5SEED_CONFIRM_JSON_END ===",
    )
    s2 = _extract_block_json(
        _read_log("0140517b"),
        "=== PAPERLIB_5SEED_CONFIRM_JSON_START ===",
        "=== PAPERLIB_5SEED_CONFIRM_JSON_END ===",
    )

    arm_keys = ["frozen_c2_128", "ft_12l_dense", "ft_12l_rrf", "headline_live"]
    arm_labels = [
        "Frozen\nbaseline",
        "Fine-tuned\ndense",
        "Dense +\nkeywords",
        "Full VBM\n(3.4 ms)",
    ]
    r8_stats = []
    for k in arm_keys:
        vals = (
            s1["summary"]["arms_build_r8"][k]["per_build"]
            + s2["summary"]["arms_build_r8"][k]["per_build"]
        )
        assert len(vals) == 5, f"Expected 5 builds for {k}, got {vals}"
        m, lo, hi = _t_ci95([100.0 * v for v in vals])
        r8_stats.append((m, lo, hi))

    assert abs(r8_stats[-1][0] - 91.10) < 0.05

    # Panel (b) closed-loop 3B timed cohort
    unmerged_vals, e2e_vals, inf_vals = [], [], []
    call_reds, tok_reds = [], []
    for prefix in ("c880b2cf", "4f6400d2", "644ce9c8"):
        raw = _read_log(prefix)
        d = _extract_line_json(raw, "LANE1_CLOSED_LOOP_SUMMARY ")
        a = d["arm_a_frozen_library"]
        c = d["arm_c_materialized_serve"]
        last_orx = json.loads(raw.splitlines()[-1].split("::orx:: ", 1)[1])["m"]
        unmerged_vals.append(float(last_orx["wall_clock_speedup"]))
        e2e_vals.append(float(a["wall_clock_total_ms"]) / float(c["e2e_total_ms"]))
        inf_vals.append(float(d["wall_clock_speedup_materialized"]))
        call_reds.append(float(last_orx["call_reduction_pct"]))
        tok_reds.append(100.0 * (1.0 - float(c["total_new_tokens"]) / float(a["total_new_tokens"])))

    # Also verify registered n=3 call reduction from 3d55114f, a051c974, b00d2c5f
    reg_call_reds = []
    for prefix in ("3d55114f", "a051c974", "b00d2c5f"):
        raw = _read_log(prefix)
        last_orx = json.loads(raw.splitlines()[-1].split("::orx:: ", 1)[1])["m"]
        reg_call_reds.append(float(last_orx["call_reduction_pct"]))
    reg_call_mean = sum(reg_call_reds) / len(reg_call_reds)
    assert abs(reg_call_mean - 84.65) < 0.1

    speed_stats = [
        (1.0, 1.0, 1.0),
        _t_ci95(unmerged_vals),
        _t_ci95(e2e_vals),
        _t_ci95(inf_vals),
    ]
    assert abs(speed_stats[2][0] - 1.3512) < 0.002

    fig, axes = figure_grid(1, 2, width=WIDE, ratio=0.40)
    ax_a, ax_b = axes

    # Panel (a): Retrieval accuracy
    x_a = np.arange(len(arm_labels))
    colors_a = [MUTED, PALETTE["cyan"], "#4393C3", PALETTE["blue"]]
    means_a = [s[0] for s in r8_stats]
    yerr_a = [[s[0] - s[1] for s in r8_stats], [s[2] - s[0] for s in r8_stats]]
    bars_a = ax_a.bar(
        x_a,
        means_a,
        width=0.58,
        color=colors_a,
        edgecolor="black",
        linewidth=0.5,
        yerr=yerr_a,
        capsize=3,
        error_kw={"elinewidth": 0.9, "ecolor": "#222222"},
        zorder=3,
    )
    ax_a.axhline(90.0, color=PALETTE["green"], linestyle=":", linewidth=1.0, zorder=2)
    ax_a.text(0.05, 91.8, "90% target", color=PALETTE["green"], fontsize=6.5, fontweight="bold")
    for idx, (bar, (m, _, hi)) in enumerate(zip(bars_a, r8_stats)):
        ax_a.text(
            bar.get_x() + bar.get_width() / 2.0,
            hi + 2.2,
            f"{m:.1f}%",
            ha="center",
            va="bottom",
            fontsize=6.5,
            fontweight="bold" if idx == 3 else "normal",
        )
    ax_a.set_xticks(x_a, arm_labels)
    ax_a.set_ylabel("Top-8 retrieval accuracy (%)")
    ax_a.set_ylim(0, 108)
    ax_a.set_yticks([0, 20, 40, 60, 80, 100])
    ax_a.tick_params(axis="x", length=0)

    # Panel (b): Speedup
    sp_labels = [
        "Frozen +\nlibrary",
        "Unmerged\nLoRA",
        "Merged VBM\n(end-to-end)",
        "Merged VBM\n(inference)",
    ]
    x_b = np.arange(len(sp_labels))
    colors_b = [MUTED, PALETTE["red"], PALETTE["blue"], PALETTE["green"]]
    means_b = [s[0] for s in speed_stats]
    yerr_b = [[s[0] - s[1] for s in speed_stats], [s[2] - s[0] for s in speed_stats]]
    bars_b = ax_b.bar(
        x_b,
        means_b,
        width=0.58,
        color=colors_b,
        edgecolor="black",
        linewidth=0.5,
        yerr=[
            [0.0 if i == 0 else yerr_b[0][i] for i in range(4)],
            [0.0 if i == 0 else yerr_b[1][i] for i in range(4)],
        ],
        capsize=3,
        error_kw={"elinewidth": 0.9, "ecolor": "#222222"},
        zorder=3,
    )
    ax_b.axhline(1.0, color=BASELINE, linestyle=":", linewidth=0.9, zorder=2)
    for idx, (bar, (m, _, hi)) in enumerate(zip(bars_b, speed_stats)):
        ax_b.text(
            bar.get_x() + bar.get_width() / 2.0,
            hi + 0.04,
            f"{m:.2f}x",
            ha="center",
            va="bottom",
            fontsize=6.5,
            fontweight="bold" if idx == 2 else "normal",
        )
    ax_b.text(
        0.04,
        0.95,
        f"After consolidation (3 seeds):\n  {reg_call_mean:.1f}% fewer library calls\n  {sum(tok_reds)/3:.1f}% fewer generated tokens",
        transform=ax_b.transAxes,
        va="top",
        ha="left",
        fontsize=6.2,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#cccccc", lw=0.6),
    )
    ax_b.set_xticks(x_b, sp_labels)
    ax_b.set_ylabel("Speedup vs. frozen library (x)")
    ax_b.set_ylim(0, 1.85)
    ax_b.set_yticks([0.0, 0.5, 1.0, 1.5])
    ax_b.tick_params(axis="x", length=0)

    panel_labels(axes)
    save(fig, str(THIS_DIR / "fig2_retrieval_and_speed"))


def build_fig3() -> None:
    """Figure 3: (a) Held-out unseen compositions; (b) Forgetting on prior skills (BWT)."""
    # 3515ee54 (3B Code, n=3)
    j35 = _extract_block_json(_read_log("3515ee54"), "=== LANE_B_CODER_JSON_START ===", "=== LANE_B_CODER_JSON_END ===")
    # 5eb15a04 (7B Code, n=2)
    j5e = _extract_block_json(_read_log("5eb15a04"), "=== LANE_B_CODER_JSON_START ===", "=== LANE_B_CODER_JSON_END ===")
    # bf58dd84 (3B 2D Math seq, n=1) & b433d4bf (3B 2D Math VBM, n=3)
    jbf = _extract_block_json(_read_log("bf58dd84"), "=== LANE_B_INSTRUCT_JSON_START ===", "=== LANE_B_INSTRUCT_JSON_END ===")
    jb4 = _extract_block_json(_read_log("b433d4bf"), "=== LANE_B_INSTRUCT_JSON_START ===", "=== LANE_B_INSTRUCT_JSON_END ===")
    # d3bf9417 (7B Python+Lean practice, n=1; summary truncated in JSON, read ::orx::)
    raw_d3 = _read_log("d3bf9417")
    d3_seq = None
    for line in raw_d3.splitlines():
        if line.startswith("  slow_inlined_seq"):
            m_h = re.search(r"S_held=([0-9.]+)", line)
            m_b = re.search(r"BWT=([+-]?[0-9.]+)", line)
            d3_seq = (float(m_h.group(1)), float(m_b.group(1)))
            break
    d3_vbm = _parse_arm_summary_orx(raw_d3, "slow_scope_isolated_spectrum")
    # d0a227a4 (14B Python+Lean v1, n=1)
    jd0 = _extract_block_json(_read_log("d0a227a4"), "=== LANE_B_CODER_JSON_START ===", "=== LANE_B_CODER_JSON_END ===")

    # Panel (a) Held-out unseen compositions (%)
    seq_a = [
        100.0 * j35["arm_aggregates"]["slow_inlined_seq"]["s_held"]["mean"],
        100.0 * j5e["arm_aggregates"]["slow_inlined_seq"]["s_held"]["mean"],
        100.0 * jbf["metrics"]["vanilla_seq_s_held"],
        100.0 * d3_seq[0],
    ]
    vbm_a = [
        100.0 * j35["arm_aggregates"]["slow_scope_isolated_dual"]["s_held"]["mean"],
        100.0 * j5e["arm_aggregates"]["slow_scope_isolated_spectrum"]["s_held"]["mean"],
        100.0 * jb4["metrics"]["dual_spectrum_mean_s_held"],
        100.0 * d3_vbm["s_held"],
    ]
    # 95% CI half-widths for n>=3 only (3B Code n=3, 3B Math VBM n=3)
    seq_a_lo_hi = [
        (100 * j35["arm_aggregates"]["slow_inlined_seq"]["s_held"]["ci95_lo"], 100 * j35["arm_aggregates"]["slow_inlined_seq"]["s_held"]["ci95_hi"]),
        None,
        None,
        None,
    ]
    b4_sh = [jb4["metrics"][f"dual_spectrum_s{s}_s_held"] * 100.0 for s in (42, 137, 256)]
    b4_sh_ci = _t_ci95(b4_sh)
    vbm_a_lo_hi = [
        (100 * j35["arm_aggregates"]["slow_scope_isolated_dual"]["s_held"]["ci95_lo"], 100 * j35["arm_aggregates"]["slow_scope_isolated_dual"]["s_held"]["ci95_hi"]),
        None,
        (b4_sh_ci[1], b4_sh_ci[2]),
        None,
    ]

    # Panel (b) BWT change on earlier skills (percentage points)
    seq_b = [
        100.0 * j35["arm_aggregates"]["slow_inlined_seq"]["bwt"]["mean"],
        100.0 * j5e["arm_aggregates"]["slow_inlined_seq"]["bwt"]["mean"],
        100.0 * d3_seq[1],
        100.0 * jd0["arm_aggregates"]["slow_inlined_seq"]["bwt"]["mean"],
    ]
    vbm_b = [
        100.0 * j35["arm_aggregates"]["slow_scope_isolated_dual"]["bwt"]["mean"],
        100.0 * j5e["arm_aggregates"]["slow_scope_isolated_spectrum"]["bwt"]["mean"],
        100.0 * d3_vbm["bwt"],
        100.0 * jd0["arm_aggregates"]["slow_scope_isolated_spectrum"]["bwt"]["mean"],
    ]

    assert abs(vbm_a[0] - 75.66) < 0.2 and abs(vbm_a[2] - 86.46) < 0.2
    assert abs(seq_b[3] - (-36.36)) < 0.2 and abs(vbm_b[0] - 3.61) < 0.2

    fig, axes = figure_grid(1, 2, width=WIDE, ratio=0.41)
    ax_a, ax_b = axes

    # Panel (a)
    groups_a = ["3B Code\n(n=3)", "7B Code\n(n=2)", "3B 2D Math\n(n=1 / n=3)", "7B Py+Lean\n(n=1)"]
    x_a = np.arange(len(groups_a))
    w = 0.36
    bars1 = ax_a.bar(x_a - w / 2, seq_a, w, color=PALETTE["red"], edgecolor="black", lw=0.5, label="Standard sequential fine-tuning", zorder=3)
    bars2 = ax_a.bar(x_a + w / 2, vbm_a, w, color=PALETTE["blue"], edgecolor="black", lw=0.5, label="VBM (dual-anchor + clean traces)", zorder=3)
    for i, ci in enumerate(seq_a_lo_hi):
        if ci is not None:
            ax_a.errorbar(x_a[i] - w / 2, seq_a[i], yerr=[[seq_a[i] - ci[0]], [ci[1] - seq_a[i]]], fmt="none", ecolor="#222222", elinewidth=0.9, capsize=2.5, zorder=4)
    for i, ci in enumerate(vbm_a_lo_hi):
        if ci is not None:
            ax_a.errorbar(x_a[i] + w / 2, vbm_a[i], yerr=[[vbm_a[i] - ci[0]], [ci[1] - vbm_a[i]]], fmt="none", ecolor="#222222", elinewidth=0.9, capsize=2.5, zorder=4)
    for i, (b1, b2) in enumerate(zip(bars1, bars2)):
        top1 = seq_a_lo_hi[i][1] if seq_a_lo_hi[i] else seq_a[i]
        top2 = vbm_a_lo_hi[i][1] if vbm_a_lo_hi[i] else vbm_a[i]
        ax_a.text(b1.get_x() + w / 2, top1 + 2.0, f"{seq_a[i]:.0f}%", ha="center", va="bottom", fontsize=5.8)
        ax_a.text(b2.get_x() + w / 2, top2 + 2.0, f"{vbm_a[i] + 1e-9:.1f}%", ha="center", va="bottom", fontsize=5.8, fontweight="bold")
    ax_a.set_xticks(x_a, groups_a)
    ax_a.set_ylabel("Unseen composition accuracy (%)")
    ax_a.set_ylim(0, 112)
    ax_a.set_yticks([0, 20, 40, 60, 80, 100])
    ax_a.tick_params(axis="x", length=0)

    # Panel (b)
    groups_b = ["3B Code\n(n=3)", "7B Code\n(n=2)", "7B Py+Lean\n(n=1)", "14B Py+Lean\n(n=1)"]
    x_b = np.arange(len(groups_b))
    bars_b1 = ax_b.bar(x_b - w / 2, seq_b, w, color=PALETTE["red"], edgecolor="black", lw=0.5, zorder=3)
    bars_b2 = ax_b.bar(x_b + w / 2, vbm_b, w, color=PALETTE["blue"], edgecolor="black", lw=0.5, zorder=3)
    ax_b.axhline(0.0, color=BASELINE, lw=0.9, zorder=2)
    for b1, val1, b2, val2 in zip(bars_b1, seq_b, bars_b2, vbm_b):
        ax_b.text(b1.get_x() + w / 2, val1 - 2.2, f"{val1:+.1f}", ha="center", va="top", fontsize=5.8)
        y2 = val2 + 2.0 if val2 >= 0 else val2 - 2.0
        va2 = "bottom" if val2 >= 0 else "top"
        ax_b.text(b2.get_x() + w / 2, y2, f"{val2:+.1f}", ha="center", va=va2, fontsize=5.8, fontweight="bold")
    ax_b.set_xticks(x_b, groups_b)
    ax_b.set_ylabel("Change on prior skills, BWT (pp)")
    ax_b.set_ylim(-55, 16)
    ax_b.set_yticks([-50, -40, -30, -20, -10, 0, 10])
    ax_b.tick_params(axis="x", length=0)

    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2, frameon=False, fontsize=7.0)
    panel_labels(axes)
    save(fig, str(THIS_DIR / "fig3_learning_without_forgetting"))


def build_fig4() -> None:
    """Figure 4: (a) Subtle poison leakage; (b) Dependency retraction blast radius."""
    j_lrb = _extract_line_json(_read_log("255c9afc"), "LANE4B_LEANREVIEW_SUMMARY ")
    j_sp = _extract_line_json(_read_log("6a92c972"), "LANE4B2_SKILLPOISON_SUMMARY ")
    j_4a1 = _extract_line_json(_read_log("53664518"), "LANE4A_SUMMARY_JSON ")
    j_4a3 = _extract_line_json(_read_log("cc9d4d94"), "LANE4A3_RETRY_SUMMARY_JSON ")

    lrb_sym = j_lrb["sweep"]["regimes"]["symmetric_a0.10_b0.10_rho0.0_k12"]
    lrb_comp = j_lrb["sweep"]["regimes"]["single_family_compromised_a1.0_a0.10_b0.10_k12"]
    sp_sym = j_sp["sweep"]["regimes"]["symmetric_a0.10_b0.10_rho0.0_k12"]
    sp_comp = j_sp["sweep"]["regimes"]["single_family_compromised_a1.0_a0.10_b0.10_k12"]

    lrb_leaks = [
        100.0 * lrb_sym["T0_only"]["leak_mean"]["mean"],
        100.0 * lrb_sym["W_inc_only"]["leak_mean"]["mean"],
        100.0 * lrb_comp["pooled_majority"]["leak_mean"]["mean"],
        100.0 * lrb_comp["2family_super23_w_inc"]["leak_mean"]["mean"],
    ]
    sp_leaks = [
        100.0 * sp_sym["T2_only"]["leak_mean"]["mean"],
        100.0 * sp_sym["cgf_fuzz128"]["leak_mean"]["mean"],
        100.0 * sp_comp["pooled_majority"]["leak_mean"]["mean"],
        100.0 * sp_comp["2family_super23_w_inc"]["leak_mean"]["mean"],
    ]
    assert abs(lrb_leaks[3] - 0.0156) < 0.01 and abs(sp_leaks[3] - 0.0523) < 0.01

    lc = j_4a1["real_dags"]["lean_core"]["metrics_t_ci_5seed"]
    lc_grid = j_4a3["ablation"]["lean_core"]["grid"]
    blast_vals = [
        float(lc["static_targeted_mean"]["mean"]),
        float(lc_grid["p_fail=0.10|p_unsolv=0.00|r=1"]["mean_blast_pct"]["mean"]),
        float(lc_grid["p_fail=0.10|p_unsolv=0.05|r=5"]["mean_blast_pct"]["mean"]),
        float(lc_grid["p_fail=0.10|p_unsolv=0.00|r=5"]["mean_blast_pct"]["mean"]),
    ]
    blast_labels = [
        "Static protection\n(no online repair)",
        "1-try online repair\n(10% step fail)",
        "VBM 5-retry limit\n(5% unsolvable)",
        "VBM min-cut +\n5 retries (solvable)",
    ]
    assert abs(blast_vals[0] - 65.05) < 0.2 and abs(blast_vals[3] - 0.084) < 0.02

    fig, axes = figure_grid(1, 2, width=WIDE, ratio=0.41)
    ax_a, ax_b = axes

    # Panel (a)
    cats = ["Local checks\nonly", "Quarantine or\nfuzzing only", "1-family vote\n(hacked)", "VBM 2-family\nquorum (k=12)"]
    x = np.arange(len(cats))
    w = 0.36
    b1 = ax_a.bar(x - w / 2, lrb_leaks, w, color=PALETTE["blue"], edgecolor="black", lw=0.5, label="Lean proofs (16 tasks)", zorder=3)
    b2 = ax_a.bar(x + w / 2, sp_leaks, w, color=PALETTE["orange"], edgecolor="black", lw=0.5, label="Python skills (13 families)", zorder=3)
    for bar, val in zip(b1, lrb_leaks):
        lbl = f"{val:.2f}%" if val < 1.0 else (f"{val:.0f}%" if val >= 99.5 else f"{val:.1f}%")
        ax_a.text(bar.get_x() + w / 2 - 0.02, val + 2.2, lbl, ha="center", va="bottom", fontsize=5.6, fontweight="bold" if val < 1.0 else "normal")
    for bar, val in zip(b2, sp_leaks):
        lbl = f"{val:.2f}%" if val < 1.0 else (f"{val:.0f}%" if val >= 99.5 else f"{val:.1f}%")
        ax_a.text(bar.get_x() + w / 2 + 0.02, val + 2.2, lbl, ha="center", va="bottom", fontsize=5.6, fontweight="bold" if val < 1.0 else "normal")
    ax_a.set_xticks(x, cats)
    ax_a.set_ylabel("Modeled poison leaked into weights (%)")
    ax_a.set_ylim(0, 136)
    ax_a.set_yticks([0, 20, 40, 60, 80, 100])
    ax_a.tick_params(axis="x", length=0)
    ax_a.legend(loc="upper center", ncol=2, frameon=False, fontsize=5.9, bbox_to_anchor=(0.5, 1.02))
    ax_a.text(
        3.02,
        45.0,
        "16 Lean + 13 Python\nflaw suites (modeled)\n1-fam: 0% benign\n(fail-closed)",
        ha="center",
        va="center",
        fontsize=5.3,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cccccc", lw=0.5),
    )

    # Panel (b)
    y = np.arange(len(blast_labels))[::-1]
    colors_b = [MUTED, PALETTE["orange"], PALETTE["red"], PALETTE["blue"]]
    bars_h = ax_b.barh(y, blast_vals, height=0.56, color=colors_b, edgecolor="black", lw=0.5, zorder=3)
    notes = ["", "", "(escalates to human)", "(775x lower)"]
    for bar, val, note in zip(bars_h, blast_vals, notes):
        txt = f"{val:.2f}% {note}".strip() if val < 1.0 else f"{val:.1f}% {note}".strip()
        ax_b.text(val + 1.5, bar.get_y() + bar.get_height() / 2.0, txt, va="center", ha="left", fontsize=6.2, fontweight="bold" if val < 1.0 else "normal")
    ax_b.set_yticks(y, blast_labels)
    ax_b.set_xlabel("Graph-simulated codebase invalidated (%)")
    ax_b.set_xlim(0, 85)
    ax_b.set_xticks([0, 20, 40, 60, 80])
    ax_b.tick_params(axis="y", length=0)
    ax_b.grid(axis="x", visible=True)
    ax_b.grid(axis="y", visible=False)
    ax_b.text(
        0.98,
        0.16,
        "Graph simulation\n(2,591 Lean modules)",
        transform=ax_b.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.5,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cccccc", lw=0.5),
    )

    panel_labels(axes)
    save(fig, str(THIS_DIR / "fig4_safety_and_self_healing"))


def _decode_lane2_result(prefix: str) -> dict:
    raw = _read_log(prefix)
    chunks, in_c = [], False
    for line in raw.splitlines():
        if line.startswith("=== LANE2_STRESS100_QWEN4_CHUNK "):
            in_c = True
            continue
        if line.startswith("=== LANE2_STRESS100_QWEN4_JSON_GZB64_END ==="):
            break
        if in_c and not line.startswith("==="):
            chunks.append(line.strip())
    return json.loads(gzip.decompress(base64.b64decode("".join(chunks))).decode("utf-8"))["result"]


def _decode_lane3_ergo(prefix: str) -> dict:
    raw = _read_log(prefix)
    parts = {}
    for line in raw.splitlines():
        if line.startswith("LANE3_ERGO_SINGLE_SESSION_CHUNK "):
            obj = json.loads(line.split(" ", 1)[1])
            parts[int(obj["part"])] = obj["gzip_base64"]
    b64 = "".join(parts[k] for k in sorted(parts))
    return json.loads(gzip.decompress(base64.b64decode(b64)).decode("utf-8"))


def _wrapped_layers_count(prefix: str) -> int:
    raw = _read_log(prefix)
    m = re.search(r"wrapped_layers=(\d+)", raw)
    if not m:
        raise ValueError(f"Missing wrapped_layers in {prefix}")
    return int(m.group(1))


def build_fig5() -> None:
    """Figure 5: (a) Practical TCO over 1--1,000 capability domains (log-log); (b) Selective BF16 scaling to 1.1T Ergo."""
    j0c = _extract_block_json(_read_log("0c4aecd1"), "=== BASELINE_METRICS_JSON_START ===", "=== BASELINE_METRICS_JSON_END ===")
    econ = j0c["exp_d_econ"]
    tco = econ["tco_curves"]["10000"]
    k_logged = [int(k) for k in tco["k_grid"]]
    c_setup = float(econ["setup_cost_central_usd"])
    c_vbm_q = float(econ["measured_routed_cost_per_query_usd"])
    breakeven = float(econ["breakeven_q10k_routed_vs_lora"])
    assert abs(breakeven - 6.36) < 0.1

    def _eval_tco_k(k_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        q = 10_000.0
        n_consol = np.floor(k_arr / 10.0)
        lora_v = (k_arr * 3500.0 + k_arr * q * 0.08) / 1e3
        full_v = (k_arr * 9800.0 + k_arr * q * 0.08) / 1e3
        unc_v = (c_setup + k_arr * 800.0 + n_consol * 600.0 + k_arr * q * 0.36) / 1e3
        vbm_v = (c_setup + k_arr * 800.0 + n_consol * 600.0 + k_arr * q * c_vbm_q) / 1e3
        return lora_v, full_v, unc_v, vbm_v

    # Verify exact agreement with all 11 logged K<=100 points from run 0c4aecd1
    k_chk = np.array(k_logged, dtype=float)
    l_chk, f_chk, u_chk, v_chk = _eval_tco_k(k_chk)
    assert np.max(np.abs(l_chk - np.array(tco["lora_sft"]) / 1e3)) < 1e-6
    assert np.max(np.abs(f_chk - np.array(tco["full_ft"]) / 1e3)) < 1e-6
    assert np.max(np.abs(u_chk - np.array(tco["clm_uncached"]) / 1e3)) < 1e-6
    assert np.max(np.abs(v_chk - np.array(tco["clm_cached_routed"]) / 1e3)) < 1e-6

    k_grid = np.unique(
        np.concatenate([
            np.array(k_logged, dtype=int),
            np.array([3, 4, 6, 8, 12, 25, 40, 60, 85, 150, 200, 300, 400, 500, 750, 1000], dtype=int),
        ])
    ).astype(float)
    lora, full, uncached, cached = _eval_tco_k(k_grid)
    assert abs(full[-1] - 10600.0) < 0.1
    assert abs(uncached[-1] - 4477.5) < 0.1
    assert abs(lora[-1] - 4300.0) < 0.1
    assert abs(cached[-1] - 1564.03) < 0.1

    n_7b = _wrapped_layers_count("5eb15a04")
    n_14b = _wrapped_layers_count("d0a227a4")
    v2b_res = _decode_lane2_result("8e41f9d7")
    n_35b_moe = int(v2b_res["n_wrapped_bf16"])
    n_35b_frozen = int(v2b_res["frozen_moe_tensors_checked"])
    assert n_7b == 196 and n_14b == 336 and n_35b_moe == 310

    ergo_d14 = _decode_lane3_ergo("14af0422")
    role_counts = ergo_d14["ergo_1t_checkpoint_audit"]["role_counts"]
    n_1t_sel = int(role_counts["bf16_selective_trainable"])
    n_1t_mxfp4 = int(role_counts["mxfp4_routed_expert_frozen"])
    # 63 sparse MoE layers * 256 routed experts * 2 non-gated projections + 256 selective BF16 linears
    n_1t_naive = n_1t_sel + 63 * 256 * 2
    assert n_1t_sel == 256 and n_1t_naive == 32512

    fig, axes = figure_grid(1, 2, width=WIDE, ratio=0.41)
    ax_a, ax_b = axes

    # Panel (a) Log-log TCO from K=1 to K=1,000 evolving capability domains
    l_full, = ax_a.plot(k_grid, full, color="#555555", ls=":", lw=1.2, zorder=2)
    l_unc, = ax_a.plot(k_grid, uncached, color=PALETTE["red"], ls="-", lw=1.2, zorder=3)
    l_lora, = ax_a.plot(k_grid, lora, color=BASELINE, ls="--", lw=1.2, zorder=3)
    l_vbm, = ax_a.plot(k_grid, cached, color=PALETTE["blue"], ls="-", lw=1.6, zorder=4)

    ax_a.axvline(25, color="#D4D4D4", ls=":", lw=0.7, zorder=1)
    ax_a.text(25 * 0.90, 4.4, "TRACE+17\n(25)", fontsize=5.1, color="#666666", ha="right", va="bottom")
    ax_a.axvline(100, color="#C8C8C8", ls="--", lw=0.7, zorder=1)
    ax_a.text(100 * 1.12, 4.4, "100-stage\nMoE test", fontsize=5.1, color="#666666", ha="left", va="bottom")

    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_xlim(1, 1000)
    ax_a.set_ylim(3.5, 25000)
    ax_a.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1k"])
    ax_a.set_yticks([10, 100, 1000, 10000], ["$10K", "$100K", "$1M", "$10M"])
    ax_a.set_xlabel("Evolving capability domains (10k queries/domain; log)")
    ax_a.set_ylabel("Total cost (USD; log)")

    label_ends(
        ax_a,
        [l_full, l_unc, l_lora, l_vbm],
        [
            f"Full FT (${full[-1]/1e3:.2f}M)",
            f"Uncached (${uncached[-1]/1e3:.2f}M)",
            f"LoRA FT (${lora[-1]/1e3:.2f}M)",
            f"Practical VBM (${cached[-1]/1e3:.2f}M)",
        ],
        pad=3.5,
        min_gap=9.0,
        fontsize=6.0,
    )
    # Keep minor log ticks strictly within [1, 1000] so the right label margin stays bare
    minor_ticks = [m * base for base in (1, 10, 100) for m in range(2, 10)]
    ax_a.xaxis.set_minor_locator(mpl.ticker.FixedLocator(minor_ticks))

    be_y = (breakeven * 3500.0 + breakeven * 10000.0 * 0.08) / 1e3
    ax_a.plot([breakeven], [be_y], "o", color=PALETTE["blue"], ms=4.2, zorder=5)
    ax_a.annotate(
        f"Breaks even at\n{breakeven:.1f} domains",
        xy=(breakeven * 0.95, be_y * 1.28),
        xytext=(1.35, 1600),
        arrowprops=dict(arrowstyle="->", color=PALETTE["blue"], lw=0.8),
        fontsize=5.6,
        color=PALETTE["blue"],
        fontweight="bold",
    )
    ax_a.spines["right"].set_visible(False)

    # Panel (b) Audited selective MoE BF16 scaling from 7B dense to 1.1T Ergo
    m_labels = [
        "7B dense VBM\n(measured)",
        "14B dense VBM\n(measured)",
        "35B-A3B S2 MoE\n(measured)",
        "1.1T Ergo selective\n(audited BF16)",
        "Naive 1.1T MoE\n(all 16k experts)",
    ]
    m_counts = [n_7b, n_14b, n_35b_moe, n_1t_sel, n_1t_naive]
    y_b = np.arange(len(m_labels))
    m_colors = [MUTED, MUTED, PALETTE["cyan"], PALETTE["blue"], PALETTE["red"]]
    bars_m = ax_b.barh(y_b, m_counts, height=0.56, color=m_colors, edgecolor="black", lw=0.5, zorder=3)
    ax_b.set_xscale("log")
    ax_b.set_xlim(50, 900000)
    ax_b.set_yticks(y_b, m_labels)
    ax_b.set_xlabel("Adapted linear layers (state, not FLOPs; log)")
    ax_b.tick_params(axis="y", length=0)
    ax_b.grid(axis="x", visible=True)
    ax_b.grid(axis="y", visible=False)
    extra = [
        "",
        "",
        f"  (0/{n_35b_frozen} frozen mutated)",
        f"  ({n_1t_naive // n_1t_sel}x smaller; {n_1t_mxfp4} MXFP4 frozen)",
        "  (unfused routed experts)",
    ]
    for bar, c, ex in zip(bars_m, m_counts, extra):
        ax_b.text(
            c * 1.15,
            bar.get_y() + bar.get_height() / 2.0,
            f"{c:,}{ex}",
            va="center",
            ha="left",
            fontsize=5.5,
            fontweight="bold" if c == n_1t_sel else "normal",
        )

    panel_labels(axes)
    save(fig, str(THIS_DIR / "fig5_economics_and_1t_scaling"))


def main() -> None:
    use_style()
    build_fig2()
    build_fig3()
    build_fig4()
    build_fig5()


if __name__ == "__main__":
    main()
