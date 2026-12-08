"""Main baseline evaluation runner executing Experiments A-E and logging via orx_run."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import orx_run as orx
except Exception:
    sys.stderr.write("orx_run.py is missing, so this run reports no progress\n")

    class _Off:
        def __getattr__(self, name):
            return self

        def __call__(self, *args, **kwargs):
            return self

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    sys.modules["orx_run"] = _Off()
    import orx_run as orx

from vbm.experiments import (
    run_exp_a_stream,
    run_exp_b_retrieval_scaling,
    run_exp_c_poisoning_and_quarantine,
    run_exp_d_economics_and_latency,
    run_exp_e_slow_loop_torch,
)


def main() -> None:
    t0 = time.perf_counter()
    orx.plan(
        [
            {"phase": "exp_a_stream", "of": 5, "unit": "regimes"},
            {"phase": "exp_b_bloat", "of": 7, "unit": "sizes"},
            {"phase": "exp_c_poison", "of": 4, "unit": "dags"},
            {"phase": "exp_d_econ", "of": 1, "unit": "models"},
            {"phase": "exp_e_slowloop", "of": 4, "unit": "fractions"},
        ]
    )

    run = orx.progress(total=5, unit="regimes", phase="exp_a_stream", interval=0.0)
    exp_a = run_exp_a_stream(seeds=5, n_tasks=200)
    for idx, rname in enumerate(["plain_rlm", "unverified_t5", "clm_monotone", "clm_compacted", "clm_full_routed"], 1):
        reg = exp_a["regimes"][rname]
        run.row(
            "stream_regimes",
            regime=rname,
            stream_auc=round(reg["stream_auc"]["mean"], 4),
            cost_usd=round(reg["cost_per_task_usd"]["mean"], 4),
            latency_s=round(reg["latency_per_task_s"]["mean"], 2),
            false_rate=round(reg["false_block_rate"]["mean"], 4),
        )
        run.step(idx)

    stream_acc_full = exp_a["regimes"]["clm_full_routed"]["stream_auc"]["mean"]
    stream_acc_plain = exp_a["regimes"]["plain_rlm"]["stream_auc"]["mean"]
    stream_acc_unverified = exp_a["regimes"]["unverified_t5"]["stream_auc"]["mean"]
    stream_acc_monotone = exp_a["regimes"]["clm_monotone"]["stream_auc"]["mean"]
    cost_per_task_full = exp_a["regimes"]["clm_full_routed"]["cost_per_task_usd"]["mean"]
    cost_per_task_plain = exp_a["regimes"]["plain_rlm"]["cost_per_task_usd"]["mean"]
    run.step(
        5,
        stream_acc_full=round(stream_acc_full, 4),
        stream_acc_plain=round(stream_acc_plain, 4),
        stream_acc_unverified=round(stream_acc_unverified, 4),
        stream_acc_monotone=round(stream_acc_monotone, 4),
        cost_per_task_full=round(cost_per_task_full, 4),
        cost_per_task_plain=round(cost_per_task_plain, 4),
    )

    run.phase("exp_b_bloat", total=7, unit="sizes")
    exp_b = run_exp_b_retrieval_scaling(seeds=5)
    for idx, n in enumerate(exp_b["sizes"], 1):
        mono = exp_b["by_regime"]["monotone"][str(n)]
        comp = exp_b["by_regime"]["compacted"][str(n)]
        app = exp_b["by_regime"]["compacted_applicability"][str(n)]
        run.row(
            "bloat_curve",
            n_blocks=int(n),
            recall_mono=round(mono["recall_at_8"]["mean"], 4),
            recall_comp=round(comp["recall_at_8"]["mean"], 4),
            recall_app=round(app["recall_at_8"]["mean"], 4),
            eff_acc_mono=round(mono["effective_acc"]["mean"], 4),
            eff_acc_app=round(app["effective_acc"]["mean"], 4),
            lat_ms_mono=round(mono["query_latency_ms"]["mean"], 3),
        )
        run.step(idx)
    run.step(
        7,
        bloat_threshold_n=round(exp_b["bloat_threshold_n"], 1),
        monotone_recall_beta=round(exp_b["monotone_recall_power_exponent"], 4),
    )

    run.phase("exp_c_poison", total=4, unit="dags")
    exp_c = run_exp_c_poisoning_and_quarantine(seeds=12)
    for idx, n in enumerate([200, 1000, 5000, 20000], 1):
        row_0 = exp_c["blast_by_size"][f"N={n}_alt=0"]
        row_1 = exp_c["blast_by_size"][f"N={n}_alt=1"]
        run.row(
            "retraction",
            dag_size=int(n),
            hub_blast_alt0=round(row_0["hub_blast_pct"]["mean"], 2),
            hub_blast_alt1=round(row_1["hub_blast_pct"]["mean"], 2),
            rand_blast_alt0=round(row_0["random_blast_pct"]["mean"], 2),
            retract_ms=round(row_0["retract_latency_ms"]["mean"], 3),
        )
        run.step(idx)

    hub_blast_radius = exp_c["blast_by_size"]["N=5000_alt=0"]["hub_blast_pct"]["mean"]
    poison_prob_w0 = exp_c["quarantine_sweep"]["fnr=0.15"]["0"]["mc_poison_prob"]["mean"]
    poison_prob_w200 = exp_c["quarantine_sweep"]["fnr=0.15"]["200"]["mc_poison_prob"]["mean"]
    run.step(
        4,
        hub_blast_radius=round(hub_blast_radius, 2),
        poison_prob_w0=round(poison_prob_w0, 4),
        poison_prob_w200=round(poison_prob_w200, 4),
    )

    run.phase("exp_d_econ", total=1, unit="models")
    exp_d = run_exp_d_economics_and_latency()
    run.step(
        1,
        breakeven_q0_lora=round(exp_d["breakeven_q0_vs_lora"], 2),
        breakeven_q10k_routed=round(exp_d["breakeven_q10k_routed_vs_lora"], 2),
        uncached_margin_q10k=round(exp_d["uncached_margin_q10k_vs_lora"] if "uncached_margin_q10k_vs_lora" in exp_d else exp_d["uncached_per_skill_net_at_q10k"], 2),
    )

    run.phase("exp_e_slowloop", total=4, unit="fractions")
    exp_e = run_exp_e_slow_loop_torch(seeds=5)
    for idx, frac in enumerate(exp_e["fractions"], 1):
        fk = f"{frac:.2f}"
        run.row(
            "slow_loop",
            fraction=float(frac),
            s_held_fast=round(exp_e["arms"]["fast_only_lookup"][fk]["s_held"]["mean"], 4),
            s_held_root=round(exp_e["arms"]["slow_root_only"][fk]["s_held"]["mean"], 4),
            s_held_seq=round(exp_e["arms"]["slow_inlined_seq"][fk]["s_held"]["mean"], 4),
            s_held_dual=round(exp_e["arms"]["slow_inlined_dual_anchor"][fk]["s_held"]["mean"], 4),
            bwt_seq=round(exp_e["arms"]["slow_inlined_seq"][fk]["bwt"]["mean"], 4),
            bwt_dual=round(exp_e["arms"]["slow_inlined_dual_anchor"][fk]["bwt"]["mean"], 4),
        )
        run.step(idx)

    slow_s_held_100 = exp_e["arms"]["slow_inlined_dual_anchor"]["1.00"]["s_held"]["mean"]
    slow_bwt_dual = exp_e["arms"]["slow_inlined_dual_anchor"]["1.00"]["bwt"]["mean"]
    slow_bwt_seq = exp_e["arms"]["slow_inlined_seq"]["1.00"]["bwt"]["mean"]
    run.step(
        4,
        slow_s_held_100=round(slow_s_held_100, 4),
        slow_bwt_dual=round(slow_bwt_dual, 4),
        slow_bwt_seq=round(slow_bwt_seq, 4),
    )
    run.flush()

    elapsed_s = time.perf_counter() - t0
    payload = {
        "runtime_seconds": round(elapsed_s, 3),
        "exp_a_stream": exp_a,
        "exp_b_bloat": exp_b,
        "exp_c_poison": exp_c,
        "exp_d_econ": exp_d,
        "exp_e_slowloop": exp_e,
    }
    os.makedirs("results", exist_ok=True)
    out_path = Path("results/baseline_metrics.json")
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("=== CLM BASELINE SUMMARY ===")
    print(f"Total runtime: {elapsed_s:.2f}s | Output saved: {out_path}")
    print(
        f"Exp A (200 tasks, 5 seeds): Plain RLM acc={stream_acc_plain:.4f} (${cost_per_task_plain:.3f}/task), "
        f"Unverified={stream_acc_unverified:.4f}, Monotone={stream_acc_monotone:.4f}, "
        f"Full CLM Routed={stream_acc_full:.4f} (${cost_per_task_full:.3f}/task)"
    )
    print(
        f"Exp B (N=100..100k, 5 seeds): Bloat threshold N*={exp_b['bloat_threshold_n']:.1f}, "
        f"Monotone recall exponent beta={exp_b['monotone_recall_power_exponent']:.4f}"
    )
    print(
        f"Exp C (20 seeds): N=5000 hub blast radius={hub_blast_radius:.2f}%, "
        f"Pre-consolidation poison prob (FNR=0.15): W=0 -> {poison_prob_w0:.4f}, W=200 -> {poison_prob_w200:.4f}"
    )
    print(
        f"Exp D (Economics): Q=0 break-even vs LoRA={exp_d['breakeven_q0_vs_lora']:.2f} skills, "
        f"Uncached Q=10k net margin=${exp_d['uncached_per_skill_net_at_q10k']:.1f}/skill, "
        f"Routed Q=10k break-even={exp_d['breakeven_q10k_routed_vs_lora']:.2f} skills"
    )
    print(
        f"Exp E (PyTorch 5 seeds, f=1.00): Dual-anchor S_held={slow_s_held_100:.4f}, "
        f"BWT_dual={slow_bwt_dual:.4f} vs BWT_seq={slow_bwt_seq:.4f}"
    )
    print("=== BASELINE_METRICS_JSON_START ===")
    print(json.dumps(payload, separators=(",", ":")))
    print("=== BASELINE_METRICS_JSON_END ===")


if __name__ == "__main__":
    main()
