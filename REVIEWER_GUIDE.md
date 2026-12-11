# Reviewer Guide: Verified Block Models (VBM)

**Manuscript:** *Verified Block Models: Continual Learning from Verifiable Computational Experience* ([`paper.pdf`](paper.pdf))  
**Authors:** Ric Fulop & Neil Gershenfeld (Center for Bits and Atoms, Massachusetts Institute of Technology)  
**Supplementary Material:** [`supplementary.pdf`](supplementary.pdf) ([`SUPPLEMENTARY.md`](SUPPLEMENTARY.md))  
**Master Evidence Index:** [`results/RESULTS_INDEX.md`](results/RESULTS_INDEX.md) & [`results/verified_metrics.json`](results/verified_metrics.json)

This guide is designed for peer reviewers and technical evaluators inspecting the paper, verifying every reported number from immutable raw execution logs, and checking both negative results and offline reproducibility.

---

## 1. Five-Minute Offline Verification Checklist

All unit checks, figure regenerations (`fig2`–`fig7`), manifest/log integrity audits, and PDF builds run **100% offline** on a standard Python `>= 3.11` CPU environment with LaTeX installed (`pdflatex`):

```bash
# 1. Install core package and offline test/plotting dependencies
pip install -e ".[dev]"

# 2. Run the one-command bundle verifier (< 3 s):
#    checks imports, tests/test_vbm.py, 432 manifest rows, 288/288 .log.gz streams, 69/69 UUIDs, and PDFs
python3 scripts/verify_reviewer_bundle.py

# 3. Regenerate all six data figures (fig2..fig7 PDF + SVG) directly from archived raw logs
VBM_LOG_DIR="$PWD/data/run_logs" python3 figs/make_vbm_figures.py
VBM_LOG_DIR="$PWD/data/run_logs" python3 figs/make_phase4_vbm_v2_figures.py

# 4. Run the local 5-experiment CPU simulation & TCO baseline suite
python3 scripts/run_baseline.py

# 5. Rebuild TikZ Figure 1, the 31-page manuscript, and the 10-page supplementary PDF
(cd figs && pdflatex -interaction=nonstopmode -halt-on-error fig1_vbm_overview.tex)
for pass in 1 2 3; do pdflatex -interaction=nonstopmode -halt-on-error paper.tex > /dev/null; done
for pass in 1 2 3; do pdflatex -interaction=nonstopmode -halt-on-error supplementary.tex > /dev/null; done
```

---

## 2. Where Every Paper Claim Lives

Use this map to jump directly from a manuscript section, figure, or table to its implementation folder, raw execution logs, and independent audit report (all `69` cited run UUIDs and `lane4c-h2h-88-w6` are indexed with exact confidence intervals in [`results/RESULTS_INDEX.md`](results/RESULTS_INDEX.md) and [`paper.pdf`](paper.pdf) Appendix A Tables 15–17):

| Paper Section / Visual | Topic & Key Numbers | Experiment Code | Primary Archived Evidence / Audit Ledger |
| :--- | :--- | :--- | :--- |
| **§1–2, Fig. 1, Tab. 1–3** | Dual-loop VBM architecture, 6-tier trust lattice (`T0`–`T5`), & 2D assurance gating | [`vbm/`](vbm/) (`store.py`, `dag.py`, `verifiers.py`) | [`tests/test_vbm.py`](tests/test_vbm.py), [`figs/fig1_vbm_overview.tex`](figs/fig1_vbm_overview.tex) |
| **§3.1, Fig. 2a** | 1M Lean 4 retrieval (`91.1%` R@8 at `3.44 ms` p95) & SE+CSN `0.5270` ceiling | [`experiments/02_1m_retrieval/`](experiments/02_1m_retrieval/README.md) | Logs `eb84a45b`, `0140517b`, `901ce184`, `c841b97c` in `data/run_logs/` |
| **§3.2–3.4, §4.3, Fig. 2b, Tab. 6** | Closed-loop `W_serve` (`bf16`) speedup (`1.351×` E2E, `1.519×` inf., `-84.7%` calls) & `3/3` never-admitted `un_merge()` counterfactual (`96.8%`) | [`experiments/03_closed_loop_and_rollback/`](experiments/03_closed_loop_and_rollback/README.md) | Logs `c880b2cf`, `4f6400d2`, `644ce9c8`, `d07f90d9`, `f8dab127`, `8cbee5bf`; [`phase3bc-verified-results-ledger.md`](data/audit_reports/phase3bc-verified-results-ledger.md) |
| **§3.5, Fig. 5a, Tab. 4** | 150-seed stream ablations & TCO model (`6.4` domains break-even, `5.5–9.4` grid, `$1.56M` vs `$4.30M` at `1,000` domains) | [`experiments/01_core_stream_and_economics/`](experiments/01_core_stream_and_economics/README.md) | Logs `d88ccd9f`, `4a769796`, `4f8c7e69`, `0c4aecd1` |
| **§4.1, §4.7(3)** | 106-task Claude Haiku live stream (`105/106`, `-60.4%` calls, `4/4` Mathlib 140-mod rebuilds) & `claude-opus-5-5` fast-loop H2H (`264/264`, `-32.5%` matched spend) | [`experiments/05_live_api_and_lean_builds/`](experiments/05_live_api_and_lean_builds/README.md) | Logs `5e7b8c4c`, `39236238`, `444dc2b9`; [`data/frontier_h2h/lane4c-h2h-88-w6/`](data/frontier_h2h/lane4c-h2h-88-w6/) & [`phase4-lane4c-final-section.md`](data/audit_reports/phase4-lane4c-final-section.md) |
| **§4.2, Fig. 3, Tab. 5** | 3B/7B/14B slow-loop consolidation (`75.7%`, `80.6%`, `86.5%` 2D math, `24`-stage `fold6`/`cap768` ablations, Py+Lean scaling) | [`experiments/04_slow_loop_consolidation/`](experiments/04_slow_loop_consolidation/README.md) | [`phase2_final_summary.md`](data/audit_reports/phase2_final_summary.md) & [`phase3bc-verified-results-ledger.md`](data/audit_reports/phase3bc-verified-results-ledger.md) |
| **§4.4, §4.7(1), Fig. 4, Tab. 7** | Modeled & live 3-family quorums (`0/315` narrowing, `28/100` unan. cliff, `24/24` fail-closed halt) & min-cut repair (`-775×` blast, `-60%` `.olean`) | [`experiments/06_safety_and_self_healing/`](experiments/06_safety_and_self_healing/README.md) | [`data/quorum_and_receipts/`](data/quorum_and_receipts/) & [`phase4-cross-lane-verified-evidence-ledger.md`](data/audit_reports/phase4-cross-lane-verified-evidence-ledger.md) |
| **§4.5, Fig. 6, Tab. 8** | `27.8B` (`Qwen3.8-27B`) 48-stage tournament + `decoupled_kl` (`G_ret=1.0056`, S30 `<=8.2e-7`) & routed `r=16` experts (`20/20`, `0.0` bleed) | [`experiments/07_phase4_lane1a_dense_tournament/`](experiments/07_phase4_lane1a_dense_tournament/) | [`phase4-lane1a-48stage-n3-report.md`](data/audit_reports/phase4-lane1a-48stage-n3-report.md) & `943c1a53` |
| **§4.6, Fig. 7, Tab. 9** | `Qwen4-35B-A3B` 48/100-stage sparse MoE (`100%` flat S1–100, `97.1%` live `293` skills, `12/12` long-gap, `14.71 ms` swaps, `0/662` frozen MoE) | [`experiments/08_phase4_lane2_stress100/`](experiments/08_phase4_lane2_stress100/) · [`experiments/09_phase4_lane2a_qwen4_48stage/`](experiments/09_phase4_lane2a_qwen4_48stage/) | [`lane2a-s1-s2-s3-report.md`](data/audit_reports/lane2a-s1-s2-s3-report.md), [`phase4-lane2b-qwen4-stress100-seed137-paired-report.md`](data/audit_reports/phase4-lane2b-qwen4-stress100-seed137-paired-report.md) |
| **§4.7(2)** | Hardened `uid/seccomp` Lean v4.36.0 REPL (`18/18` blocks, `2,304` verdicts, redraw noise & `2×2` turn draws) | [`experiments/07_phase4_lane1b_isolation/`](experiments/07_phase4_lane1b_isolation/) | [`phase4-lane1b-final-section.md`](data/audit_reports/phase4-lane1b-final-section.md) |
| **§5, Tab. 10–11** | Frontier fast-loop wrapping (`claude-opus-5-5`) & comparison to 2026 dreaming systems | [`paper.tex`](paper.tex) (§5), [`experiments/05_live_api_and_lean_builds/frontier_h2h/`](experiments/05_live_api_and_lean_builds/frontier_h2h/) | [`data/frontier_h2h/lane4c-h2h-88-w6/`](data/frontier_h2h/lane4c-h2h-88-w6/) |
| **§6, Fig. 5b, Tab. 12** | `1.1T` `Amazon-FMR/Ergo` (`8×B200` Nebius): `1,275`-tensor audit (`256` BF16), `1.07e-6` thin-QR undo, `13.86%` S11 coupling, `TP8+EP8+DSpark` boot | [`experiments/08_phase4_lane3_ergo_1t/`](experiments/08_phase4_lane3_ergo_1t/) | [`phase4-lane3-ergo-1t-single-session-report.md`](data/audit_reports/phase4-lane3-ergo-1t-single-session-report.md) & `14af0422` |
| **§7, Tab. 13–14** | Flagship GigaLean applications (`2.87M` files / `1,484` repos) & companion deployment evidence (`5,580` Lean 4 runs, `0.99`-task break-even, `64.7%` cross-model transfer) | Companion repo: [`mit-cba-gigalean`](https://github.com/ricfulop/mit-cba-gigalean) | Archived separately in [`mit-cba-gigalean`](https://github.com/ricfulop/mit-cba-gigalean) (`paper/snapshot_20261208/`, `paper/snapshot_20261211/`) |
| **§8–9 & App. A (Tab. 15–17)** | Future Work, Conclusion, and complete provenance ledger (`69` cited runs + caveats) | [`results/RESULTS_INDEX.md`](results/RESULTS_INDEX.md) | [`phase4-final-synthesis-report.md`](data/audit_reports/phase4-final-synthesis-report.md) |

---

## 3. Experimental Swarm Design & Cross-Family Auditing

Section S2 of [`supplementary.pdf`](supplementary.pdf) ([`SUPPLEMENTARY.md`](SUPPLEMENTARY.md) §2) documents the multi-agent orchestration protocol used to execute and verify all five benchmark stages:

- **Workspace isolation & resource caps:** Parallel lanes run in isolated git worktrees pinned to base commits with hard wall-clock limits (`2.0–12.0 h`, `24.0 h` total across 5 campaign windows), slot caps (`4–8` concurrent slots), and cloud spend caps (`$2,250` aggregate).
- **Mandatory cross-family log auditing (`418` reviews):** No agent self-certifies a run; every quantitative claim is verified by an auditor from a distinct model family directly against raw `.log.gz` files and pinned commit SHAs, culminating in SHA-256 checksummed ledgers under `data/audit_reports/`.

---

## 4. Documented Negative Results & Audit Disclosures

We preserve every null, negative, failed control, and single-seed / partial boundary alongside headline gains in **Section S4** of [`supplementary.pdf`](supplementary.pdf), **Appendix A** of [`paper.pdf`](paper.pdf), and [`data/audit_reports/`](data/audit_reports/phase4-final-synthesis-report.md):

1. **Pre-publication fixes caught during auditing (§S4.1):** Sub-call trajectory collision halt (`3d55114f`), retrieval phrasing-mask exclusion and `score_buf` aliasing fix (`c841b97c`, `eb84a45b`), per-task RNG decoupling (`4a769796`, `4f8c7e69`), GSM8K truncation parity alignment (`5809b68d`), sparse-MoE shim removal (`eb1383da`), and `historical_skill_carriers` provenance fix (`fad13445`).
2. **Negative & boundary findings (§S4.2):** SE+CSN duplicate-title ceiling (`0.5270`), unmerged `fp32` adapter slowdown (`0.9255×–0.9332×`), `24`-stage `fold6`/`cap768` degradation, coupled single-bank forgetting at `27.8B`/`35B-A3B`/`1.1T`, `27.8B` dense routed swap overhead (`3.98 s`/swap, `0.532×` unbatched), unexecuted `1.1T` 64-layer end-to-end backprop, `28/100` strict unanimity benign-utility cliff, Lean REPL `+env` redraw variance, and Opus `vbm_reuse` cost reversal on missing-dependency fallbacks (`17/88` rows).

---

## 5. Offline CPU vs. Cloud GPU Reproduction Scope

| Scope | What Runs Offline Here (CPU) | Requires External Weights / GPUs / API Keys |
| :--- | :--- | :--- |
| **Core Library, Proofs & Store** | Full `vbm/` package (`tests/test_vbm.py`, `scripts/run_baseline.py`), Z3 SMT & AST verifiers, Ed25519 receipts, SQLite/DAG retraction | Lean 4 `lake` toolchain required only for live `.olean` kernel rebuilds |
| **Audit, Figures & Manuscripts** | `scripts/verify_reviewer_bundle.py`, all `6` figure regeneration scripts (`make_vbm_figures.py`, `make_phase4_vbm_v2_figures.py` reading `data/run_logs/`), `paper.pdf` & `supplementary.pdf` builds | — |
| **Large-Scale Model Training** | Offline driver tests (`tests/test_ergo_lane3_ops.py`, `tests/test_lane2_stress100_driver.py`), raw log inspection (`288` `.log.gz`), sealed grading inputs (`spark_grading_inputs/`) | `1× L40S` (`3B/7B`/1M retrieval), `1× A100-80GB` (`14B`), `1× B200` (`27.8B`/`35B-A3B`), `8× B200` (`Amazon-FMR/Ergo` `1.1T`), live LLM API keys for live quorums/H2H |
