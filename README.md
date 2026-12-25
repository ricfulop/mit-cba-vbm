# Verified Block Models (VBM)

**Ric Fulop & Neil Gershenfeld**  
Center for Bits and Atoms, Massachusetts Institute of Technology

This repository contains the manuscript, publication figures, core implementation, and organized snapshots of all experiments for **Verified Block Models: Continual Learning from Verifiable Computational Experience** ([`paper.pdf`](paper.pdf)).

> **For Reviewers:** Start with [`REVIEWER_GUIDE.md`](REVIEWER_GUIDE.md) and run `python3 scripts/verify_reviewer_bundle.py` to verify all offline unit tests, `432` run manifests, `288` archived `.log.gz` raw logs (`69/69` paper-cited UUIDs), and compiled PDFs in under 3 seconds. See [`supplementary.pdf`](supplementary.pdf) ([`SUPPLEMENTARY.md`](SUPPLEMENTARY.md)) for the multi-agent experimental swarm design (Section S2), compute ledger (Section S3), and audit disclosures (Section S4).

---

## Overview

A **Verified Block Model (VBM)** turns stateless language models into systems that improve safely as they work:
1. **Fast loop (milliseconds, base weights frozen):** During live use, the model queries a content-addressed library of `1,000,000` verified code/proof blocks (`3.44 ms` p95) and validates new blocks across six trust tiers—from Lean 4 kernel proofs (`T0`) and symbolic math (`T1`) to sandboxed property tests (`T2`) and unit rules (`T3`).
2. **Slow loop (offline cycles, selective weights updated):** Verified skills wait through quarantine and multi-family review (`0/315` pooled live narrowing admits, `0.95%` CP95 upper bound) before consolidated updates (`decoupled_kl` dense dual-anchor or base-anchored `r=16` prompt-routed stage experts with weights-only two-step self-inlining) produce `bfloat16` serving weights (`W_serve`) with zero cross-stage functional rollback bleed (`0.0`).

|  | Classical RL / RLHF | RLVR (Verifiable Rewards) | VBM |
| --- | --- | --- | --- |
| What it optimizes | A reward (points, win/loss, user thumbs-up) | Pass/fail checks (answers, tests, proofs) as a scalar reward; rollout is discarded | Machine-checked blocks (proofs, tests, math, units) saved as reusable tools |
| When weights change | Continuously or often, while the model is acting | Offline post-training on a fixed task mix; weights stay frozen during live use | Only in a separate offline “sleep” step gated by quarantine and review |
| Memory of past work | Usually none (or just whatever fits in the prompt) | None outside weights or prompt; past steps are re-derived in tokens | Permanent library of verified blocks you can search in milliseconds |
| How it avoids bad updates | Tries to get higher reward; can still learn hacks | Imperfect checkers still allow reward hacking; no quarantine or exact rollback | Quarantine + multi-model review + exact rollback |
| Forgetting old skills | Common (especially sequential RL) | Less than SFT, yet sequential gaps and on-policy endogenous forgetting remain | Dual-anchor training keeps earlier skills, backed by permanent blocks |

### Six-Tier Verification Lattice (RLVR vs. VBM)

| Tier | Automated Verifier | Example Artifact | RLVR (Scalar Reward) | VBM Callable? | VBM Weights | VBM Cache? |
| --- | --- | --- | --- | :---: | :---: | :---: |
| T0 | Lean 4 kernel + axiom allowlist | Machine-checked theorem | Weights only (discarded) | Yes | Yes | Yes |
| T1 | Exact symbolic algebra or interval bounds | Exact identity or solver | Weights only (discarded) | Yes | Yes | Yes |
| T2 | Sandboxed execution + held-out property tests | Deterministic helper function | Weights only (discarded) | Yes | Yes | Yes |
| T3 | Dimensional-analysis and scaling checks | Physical unit law | Rubric → weights | Yes | No | No |
| T4 | *k*-of-*n* cross-model agreement | Empirical observation | Judge → weights | Yes | No | No |
| T5 | Unverified text note | Freeform session memo | Self-reward / unused | No | No | No |

---

## Headline Measured Results

| Axis | Measured Result | Folder |
| :--- | :--- | :--- |
| **1M Real Lean 4 Search** | **`91.1%`** top-8 retrieval at **`3.44 ms` p95** across 5 independent 1M builds (`5,000` queries) | [`experiments/02_1m_retrieval/`](experiments/02_1m_retrieval/README.md) |
| **Runtime Speedup After Consolidation** | **`-84.7%`** library calls, **`-37.7%`** tokens, **`1.35×` E2E speedup** (`1.52×` inference-only; `0.93×` without merging weights) | [`experiments/03_closed_loop_and_rollback/`](experiments/03_closed_loop_and_rollback/README.md) |
| **Compositional Transfer (3B–14B)** | **`75.7%–80.6%`** unseen transfer w/ **`+3.6` to `+4.1 pp`** BWT (coding, vs. `-38.4` to `-43.1 pp` seq.); **`86.5%`** 2D math (`-2.8 pp` BWT); **`0% → 16.7%`** Python+Lean scaling up to 14B (`-18.2 → 0.0 pp`) | [`experiments/04_slow_loop_consolidation/`](experiments/04_slow_loop_consolidation/README.md) |
| **Reversible Stage Undo Counterfactual** | **`96.8%`** (`20/21, 20/21, 21/21`) transfer even with `0` admitted Stage-2 rows (`un_merge()` guarantees archived factor removal, not semantic erasure) | [`experiments/03_closed_loop_and_rollback/`](experiments/03_closed_loop_and_rollback/README.md) |
| **Live API Stream & Real Lean Rebuilds** | **`105/106`** solved (`-60.4%` API calls, **`3.7×`** less wait); `4/4` exact 140-module Mathlib 4 Lake rebuilds; `-60%` live `.olean` rebuilds | [`experiments/05_live_api_and_lean_builds/`](experiments/05_live_api_and_lean_builds/README.md) |
| **Modeled Poisoning Quorum** | `16/16` Lean & `13/13` Z3 empirical separation; modeled `k=12` quorum caps leak at **`0.00%–0.05%`** (**`0%` benign availability** if 1 family is 100% compromised) | [`experiments/06_safety_and_self_healing/`](experiments/06_safety_and_self_healing/README.md) |
| **Graph-Simulated Dependency Repair** | **`65.1% → 0.08%`** simulated blast radius (`775×` drop on 2,591-module Lean 4 graph); `-60%` real `.olean` rebuilds | [`experiments/06_safety_and_self_healing/`](experiments/06_safety_and_self_healing/README.md) |
| **27.8B & 35B-A3B Scaling** | On `27.8B` 48-stage (vs. coupled ablation): `decoupled_kl` lifts `G_ret` `0.826 -> 1.006` (S30 rollback `<=8.2e-7`), and prompt-routed `r=16` experts hit `100.0%` direct, `G_ret=1.000` (`0/600` lost), `20/20` self-inlined comps, `0.0` bleed. On `35B-A3B` 100-stage: `100.0%` flat retention (slope `0.0`), `97.1%` live (`293` skills), `12/12` long-gap, `14.7 ms` swaps, `0/662` frozen MoE | [`experiments/07_phase4_lane1a_dense_tournament/`](experiments/07_phase4_lane1a_dense_tournament/) · [`experiments/08_phase4_lane2_stress100/`](experiments/08_phase4_lane2_stress100/) · [`experiments/09_phase4_lane2a_qwen4_48stage/`](experiments/09_phase4_lane2a_qwen4_48stage/) |
| **1.1T Ergo Hardware & Subsystems** | `1,275`-tensor audit isolates `256` BF16 layers (`127×` smaller state, `0/6` frozen mutated); live `TP8+EP8+DSpark` boot in `135.03 s`; `1.07e-6` thin-QR undo (`13.86%` Layer-1 S11 coupling motivating VBM routed experts) | [`experiments/08_phase4_lane3_ergo_1t/`](experiments/08_phase4_lane3_ergo_1t/) |
| **Live Quorums & Frontier H2H** | Live 3-family quorum `0/315` narrowing admits (`28/100` unan. benign cliff; fail-closed HTTP 400 verified); `claude-opus-5-5` `vbm_reuse` cuts matched per-prompt spend `-32.5%` vs. `plain_agent` (`80.0%` vs. `83.8%` solve rate) | [`experiments/06_safety_and_self_healing/`](experiments/06_safety_and_self_healing/) · [`experiments/05_live_api_and_lean_builds/frontier_h2h/`](experiments/05_live_api_and_lean_builds/frontier_h2h/) |
| **v10 Fast-Loop Prover & Live Production (`vbm.gigalean.org`)** | On hard-tier Neon stress (`n=12`), `v8→v9→v10` lifts pass rate **`25.0% → 41.7% → 83.3%`** (`+58.3 pp`, `3.33×`) with `4/4` soundness guards (`S1`–`S4`); live `vbm.gigalean.org` Mathlib P0 hits **`12/12` (100%)** at **`0` LLM calls** (`506.6 ms` median), and paired `v1.1.2` (`Claude Fable 5.2`) cuts LLM calls **`-50%`** (`10 → 5`) & tokens **`-27%`** (`65×` faster on P0-closed proofs) | [`inference/v10/`](inference/v10/) · [`data/v10_fast_loop/`](data/v10_fast_loop/) |
| **Unit Economics (1–1,000 Domains)** | **`6.4`** evolving domains break-even (`$172.2K` vs. `$430.0K` at 100 domains; **`$1.56M` vs. `$4.30M`** at `1,000` domains; `5.5–9.4` domains across cached/routed sensitivity grid) | [`experiments/01_core_stream_and_economics/`](experiments/01_core_stream_and_economics/README.md) |

> **Companion GigaLean Deployment ([`mit-cba-gigalean`](https://github.com/ricfulop/mit-cba-gigalean)):** Across `5,580` kernel-verified Lean 4.37.1 proving runs over three frontier models (summarized in §7.1, Table 15 of `paper.pdf`), persistent VBM blocks lift non-Mathlib proving from **`50.9%` to `78.3%`** (`+27.3 pp`), climb to **`60.0%`** vs. `14.7%` unaided on 8-wave accumulation (`-81.8%` marginal cost; **`0.99`-task** all-in break-even), and achieve **`64.7%`** off-diagonal cross-model proof transfer without retraining (`100%` causal donor reliance).

---

## Flagship Applications (GigaLean Ecosystem — Dec 22, 2026: `7.43M` Files, `166.0M+` Decls, `2,710` Repos)

| Application | Bottleneck Solved | VBM + GigaLean Mechanism |
| :--- | :--- | :--- |
| **Continual Inference on Full Growing Corpus (Flagship)** | Static weights freeze at pretraining cutoff or pay `O(K^2)` retraining as knowledge grows (`98.6%` non-core) | Sub-5 ms external lookup (`3.44 ms` p95) + `v10` fast-loop prover (`inference/v10/`) + decoupled general KL / routed `r=16` experts (`14.7 ms` swaps, `0.0` bleed) over `2,706` daily-mutating Lean 4 repos (`284.35 GiB` Lean 4 / `297.23 GiB` total) |
| **Default "Premise Compiler" for Autonomous Provers** | Provers re-derive missing lemmas from scratch (e.g., `$170K` RH effort) and suffer context rot on `297.23 GiB` | `https://api.gigalean.org/mcp/v1` (`gigalean_type_search`, `gigalean_read_decls`, `4.99×` token cut) with T0 `sorry_free` / `axiom_free` receipts inside RLM code loops |
| **"Hugging Face / npm" for Verified Engineering Verticals** | Bespoke `$200K+` formal audits and prose hallucination across non-math industrial software | Searchable T0–T2 registry across **ZK/Crypto** (`ArkLib`, `Clean`, `EthLib`, `VCVio`; `18.4K` files), **GPU/Compilers & CS** (`TensorLean`, `TorchLean`, `lean-mlir`; `86.1K` ML/GPU + `246.8K` CS/verif), **RTL/Physics/Quantum** (`Sparkle`, `VerilLean`, `QECLean`, `Lean-QuantumInfo`; `56.5K` physics + `5.4K` quantum), and **Formal Law** (`lexifina/lean-us-law`; `102.8K` files) |
| **"Dependabot for Mathematical Truth"** | Silent upstream refactors, `sorry`/axiom injections, and clone mirrors break cross-repo soundness | `VBMVerifiedStore` / `gigalean_vbm_audit` (`100%` recall / `0%` false retractions at `N=10,000`; `3.52 ms` live Lean 4.37.1 retract), trust tiers (`verified_core` / `curated` / `community`), SHA provenance receipts, and automated min-cut PR repair cascades |
| **Real-Time "Formal Science Radar"** | Research labs, DARPA/NSF/FROs, and investors lack live visibility into formalization velocity | `/#stats` (`api/growth_timeline.json`), `830` researcher/lab profiles, and `383` Missing Lemma Leaderboard targets tracking subfield velocity and bottleneck lemmas |

---

## Repository Structure & Supplementary Data

```text
.
├── LICENSE                            # MIT License
├── REVIEWER_GUIDE.md                  # Reviewer verification map, checklists & disclosure index
├── paper.pdf / paper.tex              # Publishable 36-page VBM manuscript + Appendix A audit ledger (Tables 17-19)
├── arxiv_vbm_submission.tar.gz        # Standalone verified arXiv LaTeX + vector PDF bundle (figs 1-8)
├── SUPPLEMENTARY.md                   # Complete swarm design, methodology, compute & reproduction guide
├── supplementary.pdf / .tex           # Typeset 10-page PDF supplementary material (with TikZ Fig. S1)
├── figs/                              # Vector figures (fig1..fig8 PDF/SVG) + figure generators (incl. make_v10_fast_loop_figure.py)
├── vbm/                               # Core VBM Python library (store, DAG, T0-T4, general_anchor, hybrid_slow_loop)
├── inference/
│   └── v10/                           # Canonical v10 fast-loop inference kernel (Lean 4.37.1 daemons, P0/P2, repair, soundness guards, vbm_v9/turbo_lean.py audit-spec/falsify/bwrap receipts)
├── lean_demos/                        # 89 standalone Lean 4.37.1 demos (543 theorems) with Lake + turbo-lean CAS build & zero-unsafe CI gate
├── scripts/                           # verify_reviewer_bundle.py, local baseline runner & smoke scripts
├── tests/                             # Offline unit & driver test suites
├── results/
│   ├── RESULTS_INDEX.md               # Complete claim-to-run-UUID and caveat table (all 69 cited runs)
│   └── verified_metrics.json          # Machine-readable verified metrics ledger
├── data/                              # Complete offline experimental archive (standalone release repo)
│   ├── runs_manifest.csv              # Metadata & hardware accounting for all 432 compute runs
│   ├── experiments_tree.txt           # Full 333-configuration experiment index
│   ├── run_logs/                      # All 288 completed & paper-cited raw run logs (.log.gz, 9.75 MiB)
│   ├── audit_reports/                 # Archived experimental audit reports & evidence ledgers
│   ├── frontier_h2h/                  # Complete claude-opus-5-5 fast-loop H2H dataset (lane4c-h2h-88-w6)
│   ├── quorum_and_receipts/           # Preserved quorum & large-scale verification JSON receipts
│   └── v10_fast_loop/                 # Raw JSON benchmark ledgers for v8->v9->v10 stress & live vbm.gigalean.org (v1.0.0->v1.1.2)
└── experiments/
    ├── 01_core_stream_and_economics/  # Stream bloat/compaction + calibrated TCO model (1-1,000 domains)
    ├── 02_1m_retrieval/               # 1M Lean 4 + SE/CSN neural/hybrid retrieval runners
    ├── 03_closed_loop_and_rollback/   # Closed-loop execution, W_serve timers, and counterfactual control
    ├── 04_slow_loop_consolidation/    # 3B–14B dual-anchor LoRA (1D code, 24-stage, 2D math, Python+Lean)
    ├── 05_live_api_and_lean_builds/   # 106-task Haiku stream, Lake rebuilds, & frontier_h2h (Opus 5.5)
    ├── 06_safety_and_self_healing/    # LeanReviewBench, SkillPoison Z3, min-cut repair, live 3-family quorums
    ├── 07_phase4/                     # Lean theorem calibration & balanced Lean stress builders
    ├── 07_phase4_gigalean/            # Shared executable Python dependency suite
    ├── 07_phase4_lane1a_dense_tournament/ # 27.8B 48-stage dense-hybrid tournament + Dense/Routed modes
    ├── 07_phase4_lane1b_isolation/    # uid/seccomp Lean REPL sandbox + 2x2 turn-budget redraws
    ├── 08_phase4_lane2_stress100/     # 35B-A3B 100-stage stress + uncrowded S12 + Routed Experts
    ├── 08_phase4_lane3_ergo_1t/       # 1.1T Amazon-FMR/Ergo 8xB200 bring-up, Layer-1 & TP8+EP8 serving
    └── 09_phase4_lane2a_qwen4_48stage/# 35B-A3B 48-stage layer targeting, cap384, EWC/RAG & Seed-137 S2
```

---

## Quick Reproduction

```bash
# 1. Verify complete offline reviewer bundle (imports, pytest, 432 manifests, 288 logs, 69/69 UUIDs, PDFs)
python3 scripts/verify_reviewer_bundle.py

# 2. Run core unit tests + canonical v10 inference kernel offline unit tests
pytest -q tests/test_vbm.py
PYTHONPATH=inference/v10 pytest -q inference/v10/tests/vbm_v9/test_v10_stack.py

# 3. Regenerate all data figures (fig2..fig8 PDF + SVG) directly from archived raw logs & JSONs
VBM_LOG_DIR="$PWD/data/run_logs" python3 figs/make_vbm_figures.py
VBM_LOG_DIR="$PWD/data/run_logs" python3 figs/make_phase4_vbm_v2_figures.py
python3 figs/make_v10_fast_loop_figure.py

# 4. Run the local 5-experiment baseline benchmark suite
python3 scripts/run_baseline.py

# 5. Rebuild publication paper PDF, supplementary PDF, and TikZ diagram (3 passes)
(cd figs && pdflatex -interaction=nonstopmode -halt-on-error fig1_vbm_overview.tex)
for pass in 1 2 3; do pdflatex -interaction=nonstopmode -halt-on-error paper.tex > /dev/null; done
for pass in 1 2 3; do pdflatex -interaction=nonstopmode -halt-on-error supplementary.tex > /dev/null; done
```

See [`REVIEWER_GUIDE.md`](REVIEWER_GUIDE.md) for a paper-claim-to-evidence index, and see [`supplementary.pdf`](supplementary.pdf) ([`supplementary.tex`](supplementary.tex)) or [`SUPPLEMENTARY.md`](SUPPLEMENTARY.md) for the complete breakdown of the **5 experimental stages**, **multi-agent swarm design** (`6,506` posts, `418` cross-family reviews, `835` run events), **119.68 hours of compute across 432 runs (285 completed; 69 paper-cited UUIDs + `lane4c-h2h-88-w6`)**, audit checks, and per-suite reproduction instructions, and see [`results/RESULTS_INDEX.md`](results/RESULTS_INDEX.md) and [`results/verified_metrics.json`](results/verified_metrics.json) for machine-readable claim provenance.
