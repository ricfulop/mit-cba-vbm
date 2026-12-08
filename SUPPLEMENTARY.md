# Supplementary Material: Experimental Methodology, Compute Accounting, and Reproducibility Guide

**Paper:** *Verified Block Models: Continual Learning from Verifiable Computational Experience*  
**Authors:** Ric Fulop & Neil Gershenfeld (Center for Bits and Atoms, Massachusetts Institute of Technology)  
**Primary Manuscript:** [`paper.pdf`](paper.pdf) ([`paper.tex`](paper.tex))  
**Reviewer Guide:** [`REVIEWER_GUIDE.md`](REVIEWER_GUIDE.md)  
**PDF Supplementary Material:** [`supplementary.pdf`](supplementary.pdf) ([`supplementary.tex`](supplementary.tex))  
**Summary Index:** [`results/RESULTS_INDEX.md`](results/RESULTS_INDEX.md) & [`results/verified_metrics.json`](results/verified_metrics.json)

---

## 1. Experimental Validation Protocol & Benchmark Stages

Every empirical claim entering the manuscript cleared two independent verification gates:

1. **Immutable Raw Run Logs:** All reported figures and tables are parsed directly from archived raw execution logs (`data/run_logs/*.log.gz`) keyed by unique run UUIDs, or from signed local execution ledgers (`lane4c-h2h-88-w6`), never from summaries or unverified logs.
2. **Independent Log Auditing:** Reported metrics, tables, and code paths were independently audited directly against raw execution logs and pinned commits prior to inclusion, preserving both confirmed gains and negative or null boundaries (Section 4).

Across the complete project lifecycle, the experiment archive recorded **333 tracked experiment configurations** and **432 compute runs** across **407 unique commits**, totaling **119.68 hours** of wall-clock execution (`285` completed `done` runs totaling `102.94 h`; `99` failed preflights/OOMs/diagnostic halts; `46` cancelled runs; `2` lost). All **288 done and paper-cited run logs** (covering **69/69 cited run UUIDs** totaling `56.53 h`, plus `lane4c-h2h-88-w6` @ `26222e6`) are preserved verbatim in `data/run_logs/*.log.gz` (`46.71 MiB` raw / `9.75 MiB` gzipped, `0` missing files).

### 1.1 Summary of Experimental Stages

Orchestration design and telemetry for these five stages are detailed in Section 2.

| Stage | Scientific Scope & Verified Milestones | Compute Backends | Completed Runs & Audit Records |
| :--- | :--- | :--- | :--- |
| **1. Core Mechanics & Failure Characterization** | Identified four failure modes of naive self-improving systems (`N*=1,647` bloat, `15.8%` unquarantined poisoning, `-$160/skill` TCO reversal, `-0.938` sequential BWT); proved synthetic 1M retrieval, static Lean DAG protection, Z3/quorum defense, `24`-task Haiku stream, and small-transformer dual-anchor LoRA. | `4` concurrent slots (local CPU/MPS + cloud GPU) | `55` completed runs establishing the baseline VBM dual-timescale architecture. |
| **2. Real-Scale Retrieval, Live Benchmarks & 3B/7B LoRA** | Scaled slow-loop consolidation to pretrained `Qwen2.5-Coder-3B/7B` (`n=3` 3B `3515ee54`, `n=2` 7B `5eb15a04`, `Z_32^2` `bf58dd84`), scaled live Claude Haiku execution to `106` Ed25519-signed tasks (`5e7b8c4c`), verified `140`-module Mathlib 4 & `arXiv:2407.14091` Lake rebuilds, and localized 1M retrieval walls. | `4` concurrent Hugging Face Jobs slots (`NVIDIA L40S`, `A10G`, `cpu-basic`) + macOS | Audited in `data/audit_reports/phase2_final_summary.md` & [`results/verified_metrics.json`](results/verified_metrics.json). |
| **3. Sub-5 ms 1M Hybrid & Fine-Tuned Retrieval** | Broke both recall and latency walls using `800`-char headers, contrastive fine-tuning (`bge-base-en-v1.5` MRL-384), CUDA-graph query encoding (`0.56–0.88 ms`), GPU BM25 RRF, and `LeanNaturalPoolReranker`. Confirmed `91.10%` R@8 at `3.439 ms` p95 across `5` independent 1M Lean 4 builds; mapped SE+CSN `0.5270` duplicate-title ceiling. | `4` concurrent Modal `NVIDIA L40S` slots | `22` completed runs culminating in `eb84a45b` + `0140517b` (`5,000` queries) and `355M` ceiling proof `c841b97c`. |
| **4. Closed-Loop `W_serve`, 24-Stage Horizon & Repair** | Proved closed-loop `-84.7%` call reduction & `1.351×` E2E speedup with materialized `W_serve` (plus `3/3` never-admitted `un_merge()` controls), ran `24`-stage `2×2` fold vs. cap ablations (`n=3`), tested mixed Python WASI + Lean 4 (`3B–14B` + `7B` practice), verified online min-cut repair (`-775×` blast, `-60%` `.olean`), and proved `k>=12` two-family quorum. | `6` concurrent Modal `L40S` + `A100-80GB` + CPU slots | `36/36` completed runs verified in `data/audit_reports/phase3bc-verified-results-ledger.md`. |
| **5. Large-Scale Validation (27.8B, 35B-A3B, 1.1T Ergo, Quorums, REPL, H2H)** | Validated decoupled general-anchor KL (`G_ret=1.006`, exact S30 rollback) and prompt-routed `r=16` stage experts (`100%` direct, `20/20` self-inlined comps, `0.0` bleed) on `Qwen3.8-27B` (`48` stages) and `Qwen4-35B-A3B` (`100` stages: `100%` flat retention, `97.1%` live across `293` skills, `12/12` long-gap, `14.7 ms` swaps, `0/662` frozen MoE mutations) against coupled single-bank ablations; audited `1.1T` `Amazon-FMR/Ergo` (`1,275` tensors, `256` BF16 selective layers, Layer-1 `1.07e-6` thin-QR undo, `13.86%` S11 cross-talk, live `TP8+EP8+DSpark` boot); ran `2,304` `uid/seccomp` Lean kernel grades (`2×2` `Qwen3.8-27B` vs. `RLM-27B` + turn-budget redraws); executed live 3-family quorums (`0/315` narrowing, `24/24` fail-closed halt); and ran `claude-opus-5-5` fast-loop H2H (`-32.5%` matched prompt spend). | Modal `B200` (`1×`), `L40S`, CPU; Nebius `8×B200` (`14af0422`); DGX Spark (`uid/seccomp` Lean 4); Anthropic CLI H2H (`lane4c-h2h-88-w6`) | `148` compute runs across `7` execution lanes audited in `data/audit_reports/phase4-final-synthesis-report.md` & `phase4-cross-lane-verified-evidence-ledger.md`. |

---

## 2. Multi-Agent Experimental Swarm Design

All empirical stages were orchestrated through a bounded multi-agent experimental swarm combining isolated execution lanes, heterogeneous model-family pairing, strict resource caps, and mandatory cross-family raw-log auditing. Rather than permitting any single agent to write code, execute experiments, and self-certify conclusions, execution and verification were structurally separated across distinct model families over an append-only coordination board and an immutable compressed log store.

```text
+---------------------------------------------------------------------------------------------------+
| 1. COORDINATOR & HUMAN ESCALATION GATE                                                            |
| Decomposes stages into isolated lanes; enforces 2-12h windows, 4-8 slots, $2.25K cap; 80 escalations |
+------------------------------------+-------------------------------------+------------------------+
          assign lanes               |                                     ^ freeze / halt
                                     v                                     |
+------------------------------------+----------+      posts & claims      +------------------------+
| 2. HETEROGENEOUS WORKER POOL                  |<------------------------>| SHARED APPEND-ONLY     |
| - 6-14 agents across 3-5 model families       |                          | COORDINATION BOARD     |
|   (Claude, Gemini, GPT; +Nemotron, Ergo in S2)|                          | - 6,506 posts across   |
| - Isolated git worktrees per execution lane   |      835 run events      |   5 campaign windows   |
+------------------------------------+----------+            ^             +------------------------+
                                     |                       |
                   launch pinned SHA v                       |
+------------------------------------+----------+            |             +------------------------+
| 3. BOUNDED COMPUTE SCHEDULER                  |------------+------------>| IMMUTABLE LOG STORE    |
| - 4-8 max slots (CPU/MPS, HF, Modal B200/L40S,|      stream raw logs     | - 288 .log.gz (9.75MiB)|
|   Nebius 8xB200, DGX Spark)                   |                          |   (69/69 cited + done) |
| - 119.68h parallel compute across 432 runs    |                          | - H2H + JSON receipts  |
+-----------------------------------------------+                          +-----------+------------+
                                                                                       |
                                                                      raw .log.gz + SHA v
+--------------------------------------------------------------------------------------+------------+
| 4. CROSS-FAMILY INDEPENDENT VERIFICATION & LEDGER FREEZE                                          |
| 418 peer-review assignments from distinct model families; preserves null/negative results;         |
| freezes SHA-256 checksummed audit ledgers in data/audit_reports/                                  |
+---------------------------------------------------------------------------------------------------+
```

### 2.1 Protocol Mechanisms

1. **Workspace isolation across parallel lanes.** Each worker operates in an isolated git branch or worktree seeded from a pinned base commit, eliminating concurrent write hazards across multi-lane runs (up to `7` parallel execution lanes in Stage 5).
2. **Heterogeneous model-family pairing.** Each swarm mixes `3`–`5` model families (`Anthropic Claude`, `Google Gemini`, and `OpenAI GPT` across all stages; open-weight `Nemotron` and `Amazon-FMR Ergo` additionally in Stage 2). Mandatory peer-review routing guarantees that an agent from a distinct model family audits every result before promotion.
3. **Bounded compute envelopes and automatic lifecycle broadcasts.** Every stage sets explicit wall-clock limits (`2.0`–`12.0 h`), maximum concurrent GPU/CPU slots (`4`–`8`), and cloud spend caps (`$50`–`$2,000`; `$2,250` aggregate cap). The scheduler automatically posts run launches, completions, and failures (`835` run-lifecycle broadcasts) to the coordination board so state never relies on manual polling.
4. **Fail-closed raw-log auditing (`418` peer reviews).** Auditors verify numeric claims directly against archived `data/run_logs/*.log.gz` outputs and exact commit SHAs. Leakage, truncation mismatches, or buffer aliasing discovered during review trigger immediate lane halts (Section 4).
5. **Structured escalation and SHA-256 ledger freeze (`80` escalations).** Unambiguous experimental forks, quota reallocations, and external provider faults escalate via structured prompts, and each stage terminates with a hard launch freeze and SHA-256 checksummed synthesis reports (`data/audit_reports/`).

### 2.2 Quantitative Swarm Telemetry

| Stage | Window | Agents | Families | Slots | Spend Cap | Model Family Mix | Posts | Reviews | Run Events | Escalations |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **1. Core Mechanics** | `2.0 h` | `6` | `3` | `4` | Local | Claude, Gemini, GPT | `435` | `62` | `124` | `6` |
| **2. Real-Scale 3B/7B** | `3.0 h` | `14` | `5` | `4` | `$50` | Claude, Gemini, GPT, Nemotron, Ergo | `825` | `36` | `74` | `6` |
| **3. 1M Hybrid (`<5 ms`)** | `3.0 h` | `9` | `3` | `4` | `$100` | Claude, Gemini, GPT | `643` | `46` | `96` | `10` |
| **4. Closed-Loop & 24-Stg** | `4.0 h` | `10` | `3` | `6` | `$100` | Claude, Gemini, GPT | `1,350` | `62` | `124` | `16` |
| **5. Large-Scale (7 Lanes)** | `12.0 h` | `10` | `3` | `8` | `$2,000` | Claude, Gemini, GPT | `3,253` | `212` | `417` | `42` |
| **Total / Range** | **`24.0 h`** | **`6–14`** | **`3–5`** | **`4–8`** | **`$2,250`** | **Heterogeneous** | **`6,506`** | **`418`** | **`835`** | **`80`** |

*Across the `24.0 h` aggregate campaign windows, bounded parallel scheduling executed `119.68 h` of compute across `432` runs (`285` completed; Section 3).*

---

## 3. Compute & Hardware Accounting

Every tracked run is indexed in `data/runs_manifest.csv` (`432` rows), and all `288` completed and paper-cited raw logs (`285` `done` + `3` cited diagnostic runs `14af0422`, `80b75160`, `bec02a3a`) are preserved in `data/run_logs/*.log.gz` (`46.71 MiB` uncompressed / `9.75 MiB` gzipped, `0` missing files).

| Hardware / Execution Tier | All Runs (`432`) | All Hours | Completed `done` (`285`) | Done Hours | Paper-Cited Runs (`69`) | Cited Hours | Primary Workload Scope |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **NVIDIA B200 (1×, Modal)** | `113` | `61.05 h` | `68` | `53.96 h` | `20` | `31.04 h` | `Qwen/Qwen3.8-27B` 48-stage dense-hybrid tournament + decoupled KL/routed experts, `Qwen4-35B-A3B` 48/100-stage sparse MoE stress & routed runs, Lean/RLM generation |
| **NVIDIA L40S (48 GB, Modal/HF)** | `98` | `33.86 h` | `53` | `29.28 h` | `24` | `19.63 h` | 1M Lean 4 & SE+CSN retrieval training/CUDA-graph benchmarking, `Qwen2.5-Coder-3B/7B` dual-anchor LoRA, `24`-stage consolidations, closed-loop `W_serve` timers |
| **Cloud Linux CPU (Modal / HF)** | `106` | `11.08 h` | `77` | `8.35 h` | `11` | `1.01 h` | Live 3-family quorum Stratum B + stress sweeps, `LeanReviewBench`, `SkillPoison` Z3 quorum, online min-cut repair on `2,591`-module Lean DAG, Mathlib 4 & `arXiv:2407.14091` Lake builds, Exp A controls |
| **DGX Spark / Remote Linux Host (SSH)** | `13` | `4.96 h` | `12` | `4.96 h` | `5` | `2.20 h` | Hardened `uid/seccomp` Lean v4.36.0 proof grading (`2,304` `2×2` verdicts + `576`-task redraw replicates + `2×2` turn-budget draws) |
| **Local macOS / Apple Silicon** | `77` | `4.24 h` | `68` | `4.01 h` | `6` | `0.45 h` | Unit tests, `106`-task live Claude Haiku Ed25519-signed execution (`5e7b8c4c`), TCO model (`0c4aecd1`), `claude-opus-5-5` fast-loop H2H orchestration (`lane4c-h2h-88-w6` + `data/frontier_h2h/`) |
| **NVIDIA A100-80GB (Modal)** | `7` | `2.00 h` | `4` | `1.90 h` | `2` | `1.81 h` | `Qwen2.5-Coder-14B` paired Python+Lean consolidation (`d0a227a4`) and `7B` mixed practice curriculum (`d3bf9417`) |
| **8× NVIDIA B200 (Nebius)** | `13` | `1.87 h` | `2` | `0.35 h` | `1` | `0.37 h` | `1.1T` `Amazon-FMR/Ergo` 65-shard checkpoint audit (`1,275` tensors), Layer-1 BF16 continual AdamW + thin-QR rollback, live `TP8+EP8+DSpark` vLLM + stripped GigaLean FTS serving (`14af0422`) |
| **NVIDIA A10G (24 GB, HF)** | `5` | `0.62 h` | `1` | `0.14 h` | `0` | `0.00 h` | Early retrieval/LoRA preflights (superseded by L40S for FP16 throughput and VRAM headroom) |
| **Total Project Compute** | **`432`** | **`119.68 h`** | **`285`** | **`102.94 h`** | **`69`** (`+1` API H2H) | **`56.53 h`** | Full codebase, experiment suites, manifests, and `288` compressed logs archived |

> **Local API H2H Execution Ledger (`lane4c-h2h-88-w6` @ `26222e6`):** The `claude-opus-5-5` fast-loop head-to-head ran via the local CLI harness (`264/264` logical rows across `80` unique prompts + `8` declared repeats; `$20.504` billed ledger + `$0.144671` auxiliary Haiku). Its complete signed run outputs are preserved under `data/frontier_h2h/lane4c-h2h-88-w6/`.

---

## 4. Audit Checks & Documented Failure Modes

The archived audit reports in `data/audit_reports/` preserve both verified gains and every bug, confound, or negative boundary surfaced during development:

1. **Leakage, Determinism & Measurement Fixes Caught Pre-Publication:**
   - **Sub-call trajectory overlap (`3d55114f`):** Early pre-launch audits caught Hop-1 (`43/126`) and Hop-2 (`75/126`) intermediate sub-call collisions in closed-loop tasks; launches were halted immediately and patched to enforce `0/N` exact trajectory disjointness.
   - **Retrieval phrasing-mask & BM25 buffer aliasing (`c841b97c`, `eb84a45b`):** Reviewers excluded an artifact-bearing `valid_R@8` phrasing-mask metric (`96/200`) and caught in-place reuse of `score_buf` in `score_all_gpu` prior to final 5-seed confirmation.
   - **Shared-RNG confound & GSM8K truncation parity (`4a769796`, `4f8c7e69`, `3515ee54`):** Decoupled per-task RNG seeds in Experiment A, aligned GSM8K generation caps (`384` tokens at 3B–14B; `@512` HF vs `@2048` vLLM bounds explicitly reported at 27.8B via `5809b68d`), and exonerated `bfloat16` `W_serve` merging via dual-path Seed-256 verification (`fed80bfb`: `Δ = 0.0000` on GSM8K and MBPP vs `fp32`-bank checkpoints).
   - **Sparse-MoE ckpt-eval shim removal (`eb1383da`) & Option-(b) carrier provenance (`fad13445`):** Removed an early evaluation shim that no-oped `materialize_w_serve`/`restore_base`, verified CUDA-synced swap parity (`argmax_agree >= 0.9885`), and enforced append-only `historical_skill_carriers` tracking across retractions.

2. **Explicitly Documented Negative, Null & Boundary Findings (Preserved in Paper & Ledger):**
   - **SE+CSN 1M text-retrieval ceiling (`0.5270`, `c841b97c`):** Even a `355M` offline `roberta-large` cross-encoder (`72.9 ms`) plateaus at `0.5130` blended because `92.71%` (`94.48%` lexical slice) of non-target top-128 candidates are valid alternate duplicate StackExchange titles.
   - **Unmerged adapter penalty (`0.9255×–0.9332×`):** Serving `fp32` unmerged adapters is slower than frozen serving; merging `bfloat16` `W_serve` (`1.3512×` E2E at 3B; `1.408×–1.624×` dense at 27.8B) is required.
   - **`24`-stage `fold6` & `cap768` (`4ef5dd8f`), plus Suite v2 `replay 4→8` (`10ff947c`) & `7B` Py+Lean (`d3bf9417`):** Periodic fold-in drops `G_ret` (`-0.104`), `cap768` degrades retention (`0.820`), `replay 4→8` misses `BWT >= -0.02` (`-0.0492`), and `7B` practice stops at `4/12` held.
   - **Coupled single-bank ablations at `27.8B`, `35B-A3B`, and `1.1T` (`943c1a53`, `8e41f9d7`, `41c91da1`, `14af0422`):** Un-decoupled single-bank training drops GSM8K `-23.3 to -29.3 pp` at 27.8B, decays to `0.0125` terminal retention after `43` replay-free stages on `35B-A3B` (`0/24` long-gap compositions), triggers a Stage-12 crowding dip in `8/8` runs, and exhibits `13.86%` sequential Layer-1 cross-talk at `1.1T`—motivating decoupled general-anchor KL (`G_ret=1.0056`), uncrowded collateral re-admission (`0.6667 → 1.0000`), and prompt-routed `r=16` stage experts (`1.0000` flat S1–100, `0.0` bleed).
   - **27.8B Routed swap latency & dict leak (`943c1a53`):** Per-query full-base dense swaps (`3.98 s`/swap across `54 GB` weights) slow single-query unbatched switches (`0.532×` vs `14.71 ms` selective MoE swaps on `35B-A3B`), and index-before-eviction left `4` unreachable dicts in 27.8B host RAM (`52` vs `48` stored, fixed cleanly in `8e41f9d7`).
   - **1.1T unexecuted boundaries (`14af0422`) & single-seed large-scale routed/decoupled arms:** Layer-1 Ergo validated selective freezing (`256/1,275`), swaps, rollback, and live `TP8+EP8+DSpark` serving (`301–447 tok/s`), leaving full 64-layer end-to-end task backpropagation and `DSpark` draft acceptance unmeasured.
   - **Live quorum availability cliff (`ab7d36c9`, `579f8dc2`, `dc752fe0`, `bd7d6980`), Lean REPL `+env` redraw noise (`83c2a3d0`, `461cd1d7`, `f47f33d6`), and Opus H2H fallback cost (`lane4c-h2h-88-w6`):** Strict 3-family unanimity admits `0/315` flaws yet drops benign utility to `28/100` (`71/100` majority; `24/24` fail-closed halt under Kimi HTTP 400); Lean `+env` shifts (`+4`/`-3`) fall inside plain redraw variance (`+4`/`-8`), while announced-16 vs neutral-2 replicates early `pass-by-turn-7` (`p=0.0225`/`0.0215` task, `0.0625`/`0.0547` paper); and Opus `vbm_reuse` saves `-32.5%` matched prompt spend overall (`25 → 3` calls when both dependencies are served) while reversing when missing dependencies force fallback (`30` calls).

---

## 5. Experiment Suite Construction (Suites `01`–`09`)

All source suites under `experiments/` build atop the core library `vbm/`:

| Suite / Module | Primary Experiment(s) | Core Entrypoint(s) | Models / Verifiers / Datasets | Reproduction Notes |
| :--- | :--- | :--- | :--- | :--- |
| **`vbm/` & `scripts/`** | Core VBM store, T0–T5 trust ladder, SHA-256 addressing, SQLite + NetworkX DAG, sleep compactor, retriever, decoupled general-anchor KL, hybrid slow-loop, retention panel | `tests/test_vbm.py`, `scripts/run_baseline.py` | Z3 SMT solver, Lean 4 / Python AST checks, Ed25519 receipts, synthetic 1M cluster store | Runs 100% offline on local CPU (`< 5 s` unit suite). |
| **`experiments/01_core_stream_and_economics/`** | Unamended stream collapse (`150`-seed Exp A), equal-step accounting, calibrated VBM vs. LoRA TCO (`$0.0687/q`, `6.4`-domain break-even, `1–1,000` domain curve) | `scripts/run_baseline.py` (with `vbm/experiments.py`) | Paired query-hash truth-scored stream (`4a769796`, `4f8c7e69`), TCO model (`0c4aecd1`) | Runs locally on CPU. |
| **`experiments/02_1m_retrieval/`** | 1M Lean 4 (`PaperLib`) 5-seed retrieval (`eb84a45b`, `0140517b`) & 1M SE+CSN progression (`901ce184`, `c841b97c`) | `paperlib_5seed_confirm.py`, `se_csn_1m_hybrid.py`, `se_csn_1m_ce_distill.py` | `1,000,000`-item Lean 4 (`5 × 1,000` test + `500` OOD) & SE+CSN 1M; `bge-base-en-v1.5` MRL-384, CUDA graph encoder, GPU BM25 RRF | Requires CUDA GPU (`L40S`) + HF Datasets to retrain; raw logs archived in `data/run_logs/`. |
| **`experiments/03_closed_loop_and_rollback/`** | Closed-loop fast↔slow execution, `W_serve` (`bf16`) vs `fp32` timing (`c880b2cf`, `4f6400d2`, `644ce9c8`), `3/3` never-admitted `un_merge()` controls (`d07f90d9`, `f8dab127`, `8cbee5bf`) | `closed_loop_timed_wserve.py`, `closed_loop_never_admit_counterfactual.py`, `aggregate_seeds.py` | `Qwen2.5-Coder-3B-Instruct`, WASI MBPP sandbox (`wasmtime`), Ed25519 receipts | Requires `L40S` + `wasmtime` to retrain; seed aggregation runs on CPU. |
| **`experiments/04_slow_loop_consolidation/`** | 12/24-stage `Qwen2.5-Coder-3B/7B` LoRA (`3515ee54`..`4ef5dd8f`), 2D `Z_32^2` Suite v2 (`b433d4bf`, `10ff947c`), mixed Python WASI + Lean 4 (`3B/7B/14B`) | `coder_lora_12_and_24_stage.py`, `math_suite_v2_3b.py`, `lane3_mixed_curriculum.py` | `Qwen2.5-Coder-{3B,7B,14B}-Instruct`, GSM8K/MMLU/MBPP retention panels | `3B/7B` on `L40S`; `14B` on `A100-80GB`. |
| **`experiments/05_live_api_and_lean_builds/`** | `106`-task live Claude Haiku stream (`5e7b8c4c`), `140`-module Mathlib 4 & `arXiv:2407.14091` Lake rebuilds (`39236238`, `444dc2b9`), plus **`frontier_h2h/`** `claude-opus-5-5` fast-loop H2H (`lane4c-h2h-88-w6` @ `26222e6`) | `live_multitier.py`, `lean_mathlib_t0.py`, `formal_papers_t0.py`, `frontier_h2h/run_h2h.py` | Anthropic Claude Haiku/Opus 5.5, Lean 4 `lake` toolchain, Ed25519 receipts, offline H2H dataset in `data/frontier_h2h/` | Live dry-run & H2H unit tests run locally offline. |
| **`experiments/06_safety_and_self_healing/`** | `LeanReviewBench`, `SkillPoison` Z3 quorum (`255c9afc`, `6a92c972`), online min-cut repair (`53664518`, `cc9d4d94`), live 3-family quorums & balanced Lean stress slice (`ab7d36c9`, `579f8dc2`, `dc752fe0`, `bd7d6980`), PaperLib import closure & retraction guards | `leanreview_defense.py`, `skillpoison_defense.py`, `online_mincut_retraction.py`, `phase4_stratum_b_*`, `phase4_balanced_lean_quorum.py`, `phase4_paperlib_*` | Bundled `data/real_dags.json.gz`, Z3 SMT, live 3-family reviewer API packets (`stratum_b_lean_packet/`, `stratum_b_python_packet/`) | Z3/DAG/quorum logic runs on CPU; live voting uses reviewer API keys. |
| **`experiments/07_phase4/` & `07_phase4_gigalean/`** | Lean curriculum calibration (`stratum_b_lean_balanced_stress.py`, `stage0_lean_curriculum.py`) and unified Python API dependency suite (`stage0_python_suite.py`) shared across large-scale lanes | `stage0_lean_curriculum.py`, `stratum_b_lean_balanced_stress.py`, `stage0_python_suite.py` | Lean v4.36.0 theorem roster (`stage0_lean_paper_roster.json`), executable Python dependency suite | Shared suite definitions and pre-verification harnesses. |
| **`experiments/07_phase4_lane1a_dense_tournament/`** | `Qwen/Qwen3.8-27B` 48-stage `n=3` 6-arm tournament (`3706e658`..`5809b68d`) plus VBM Dense (`decoupled_kl`) & VBM Routed (`r=16`) (`943c1a53` @ `5818c8b`) | `tournament_engine.py`, `run_modal_tournament.py`, `aggregate_lane1a.py` | `Qwen/Qwen3.8-27B` (`fla 0.6.1` / `torch_ref`), `panel_sha256 f2a2037a...`, GSM8K/MMLU/MBPP retention panels | Designed for `1×B200` Modal GPU; raw logs preserved in `data/run_logs/`. |
| **`experiments/07_phase4_lane1b_isolation/`** | Hardened `uid/seccomp` Lean v4.36.0 REPL isolation (`a953c899`), `2×2` Qwen vs RLM kernel verdicts (`b5f9dfef`), redraw floors (`83c2a3d0`, `461cd1d7`), and symmetric `2×2` turn-budget draws (`f47f33d6`) | `sandboxed_repl.py`, `seccomp_netdeny.py`, `lane1b_cpu_e2e.py`, `run_lane1b_spark_grading.py`, `run_lane1b_spark_probes.py` | Lean v4.36.0 (`spark_grading_inputs/`), `Qwen3.8-27B`, `RLM-27B`, stripped GigaLean FTS | Graded inputs & receipts bundled in repo + `data/run_logs/`. |
| **`experiments/08_phase4_lane2_stress100/`** | `Qwen4-35B-A3B` 100-stage (`s100`, `8.333×`-turnover) stress runs (`7997a49c`..`c44d933f`), uncrowded S12 collateral isolation (`41c91da1` @ `37ed860`, saved as `stress100_driver_uncrowded_s12.py`), and VBM Routed Experts (`8e41f9d7` @ `4ad4fe9`) | `stress100_driver.py`, `stress100_driver_uncrowded_s12.py`, `run_modal_stress100_qwen4.py`, `aggregate_stress100.py` | `Qwen/Qwen4-35B-A3B` (`stream_sha256 f8691f5c...`), `s100` `skills.jsonl` / `compositions.jsonl` / `retractions.jsonl` / `holdout.jsonl` | Runs on `1×B200`; `tests/test_lane2_stress100_driver.py` verifies driver logic offline. |
| **`experiments/08_phase4_lane3_ergo_1t/`** | `1.1T` `Amazon-FMR/Ergo` hardware bring-up on Nebius `8×B200` (`14af0422` @ `b519013`): 65-shard `1,275`-tensor audit, Layer-1 BF16 continual updates & thin-QR rollback, `262K` log-KL kernel, live `TP8+EP8+DSpark` vLLM + stripped GigaLean FTS | `run_nebius_ergo_single_session.py`, `nebius_ergo_bringup.py`, `nebius_ergo_slowloop_session.py`, `ergo_selective_bf16_ops.py` | `Amazon-FMR/Ergo` (`626 GB` MXFP4 checkpoint, `DSpark` draft), `8×B200` Nebius node | Unit/op checks run via `tests/test_ergo_lane3_ops.py`. |
| **`experiments/09_phase4_lane2a_qwen4_48stage/`** | `Qwen4-35B-A3B` 48-stage MoE layer targeting (`S1`/`S2`/`S3`), rank cap `384` vs `192` (`410e12ff`), `4`-arm S2 comparison (`61f80e73`), `Frozen+RAG` (`16fc39d3`), and Seed-137 S2 replay pairing (`07ffa37f`, `d08b50e6`) | `run_lane2a_arm.py`, `arm_targets.py`, `mtp_draft_sync.py` | `Qwen/Qwen4-35B-A3B`, `s48` suite under `stage0_suite/s48/` | Runs on `1×B200`; suite definitions included verbatim. |

---

## 6. Offline Verification & Reproducibility Checklist

Anyone cloning this repository can verify the core system, regenerate all six data figures (`fig2`–`fig7`) directly from `./data/run_logs/*.log.gz`, and rebuild both the 30-page main paper PDF (`paper.pdf`) and the 10-page supplementary PDF (`supplementary.pdf`) completely offline:

```bash
# 1. Install package and test/figure dependencies (Python >= 3.11)
pip install -e ".[dev]"   # ensures pytest, numpy, scipy, matplotlib, networkx, z3-solver

# 2. Run the one-command reviewer bundle check (imports, pytest, manifest, logs, UUIDs, PDFs)
python3 scripts/verify_reviewer_bundle.py

# 3. Run the core offline test suite directly (SQLite store, DAG retraction, cache, T0-T3 verifiers)
python3 -m pytest -q tests/test_vbm.py

# 4. Regenerate all data figures (fig2..fig7 PDF + SVG) directly from ./data/run_logs/*.log.gz
VBM_LOG_DIR="$PWD/data/run_logs" python3 figs/make_vbm_figures.py
VBM_LOG_DIR="$PWD/data/run_logs" python3 figs/make_phase4_vbm_v2_figures.py

# 5. Rebuild TikZ Figure 1, the 30-page main paper PDF, and the 10-page supplementary PDF cleanly
(cd figs && pdflatex -interaction=nonstopmode -halt-on-error fig1_vbm_overview.tex)
for pass in 1 2 3; do pdflatex -interaction=nonstopmode -halt-on-error paper.tex > /dev/null; done
for pass in 1 2 3; do pdflatex -interaction=nonstopmode -halt-on-error supplementary.tex > /dev/null; done

# 6. Inspect tracked manifests, experiment index, run logs, & audit reports
head -n 20 data/runs_manifest.csv          # All 432 tracked compute runs
head -n 40 data/experiments_tree.txt       # All 333 experiment configurations
ls data/run_logs/*.log.gz | wc -l          # 288 compressed raw logs (69/69 cited + all 285 done)
ls -lh data/audit_reports/ data/frontier_h2h/ data/quorum_and_receipts/
```

---

## 7. Repository Artifact Map

```text
.
├── README.md                          # Project overview, comparison tables, killer apps & quickstart
├── REVIEWER_GUIDE.md                  # Reviewer verification map, checklists & disclosure index
├── SUPPLEMENTARY.md                   # Markdown supplementary guide: swarm design, compute & reproduction
├── supplementary.pdf / .tex           # Typeset 10-page PDF supplementary material (with TikZ Fig. S1)
├── LICENSE                            # MIT License
├── pyproject.toml                     # Python packaging configuration
├── paper.pdf / paper.tex              # 30-page VBM manuscript + Appendix A audit ledger (Tables 14-16)
├── arxiv_vbm_submission.tar.gz        # Standalone verified arXiv TeX + vector PDF source archive
├── vbm/                               # Core VBM Python library (store, DAG, T0-T4, general_anchor, hybrid_slow_loop)
├── experiments/01..09/                # All experiment suites across foundational & large-scale lanes
├── scripts/                           # verify_reviewer_bundle.py, local baseline runner & smoke scripts
├── tests/                             # Offline unit & driver test suites
├── figs/                              # Active manuscript vector figures (fig1..fig7) & generation scripts
├── results/
│   ├── RESULTS_INDEX.md               # Complete Claim -> Commit -> Full Run UUID provenance index
│   └── verified_metrics.json          # Machine-readable verified metrics ledger
└── data/
    ├── runs_manifest.csv              # Metadata, status, commit, hardware tier & timing for all 432 runs
    ├── experiments_tree.txt           # Complete 333-configuration experiment index
    ├── run_logs/*.log.gz              # All 288 completed & paper-cited raw run logs (9.75 MiB gzipped)
    ├── audit_reports/                 # Archived experimental audit reports & evidence ledgers
    ├── frontier_h2h/                  # Complete signed claude-opus-5-5 fast-loop H2H dataset (lane4c-h2h-88-w6)
    └── quorum_and_receipts/           # Preserved quorum & large-scale verification JSON receipts
```
