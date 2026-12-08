# CLM Manuscript Inventory & Cross-Swarm Data Distillation

**Snapshot timestamp:** 2026-12-06 20:50 EST (covering all completed runs from the Baseline, Phase 1, Phase 2, Phase 3 Lane A, and Phase 3B+C swarms; two final-window Slot C runs `f8dab127` and `8cbee5bf` remain in progress at writing).  
**Provenance standard:** Every metric below was cross-checked directly against raw run logs and verified swarm ledgers, with explicit scopes, statistical intervals, truncation/payload caveats, and full run IDs.

---

## 1. Latest CLM Paper Draft Inventory & Current Claims

| Manuscript Version | Location | Date / Revision | Status & Coverage |
| :--- | :--- | :--- | :--- |
| **Latest Compiled CLM Draft (20 pp.)** | <file path="artifacts/clm-phase2-paper/paper.tex" />, <file path="artifacts/clm-phase2-paper/paper.pdf" /> (figs <file path="artifacts/clm-phase2-paper/fig_phase2_pretrained_slowloop.pdf" />, <file path="artifacts/clm-phase2-paper/fig_phase2_retrieval_frontier.pdf" />) | Dec 6, 16:57 EST *(uncommitted in Git)* | **Complete Phase 2 manuscript (Sections 1–8).** Incorporates Phase 1 + full Phase 2 real-scale validation (`phase2_final_summary.md` <file path="artifacts/phase2_final_summary.md" />), including post-bell 9/9 `3515ee54` 3B Coder LoRA results and the `spectrum - dual` null contrast. **Contains zero Phase 3 Lane A or Phase 3B+C results.** |
| **Git Branch `paper/clm-phase2`** | Branch `paper/clm-phase2` (`7ac9bcf`) | Dec 6, 13:41 EST | Slightly earlier Phase 2 snapshot; predates post-bell `3515ee54` `scope_spec` table row, paired `spectrum - dual` prose, and final 3B truncation/CI-lo disclosures in <file path="artifacts/clm-phase2-paper/paper.tex" />. |
| **Repo `main` / `paper/clm-swarm-final` (16 pp.)** | <file path="paper.tex" />, <file path="paper.pdf" />, <file path="artifacts/clm-swarm-results/paper.pdf" /> (`04bba2a`) | Dec 6, 02:21 EST | **Older Phase 1 manuscript (Sections 1–6 only).** No Phase 2 or Phase 3 data. |
| **Companion Manuscript (Separate)** | <file path="artifacts/gigalean-overleaf/gigalean_paper.pdf" /> | Dec 6, 19:11 EST | Separate GigaLean companion paper; not a CLM draft. |

### Summary of the Latest Draft (`artifacts/clm-phase2-paper/paper.tex`)
- **Sections 1–3 (Positioning & Architecture):** Formalizes Amended CLM around a 6-tier verification lattice ($\text{T0}$ Lean 4 to $\text{T5}$ unverified note, monotonic $\text{eff\_tier}(b)$), SHA-256 content addressing, and four mandatory amendments: **(A1)** periodic sleep compaction, **(A2)** applicability screening, **(A3)** pre-consolidation quarantine delay $W_{\text{inc}}$, and **(A4)** HERD dual-anchor LoRA distillation over scope-isolated inlined rollouts with $\text{T0}$–$\text{T2}$ memo caching and leaf routing.
- **Section 4 (Analytical Theory):** Proves three scaling bounds: **Proposition 1** (superlinear $\text{eff\_tier}$ dilution $1-(1-p_{\text{emp}})^R$), **Proposition 2** (geometric quarantine poisoning bound $P_{\text{poison}}(W_{\text{inc}}) \le \frac{p_{\text{bad}}\text{FNR}_g}{\lambda}(1-\lambda)^{W_{\text{inc}}}$), and **Proposition 3** (high-$Q$ TCO reversal threshold $Q_{\text{rev}}$ and critical-path speedup boundary).
- **Sections 5–6 (Phase 1 Prototype & Swarm Validation):** Establishes that the unamended baseline (`d88ccd9f`) fails at scale ($N^*=1{,}647$ bloat threshold against the 58.5% RLM-27B literature reference; `15.8%` analytic unquarantined poisoning; $-\$160/\text{skill}$ TCO reversal at $Q=10{,}000$; $\text{BWT}=-0.938$ sequential collapse) and presents Phase 1 swarm validations (150-seed Exp A accounting fixes, 1M synthetic LILO retrieval, Lean v4.36 core static rewire-union certification, SkillPoison Z3/quorum bounds, 24-task Haiku pilot, and 2–4L transformer slow-loop LoRA).
- **Section 7 (Phase 2 Real-Scale Validation) & Section 8 (Limitations):**
  - Reports slow-loop consolidation clearing point targets on pretrained `Qwen2.5` 3B–7B weights (`4d28d204`, `5eb15a04`, `3515ee54`, `bf58dd84`), 106-task signed-receipt live Claude Haiku execution (`5e7b8c4c`), and real 140-module Mathlib 4 (`39236238`) / `arXiv:2407.14091` (`444dc2b9`) Lake rebuilds.
  - Explicitly leaves **four Phase 2 bottlenecks open** in Section 8: (1) 1M real-corpus retrieval misses $0.90$ at $<5\,\text{ms}$ (`0.299` SE+CSN, `0.603` Exact / `0.536` HNSW `PaperLib`, $6.88\text{--}8.42\,\text{ms}$ query encode alone); (2) static rewire pre-certification fails on held-out Lean-core hubs ($96.53\%$ blast, `eaa2facc`); (3) slow-loop consolidation saturates cumulative rank caps beyond 12 stages (`128`/`192`) and leaves open-ended coding/Lean and 14B scale open; (4) semantic alignment (`LeanReviewBench` / `SkillPoison`) and sequential latency walls persist.

### Minor Errata Spotted in Phase 2 Draft vs. Raw Logs
1. **Abstract $G_{\text{ret}}$ range:** Cites `0.95--1.01` across 3B and 7B Coder runs, which omits `3515ee54` 3B `scope_spec` mean `0.9365 [0.8968, 0.9761]`.
2. **Table 6 (`tab:p2_laneb`) omission:** Lists 3/4 arms of `85ad9cbc`, omitting `slow_unmasked_dual_anchor` (`S_held=0.7698`, `worst_pair=0.2857 < 0.35`, `G_ret=0.9763`), which appears in <file path="artifacts/phase2_final_summary.md" />.
3. **`5eb15a04` (`n=2` 7B) CI-lo margin:** `s42` `spectrum` 10k `G_ret` CI-lo sits at `0.9194` (marginally below `0.92`, raw clip `0.9178`), while `s137` clears at `0.9748`.
4. **Phase 1 `236b3daf` 300k claim:** `0.9075` has 95% CI `[0.8613, 0.9537]`, crossing `0.90` (noted in <file path="artifacts/clm-swarm-results/verified_ledger.md" />).
5. **Phase 1 Lean T0 tamper check (`84d09d6a` vs `c7810147`):** The `2/2` tampered-build rejection comes from `c7810147` (`wrong_proof` and `sorry_proof`), whereas `84d09d6a` rejected 1 stale-proof control.

---

## 2. Master Cross-Swarm Scorecard

| CLM Axis | Phase 1 Status (Paper §§5–6) | Phase 2 Status (Current Draft §7) | Phase 3 Lane A & 3B+C Status (Post-Paper) | Anchor Run IDs |
| :--- | :--- | :--- | :--- | :--- |
| **1M Signature-Free Neural Retrieval (`<5 ms` E2E)** | Synthetic LILO `0.885` (`0.13 ms`), 1M active IVF `0.920` (`4.03 ms` p95) | **NOT MET** on real text: `0.299 @ 3.02 ms` pre-embed SE+CSN; `0.536 @ 4.04 ms` HNSW PaperLib; `6.88–8.42 ms` encode alone | **PaperLib 1M CLEARED (`5-seed`):** **`0.9110 [0.8958, 0.9262]` @ `3.439 ms` E2E p95** (`4,999/5,000 <= 5 ms`). **SE+CSN:** jumped to **`0.5270 @ 2.071 ms`**, capped by title ambiguity (`92.7%` SE bg) | <run id="eb84a45b-dc11-46ea-a1f0-3d97d895c951" /> <run id="0140517b-c50b-4732-85a8-cab6bd1f7edf" /> <run id="901ce184-68fa-47b4-a5a6-767094650c51" /> <run id="c841b97c-4d66-4ab3-9367-2ea37b989269" /> |
| **Slow-Loop LoRA Consolidation (12 stages, 3B–7B)** | 3–4L toy transformers (`S_held 0.487–0.661`, `BWT +0.12–+0.23`) | **CLEARED** on 1D Coder DSL (`n=3` 3B `3515ee54`, `n=2` 7B `5eb15a04`); `spectrum - dual` null; `bf58dd84` $Z_{32}^2$ `n=1` | **Suite v2 `n=3` (`b433d4bf`):** `S_held/G_ret` pass, **`BWT -0.0284` FAILS**. **Replay 4→8 (`10ff947c`):** **FALSIFIED** (power requires `~45` seeds for $\delta=0.03$) | <run id="3515ee54-5664-4d25-96c3-8fa6f49084d6" /> <run id="b433d4bf-e10f-4200-ae29-283c931c897d" /> <run id="10ff947c-3fbe-44d0-a9d4-1f2fced7ad4b" /> |
| **24-Stage Long-Horizon Consolidation** | Untested | Untested (flagged open in §8) | **No per-seed `G_ret` CI-lo passes (`0/10`)**; **`dual/cap192` clears `t(2)` `G_ret` (`0.9415`)**; `fold6` hurts `G_ret` (`-0.104` / `-0.080`); `dual vs SPECTRUM` null; lossless `cap768` FAILS (`0.820`) | <run id="533a7abe-9d2c-4e99-a233-53d0c324e9b3" /> <run id="27a82940-8c1b-433e-8ab8-48c120b4d3d4" /> <run id="3f6d645e-3e51-407b-a814-516225e0027f" /> <run id="3318c326-1ed4-44f5-b121-ae0581f3671f" /> <run id="4ef5dd8f-a7bb-43d9-954f-b1b7a866ef31" /> |
| **Mixed Python + Lean Consolidation (3B–14B)** | Untested | Untested (flagged open in §8) | **v1 (3B/7B/14B):** `S_held` FAILS (`0/12, 1/12, 2/12`, Lean `0/6`); `SPECTRUM` `G_ret` edge vanishes at 14B. **v2 7B A100:** `4/12` (1st held Lean proof accepted!), misses `>=5/12` gate; `SPECTRUM` CI cut at 64 KiB | <run id="ae99dca9-7bda-4d72-ad22-9fa32502daba" /> <run id="d9a17b14-2b7b-42c2-8c53-5f67e4726a84" /> <run id="d0a227a4-1de2-4502-8a32-71a0b6644d79" /> <run id="d3bf9417-15a3-43f8-82ea-a8054e486eb9" /> |
| **Closed-Loop Fast↔Slow CLM & Serving Speedup** | Open-loop only | Untested | **Safety + Efficiency PASS (`n=3`):** calls **`-84.66%`**, `direct_exec_acc 0.7116`, `G_ret 0.9949` narrow pass, `3,378/3,378` receipts. **`ckpt` speedup FAILS (`0.933×`)**; **materialized `W_serve` E2E PASS (`1.3512× [1.2934, 1.4089]`)**. Retraction `s42` = **TRANSFER (`20/21`)** (`s137`/`s256` live) | <run id="3d55114f-9cdf-4772-9d8f-e91c1bc2b7ea" /> <run id="a051c974-6a27-4162-b521-14cc1f4cc2f5" /> <run id="b00d2c5f-97ac-44e0-864b-2d451cb48025" /> <run id="c880b2cf-6703-4736-aa47-6bfb618461c7" /> <run id="4f6400d2-409f-46c2-b93f-3eb52995cc99" /> <run id="644ce9c8-e1a7-4a20-a27f-e09a7527705c" /> <run id="d07f90d9-5195-48e5-88e3-57b925a36c6d" /> |
| **Dependency Retraction & Online Repair** | Lean-core known-hub pre-cert `0.270%` | Mathlib 4 `4/4` Lake + `arXiv:2407.14091`; **static held-out fails (`96.53%`, `eaa2facc`)** | **VERIFIED:** Online min-cut hits structural floor (**`0.084%` mean / `0.224%` mean-worst**, `-65.03 pp`); `r=5` crushes `p_fail=0.10` tail; 24-mod Lean `.olean` rebuilds **`10→4 (-60%)`**. Boundary: fails if `p_unsolv>0` | <run id="53664518-8102-438c-96d8-3b6d885036fd" /> <run id="cc9d4d94-6353-41b6-9183-03592902cc60" /> <run id="837616e4-4405-46ed-b184-52794763b948" /> |
| **Adversarial Defense (`LeanReviewBench` & `SkillPoison`)** | Synthetic Z3 `0/40k`; `k=8` spec-free quorum `0.17%` | Untested on real LeanReviewBench / 13-family SkillPoison | **VERIFIED (`k>=12`):** Local T0/T2 leaks `100%`; CGF `23.1%`/`100%`; open-contract Lean `↔` (`16/16`) + Z3 (`13/13`) + 2-family quorum + $W_{\text{inc}}$ gives **`0.000%–0.015%`** leak uncompromised & **`0.016%`/`0.052%`** under 1-fam compromise (fail-closed `0%` liveness) | <run id="255c9afc-5c2c-4247-b630-2f0aa65e09c0" /> <run id="6a92c972-e3b2-4575-b378-58252e24ef44" /> |
| **Live Execution, Exp A Hygiene & Determinism** | 24-task Haiku (`34e73d6d`); 150-seed Exp A (`6acd9608`) | 106-task Haiku (`5e7b8c4c`, `42` vs `106` calls); `150c851b` (`0.59/0.71/0.34`) | **3 P1 Hygiene Screens CLOSED:** RNG-decoupled Exp A (`0.611/0.720/0.351`), Stage 0/1 bit-determinism (`d804d9ab`), GSM8K parser audit (`137/30/137`, `229` unclipped rows) | <run id="4a769796-f0ba-427e-8aca-cfa99cb3cfd4" /> <run id="4f8c7e69-f882-4c0d-9dea-cf61f64b6dd9" /> <run id="d804d9ab-7bfe-4391-82e8-72327981d6fc" /> <run id="8ce2ed86-4ff9-47b6-a13f-854fdfa2be26" /> |

---

## 3. Axis-by-Axis Verified Data Distillation

### Axis 1: 1M Signature-Free Neural Retrieval (`<5 ms` E2E)

#### 3.1.1 Phase 1 & Phase 2 Baseline Wall
- **Phase 1 synthetic (`236b3daf`, `1d47db02`):** Stripping `topic_{cid}` from generated queries dropped raw 1M Recall@8 from `0.9225` to `0.6875` (`0.4725` with noisy BM25); prototype denoising with family IDs recovered `0.8950 [0.8673, 0.9227]` at 100k, `0.9075 [0.8613, 0.9537]` at 300k, and `0.8850 [0.8394, 0.9306]` at 1M (`0.123–0.133 ms`). Separately, 1M active pure-ANN clusters achieved `0.9200` on CPU IVF (`4.03 ms` p95) and `0.9950` on MPS FP16 (`4.54 ms` mean). <run id="236b3daf-69e5-479d-805e-40a4ee6815bf" /> <run id="1d47db02-bd1f-474e-8747-90f67de5e07a" />
- **Phase 2 real-corpus wall (`f3b24643`, `be9b289e`, `503e7732`):**
  - On 1M StackExchange+CodeSearchNet (`f3b24643`, `e5-small-v2 + PC=8`), pre-embedded Exact `M=64 + MLP` reached only **`0.2990 [0.2624, 0.3356]` @ `3.02 ms`** (`TinyBERT-L-2` FT blend `0.3210 @ 11.32 ms`, `pool@128 = 0.5430`), while batch-1 query encoding alone took **`6.879 ms` GPU / `14.845 ms` CPU p95**.
  - On 1M Lean 4 `PaperLib` (`be9b289e`, partial timeout), frozen `bge-small` reached `0.6030` Exact (`pool@64 = 0.6710`) and `0.5360 @ 4.039 ms` HNSW, with `7.267 ms` GPU query encode alone.
  - On generated CLM text (`503e7732`), `0.6920 @ 3.465 ms` was disqualified as an unbiased headline due to a `48%` `[0]`/`[1]` phrasing-mask confound (`96/200` per seed). <run id="f3b24643-0687-4b34-85a1-4d535f72723c" /> <run id="be9b289e-da7c-47a7-9415-75666b73dd40" /> <run id="503e7732-c875-470b-b5b9-8176b7e1ff3d" />

#### 3.1.2 Phase 3 Lane A: PaperLib 1M Clears `>0.90 @ <5 ms` E2E (5-Seed Confirmed)
Domain fine-tuning, `C2` 800-char declaration headers (`0.956%` clipped vs `24.66%` at 240 chars), CUDA-graph query encoding (`~0.56–0.88 ms`), and GPU BM25 RRF fusion broke both the recall and encoding-latency walls:

1. **Single-seed canonical `seed=42` frontier:**
   - **Fastest dense stack (`288032cb`):** Fine-tuned `bge-small` (`V0`, 500k MNR) hits `R@8 = 0.895 [0.860, 0.930]` (`R@128 = 0.955`) at **`1.998 ms` E2E p95** (`2.042 ms` p99, `1,000/1,000` parity; OOD `jsonl@8` drops `0.418 → 0.366`). <run id="288032cb-1f6f-4d94-82b2-b91179c13325" />
   - **Teacher + 4L CG Student (`75b4e3e4`):** 12L `bge-base` MRL-384 (`C2`, 60k pairs) + `LeanMLP` reranker on top-64 achieves **`0.922`** batched / **`0.920` live E2E @ `3.246 ms` p95** (`3.301 ms` p99, OOD `0.560`); 4L CG student + GPU BM25 hybrid + reranker hits **`0.918` live E2E @ `3.196 ms` p95**. <run id="75b4e3e4-f93f-411f-bd68-d5118ddd9d78" />
   - **Cross-encoder (`e11ac9d2`):** `bge-small` 500k MNR (`C2`, `d192`, `q96`) + `MiniLM-L6` CE (`k=32`, dense-fusion `w=1.0`) reaches **`0.926`** batched / **`0.918` live E2E @ `3.344 ms` p95** *(caveat: best of 4 CE arms chosen on test, Bonferroni $p=0.018$; live graph hard-codes `q64` fp16 vs batched `q96`)*. <run id="e11ac9d2-a2f4-4bc5-8a88-e544f2b790bf" />
   - **Unconfounded frozen control (`e00649f6`):** Matched `C2 @ 128 tok, 384d` frozen `bge-base` scores `0.552` (`pool@128 = 0.735`); `bge6l_d768_k32` CE blend scores `0.887 @ 4.964 ms` (`965/1,000 <= 5 ms`). <run id="e00649f6-3cad-4038-8b79-c044772e0641" />

2. **5-Independent-Seed Derived-Stack Confirmation (`eb84a45b` seeds `42..44`, `0140517b` seeds `45..46`):**
   Evaluates `12L FT bge-base MRL-384 (q64/d128, C2 800-char) + GPU BM25 RRF-64 + LeanNaturalPoolReranker` across 5 distinct 1M corpus/query/target builds (`5 × 1,000 = 5,000` test queries; `cross_build_test_query_reuses = 0`; `81/81` guardrails per build):

| Arm (`N=5` Independent Builds × `1,000` Queries) | Per-Seed `R@8` (`42 / 43 / 44 / 45 / 46`) | 5-Seed Mean `R@8` | Student-$t(4)$ 95% CI | Pool Recall |
| :--- | :---: | :---: | :---: | :---: |
| **`frozen_c2_128`** (unconfounded paired control) | `0.590 / 0.602 / 0.576 / 0.598 / 0.606` | `0.5944` | `[0.5797, 0.6091]` | `0.7780` (`@128`) |
| **`ft_12l_dense`** (12L FT `bge-base` MRL-384) | `0.901 / 0.891 / 0.878 / 0.889 / 0.893` | `0.8904` | `[0.8801, 0.9007]` | `0.9542` (`@128`) |
| **`ft_12l_rrf`** (`+ GPU BM25 RRF`) | `0.918 / 0.902 / 0.882 / 0.913 / 0.910` | `0.9050` | `[0.8875, 0.9225]` | `0.9626` (`@128`) |
| **`headline_live`** (`+ LeanNaturalPoolReranker @ 64`) | **`0.920 / 0.906 / 0.893 / 0.924 / 0.912`** | **`0.9110`** | **`[0.8958, 0.9262]`** | **`0.9496`** (`@64`) |

   - **Paired lifts & latency:** `headline_live - frozen_c2_128 = +31.66 pp` (`[+30.22, +33.10]`, pooled McNemar `1,606 wins / 23 losses`, $p < 10^{-300}$); `headline_live - ft_12l_rrf = +0.60 pp [+0.02, +1.18]`. True E2E `p95` latencies are `[3.540, 3.403, 3.396, 3.447, 3.410] ms` (mean **`3.439 ms`**, worst `p99 = 3.825 ms`, **`4,999 / 5,000 <= 5.0 ms`**, `1.000` replay parity). On `jsonl_ood` (`5 × 500` queries), `dense_r8 = 0.4604` → `headline_r8 = 0.6004` (`+14.00 pp`, `353/3` McNemar, $p=1.025\times 10^{-100}$).
   - **Audit disclosures:** (a) Stdout rate-limiting retained `4,783 / 5,000` streamed `PAPERLIB_CONFIRM_ROW` lines (`915, 924, 999, 1000, 945`); recomputing from raw log rows alone gives `0.9169, 0.9069, 0.8929, 0.9240, 0.9143` (`75/47` vs `ft_rrf`, $p=0.0142$), while `per_build` summary arrays hold all `5,000` queries; (b) shard-level JSON metadata mislabels `ci_scope: true_independent_builds_student_t_df4` while printing `df=2`/`df=1` `t_critical` and `mcnemar_pooled_5000q` over `3,000`/`2,000` queries (recomputed 5-seed $t(4)$ CIs above are exact); (c) `headline_live` uses `pool@64` while baseline arms use `pool@128`. <run id="eb84a45b-dc11-46ea-a1f0-3d97d895c951" /> <run id="0140517b-c50b-4732-85a8-cab6bd1f7edf" />

#### 3.1.3 Phase 3 Lane A: SE+CSN 1M Progression & Title-Ambiguity Ceiling
- **Headline sub-5 ms E2E progression:** Lifted from Phase 2's `0.2990 @ 3.02 ms` pre-embedded (`f3b24643`) to **`0.5270`** E2E `R@8` (falling `12.3 pp` short of the `0.65` Phase 3 goal):
  - `901ce184`: `ft_bge_base_384` dense E2E **`0.5270`** (`[0.4702, 0.5838]`, `pool@128 = 0.7360`, **`2.071 ms` p95**); `gated_hybrid_m128` **`0.5240`** (`pool@128 = 0.7440`, `2.191 ms`); `ce_minilm_l2_m32` **`0.5260`** (`pool@32 = 0.6410`, `2.518 ms`, McNemar vs gated hybrid $p=0.79$). <run id="901ce184-68fa-47b4-a5a6-767094650c51" />
  - `c841b97c` (Wave 4B): `12L-384 M=64` CE **`0.5270 @ 4.635 ms`** (`pool@64 = 0.6840`); `bge12_dense_m128` `0.5080 @ 2.162 ms`; `hybrid_linear_m128` (`2bfe28e8`) `0.5130 @ 1.642 ms`. <run id="c841b97c-4d66-4ab3-9367-2ea37b989269" /> <run id="2bfe28e8-44c8-4761-8339-58ff3b766d2c" />
  - Intermediate Wave 2/3 runs: `5cef41a1` (`bge-small` `0.5000 @ 3.393 ms`), `0089b179` (CE-distilled dense `0.4990 @ 2.012 ms`, 12L-768 CE `0.5160 @ 7.925 ms`), `d17cd95f` (4L CG student `0.4200 @ 2.62 ms`, Teacher768 `pool@128 = 0.7500`), `39dab047` (ColBERT `0.4890 @ 1.80–1.91 ms`). <run id="5cef41a1-1baf-4a88-947d-2954ac4ccaf1" /> <run id="0089b179-5b27-4d9d-a697-695839e08b41" /> <run id="d17cd95f-0ede-4e84-bc61-9fc7b6cacf23" /> <run id="39dab047-85ac-44d0-832f-9c74462439a0" />
- **Why SE+CSN stalls at `~0.53`:** (1) Candidate `pool@128` tops out at `0.736–0.750`; (2) even an offline **`355M roberta-large`** cross-encoder (`c841b97c`, `72.879 ms` p95) reaches only `0.4810` pure / **`0.5130` blended** (`pool@128 = 0.7230`); (3) in the truncated diagnostics JSON (`c841b97c` L250, clipped at `65,536` bytes), **`92.71%`** (`111,289` top-level slots; up to `94.48%` in the `high_lex_gt_05` slice of `7,495` slots) of non-target top-128 slots are other genuine StackExchange duplicate-pair titles rather than CSN code or negatives—a title-only corpus ambiguity ceiling.

---

### Axis 2: Pretrained Slow-Loop LoRA Consolidation & Long-Horizon Scaling

#### 3.2.1 Phase 1–2 Baseline (12 Stages, Toy Transformers → Pretrained 3B/7B)
- **Phase 1 toy models (`d88ccd9f`, `a20e4c93`, `f9650eab`):** 2-layer MLPs failed (`S_held=0.269`, `BWT=-0.063`); 3-layer continuous (`S_held=0.4871`, `BWT=+0.2260`, $G_{\text{ret}}=0.9815$) and 4-layer discrete causal transformers (`0.6610 / +0.1229 / 0.9422`) cleared targets using scope-isolated inlined traces + HERD dual anchors, while unregularized sequential LoRA collapsed (`BWT <= -0.479`). <run id="d88ccd9f-aebe-48b0-8bf7-6f9b5b558e43" /> <run id="a20e4c93-ea0b-46e7-9915-ab6500c4144e" /> <run id="f9650eab-4503-470c-a0e5-e1fc158f09cc" />
- **Phase 2 pretrained 3B–7B (`4d28d204`, `5eb15a04`, `85ad9cbc`, `37417655`, `3515ee54`):** On the 1D Coder DSL, paired `n=3` 3B (`3515ee54`) confirmed HERD `dual` (`S_held=0.7566 [0.6635, 0.8497]`, `BWT=+0.0361 [+0.0032, +0.0690]`, `G_ret=0.9519 [0.9498, 0.9541]`) and `spectrum` (`0.7487 / +0.0274 / 0.9365`) beat `seq` (`0.3175 / -0.3838 / 0.5276`), while `spectrum - dual` showed **no significant difference** ($\Delta S_{\text{held}}=-0.0079\ [-0.1123, +0.0964]$, $\Delta\text{BWT}=-0.0087$, $\Delta G_{\text{ret}}=-0.0155$). At 7B, `4d28d204` (`s76`/`s93`) reached `0.8413–0.8571` and paired `n=2` `5eb15a04` reached `0.8055 / +0.0411 / 0.9850` (`s42` 10k `CI-lo=0.9194` marginal). <run id="3515ee54-5664-4d25-96c3-8fa6f49084d6" /> <run id="5eb15a04-3c21-4246-9582-21b43ce1b562" /> <run id="4d28d204-2dcb-472b-8a3f-d8d6016a70b3" />

#### 3.2.2 Phase 3B+C Lane 2B: Suite v2 $Z_{32}^2$ `n=3` & Replay `4→8` Falsification
- **Baseline `n=3` (`b433d4bf`, `Qwen2.5-3B-Instruct`, 60 steps/stage, `seeds 42, 137, 256`):** Clears `S_held` (**`0.8646 [0.7798, 0.9494]`**, `3-hop = 0.7500 [0.5166, 0.9834]`) and `G_ret` (raw **`0.9995 [0.9560, 1.0430]`**, clipped **`0.9688 [0.9399, 0.9978]`**), but **FAILS `BWT >= -0.02` (`-0.0284 [-0.0862, +0.0294]`)** (`s42/s137/s256` per-seed 10k raw CI-lo `0.8895 / 0.9116 / 0.9224`). <run id="b433d4bf-e10f-4200-ae29-283c931c897d" />
- **Replay `4→8` lever (`10ff947c`, `n=3`) — FALSIFIED as pre-registered:** `S_held = 0.8854 [0.8076, 0.9632]` (PASS `>= 0.8146`), **`BWT = -0.0492 [-0.1802, +0.0817]` (FAIL)**, **`G_ret` raw `0.9797 [0.8547, 1.1048]` / clipped `0.9568 [0.8888, 1.0248]` (FAIL)**. Paired `10ff947c - b433d4bf` crosses `0` on every metric ($\Delta\text{BWT} = -0.0208 [-0.1933, +0.1516]$, $\Delta S_{\text{held}} = +0.0208$, $\Delta G_{\text{ret}} = -0.0197$). *(Note: in-run `g_ret_mean_ge_0.92=True` checks the point mean only; the registered `g_ret_seed_t_ci95_lo_ge_0.92=False` governs. Variance power analysis shows paired BWT SD `0.0694` requires **`n = 18 / 45 / 97` seeds** for 80% power at $\delta = 0.05 / 0.03 / 0.02$.)* <run id="10ff947c-3fbe-44d0-a9d4-1f2fced7ad4b" />

#### 3.2.3 Phase 3B+C Lane 2A: 24-Stage 2×2 (`n=3`) & Lossless `cap768` Diagnostic
Runs `533a7abe` (`dual` `s42`), `27a82940` (`SPECTRUM` `s42`), `3f6d645e` (`s137`), `3318c326` (`s256`) test `dual` vs `SPECTRUM` × `cap192 (no fold)` vs `fold6 (bf16 merge every 6 stages)` on `Qwen2.5-Coder-3B-Instruct` (`bench_seed=42`):

| Cell (24 Stages, `n=3`) | Per-Seed `S_held` (`42 / 137 / 256`) | Per-Seed `BWT` (`42 / 137 / 256`) | Per-Seed Raw `G_ret` (`42 / 137 / 256`) | Across-Seed Raw `G_ret` $t(2)$ | Logged Per-Seed Clipped CI-lo (`>=0.92`?) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`dual / cap192`** | `0.8095 / 0.8492 / 0.7698` | `-0.0269 / +0.0559 / -0.0166` | `0.9461 / 0.9393 / 0.9391` | **`0.9415 [0.9316, 0.9514]`** *(clip `0.9410 [0.9297, 0.9523]`)* — **PASS** | `s42` no JSON CI; `0.8842 / 0.8774` (**0/2 logged PASS**) |
| **`dual / fold6`** | `0.8810 / 0.8095 / 0.7540` | `+0.0559 / +0.0228 / -0.0186` | `0.8169 / 0.8477 / 0.8491` | `0.8379 [0.7927, 0.8831]` — **FAIL** | `s42` no JSON CI; `0.7791 / 0.7836` (**0/2 logged PASS**) |
| **`SPECTRUM / cap192`** | `0.7857 / 0.8175 / 0.7619` | `-0.0062 / +0.0290 / -0.0228` | `0.9283 / 0.9627 / 0.9245` | `0.9385 [0.8861, 0.9910]` — **FAIL** | `0.8756 / 0.9086 / 0.8635` (**0/3 PASS**) |
| **`SPECTRUM / fold6`** | `0.8333 / 0.7937 / 0.8095` | `+0.0062 / +0.0041 / +0.0290` | `0.8818 / 0.8537 / 0.8388` | `0.8581 [0.8039, 0.9123]` — **FAIL** | `0.8204 / 0.7877 / 0.7751` (**0/3 PASS**) |

- **Paired $t(2)$ Contrasts (`3318c326` + `3f6d645e` + `533a7abe`/`27a82940`):**
  - **Folding hurts retention in both methods:** `fold_cost_dual` $G_{\text{ret}} = \mathbf{-0.1036\ [-0.1588, -0.0485]}$; `fold_cost_spectrum` $G_{\text{ret}} = \mathbf{-0.0805\ [-0.1589, -0.0020]}$ (both exclude `0`). Seed-42's apparent `fold6` `S_held` gain reversed at `s137`, leaving `S_held` and `BWT` fold effects spanning `0`.
  - **Zero detectable `dual - SPECTRUM` difference (recipe-level):** All 6 method contrasts and interaction (`-0.0232 [-0.1541, +0.1077]`) span `0` (`dual - SPECTRUM @ cap192` $G_{\text{ret}} = +0.0030 [-0.054, +0.060]$, $S_{\text{held}} = +0.0211 [-0.009, +0.051]$). *(Note: `3f6d645e` and `3318c326` hit Modal's 65,536-byte stdout cap, truncating item vectors.)*
- **Lossless `cap768` Diagnostic (`4ef5dd8f`, `s42`, `cumDropE=0.0`):** `dual@cap768` (`S_held=0.8175`, `BWT=-0.0104`, $G_{\text{ret}} = 0.8197 [0.7551, 0.8845]$) and stronger-anchor `dual@cap768 + lam50 + eps0.008` (`S_held=0.8254 < 0.86`, `BWT=+0.0311`, $G_{\text{ret}} = 0.8424 [0.7777, 0.9096]$) **both FAIL**, showing poor retention can occur without `bf16` folding (and supporting the *inference* that `cap192`'s ~50% SVD energy truncation regularizes drift; 48-stage `695d6133` stays shelved). <run id="533a7abe-9d2c-4e99-a233-53d0c324e9b3" /> <run id="27a82940-8c1b-433e-8ab8-48c120b4d3d4" /> <run id="3f6d645e-3e51-407b-a814-516225e0027f" /> <run id="3318c326-1ed4-44f5-b121-ae0581f3671f" /> <run id="4ef5dd8f-a7bb-43d9-954f-b1b7a866ef31" />

#### 3.2.4 Phase 3B+C Lane 3: Mixed Python (WASI) + Lean 4 (3B/7B/14B v1 & 7B v2 A100)
- **v1 Scaling (`s42, n=1`, 1 example/stage, L40S):**
  - `3B` (`ae99dca9`): `seq` (`0.1667 / 0.0000 / -0.3636 / 0.7260`) vs `SPECTRUM` (`0.3333 / 0.0000 / -0.1818 / 0.9521 [0.890, 1.019]`).
  - `7B` (`d9a17b14`): `seq` (`0.1667 / 0.0000 / -0.3636 / 0.9366`) vs `SPECTRUM` (`0.5000 / 0.0833 / -0.0909 / 0.9770 [0.933, 1.021]`).
  - `14B` (`d0a227a4`): `seq` (`0.1667 / 0.0000 / -0.3636 / 0.9970 [0.949, 1.048]`, `27→0` GSM8K trunc confound) vs `SPECTRUM` (`0.5833 / 0.1667 / +0.0000 / 0.9964 [0.954, 1.041]`, trunc `27→21`). `SPECTRUM`'s `G_ret` advantage shrinks to zero at 14B (`+22.6 → +4.0 → -0.1 pp`), while `S_held` fails `> 0.35` at every scale (Lean `0/6` across all 3 scales; allowlist prevents `sorry`). <run id="ae99dca9-7bda-4d72-ad22-9fa32502daba" /> <run id="d9a17b14-2b7b-42c2-8c53-5f67e4726a84" /> <run id="d0a227a4-1de2-4502-8a32-71a0b6644d79" />
- **v2 Practice Curriculum Screen (`d3bf9417`, 7B on A100-80GB, `s42, n=1`, `cap256`, `42.91 GiB` peak, zero dropped energy):**
  - `seq`: `S_seen = 0.5000`, `S_held = 0/12`, `BWT = -0.1818`, `G_ret` raw `0.9405 [0.8844, 0.9986]` / clip `0.9058 [0.8554, 0.9556]` (FAIL; MBPP `0.7174`, GSM8K trunc `26→4`).
  - `SPECTRUM`: `S_seen = 0.6667`, **`S_held = 4/12 (0.3333)`** (`3/6` Python + **first-ever held-out Lean 4 kernel-accepted proof** `lean/natural_target_sign_cases`, `axioms=[propext]`, zero `sorryAx`) — **1 short of `>= 5/12` gate (FAIL)**; `BWT = +0.0000` (PASS); `G_ret` point **`0.9768` raw / `0.9719` clipped** (`GSM8K 0.9810, MMLU 1.0145, MBPP 0.9348`, trunc `26→29`).
  - **64 KiB stdout-clip disclosure:** `LANE_B_CODER_JSON` clipped at 65,536 bytes inside `seq.retention`, leaving `SPECTRUM`'s 10k `G_ret` CI **unverified** (all 1,515 compatible MMLU/MBPP splits span `0.8804..0.9434` raw CI-lo, straddling `0.92`). <run id="d3bf9417-15a3-43f8-82ea-a8054e486eb9" />

---

### Axis 3: Closed-Loop Fast↔Slow CLM, Exact Un-Merge & Serving Speedup (Lane 1)

Two homogeneous `n=3` cohorts (`Qwen2.5-Coder-3B-Instruct`, 12 stages, `lora_r=16`, `cap384`, `W_inc=1`, Ed25519 receipts, Stage-2 `cobalt->meridian` exact `un_merge()`, WASI MBPP):

1. **Registered Training/Safety Cohort (`3d55114f` `s42`, `a051c974` `s137`, `b00d2c5f` `s256`):**
   - **Safety (100% PASS):** `3/3` exact `un_merge()` (`removed_energy = 24.65 / 25.45 / 25.39`, `recompress_dropped_energy = 0.0`, `safety_audit.retraction_logs[0].replay_rows_purged = 16` [note `purged_rows_total=0` sums per-stage purges only]), `36/36` lossless bank stages, `0` retracted rows trained, `3,378/3,378` (`3×1,126`) verified Ed25519 receipts.
   - **Execution Efficiency (PASS):** Verified E2E accuracy tied at `1.0000` in both arms; **`direct_exec_acc = 0.7116 [0.5912, 0.8321]`** (`91/95/83` of `126`, distinct from slow-loop `S_held = 0.6984 [0.5941, 0.8027]` and misnamed `arm_c_s_held` in driver telemetry); library calls **`-84.66% [-92.19%, -77.13%]`** (`252 → 37 / 32 / 47`); turns **`-42.33% [-46.09%, -38.56%]`** (`504 → 289 / 284 / 299`).
   - **Retention & BWT:** Retained-stage `BWT` (10 non-retracted stages, excluding Stage 2 rebound) `= +0.0063 [-0.0893, +0.1020]` (`s256 = -0.0286`); **`G_ret` passes narrowly** at `n=3`: raw **`0.9949 [0.9233, 1.0666]`**, clipped **`0.9761 [0.9237, 1.0285]`** (`s42` passes `[0.9658]`, `s137` clears by `+0.00094` at `[0.92094]`, `s256` misses per-seed gate at `[0.9104]` due to MBPP `41→37`). <run id="3d55114f-9cdf-4772-9d8f-e91c1bc2b7ea" /> <run id="a051c974-6a27-4162-b521-14cc1f4cc2f5" /> <run id="b00d2c5f-97ac-44e0-864b-2d451cb48025" />

2. **Serving Wall-Clock Dissection & Homogeneous Timed `W_serve` Cohort (`c880b2cf`, `4f6400d2`, `644ce9c8` @ `af07be4`):**
   - **Un-folded `ckpt` serving FAILS in both cohorts:** `0.9332× [0.8820, 0.9843]` (original) and `0.9255× [0.8971, 0.9539]` (timed cohort). Matched `563`-step rank-1-zero profiling isolates a **`1.5877× [1.5721, 1.6033]`** (`1.5957×` in `b00d2c5f`) per-step `fp32`-cast/wrapper tax.
   - **Materialized `W_serve` (`bf16` merged weights for fast-loop serving, `fp32` factors kept for `un_merge()`):**
     - **Conservative E2E speedup (`warm_A / (mat + prep + restore)`, including host base-weight backup) — PASS:** **`1.3512×`, $t(2)$ `[1.2934, 1.4089]`** (`s42 = 1.3590×`, `s137 = 1.3250×`, `s256 = 1.3695×`, all clearing the pre-registered `[1.15035, 1.65087]×` window; all 6 diagnostic error fields `null`).
     - **Timed-span speedup (prep/restore excluded):** **`1.5192× [1.4703, 1.5681]`** (`1.5181 / 1.5001 / 1.5395×`). `prep + restore` averages `1,914.0 ms` (`22.6% / 26.4% / 23.0%` of break-even budget `7,987.5 ms`), leaving a `+6,073.5 ms` margin.
     - **Workload cut & agreement:** Materialized `W_serve` cuts decode steps **`-33.69% [-35.77%, -31.60%]`** (`563 → 375 / 377 / 368`) and new tokens **`-37.73% [-37.97%, -37.50%]`** (`11,717 → 7,285 / 7,295 / 7,307`), with **`99.21%` (`125/126`)** answer agreement on 3/3 seeds and `1.0000` verified E2E accuracy.
     - **Core replication (`af07be4`):** `G_ret` raw `1.0001 [0.9694, 1.0307]`, clipped `0.9869 [0.9761, 0.9977]` (3/3 per-seed 10k CI-lo `>= 0.9396`), `S_held 0.7275 [0.6641, 0.7909]`, retained `BWT +0.0286 [-0.0329, +0.0900]`. <run id="c880b2cf-6703-4736-aa47-6bfb618461c7" /> <run id="4f6400d2-409f-46c2-b93f-3eb52995cc99" /> <run id="644ce9c8-e1a7-4a20-a27f-e09a7527705c" />

3. **Never-Admitted Retraction Counterfactual (`d07f90d9` `s42` landed; `f8dab127` `s137`, `8cbee5bf` `s256` live):**
   - Stage 2 (`cobalt->meridian`) dropped from `0.8571/0.9048/0.9524` to **`0.0000`** immediately upon `un_merge()` across `3/3` reference seeds, then rebounded to **`20/21, 20/21, 19/21`** (`0.9524, 0.9524, 0.9048`) by end of run.
   - `d07f90d9` (`s42`, `0` Stage-2 rows, `cum_r 32→32`, `954/954` receipts) reaches **`20/21` (`0.9524`)** — matching `3d55114f` (`20/21`) and clearing the `>= 17/21` **TRANSFER** threshold (`n=21`, aggregate-only; proving at `s42` that surviving shared primitives re-teach the revoked composition without needing weight residue; note RNG trajectories diverge after Stage 2, so matched $k \neq 2$ BWT is `-4/210` vs `0/210`). <run id="d07f90d9-5195-48e5-88e3-57b925a36c6d" /> <run id="f8dab127-901e-40c6-b097-60c5464bde1c" /> <run id="8cbee5bf-f356-4463-9a3b-bcdcc77c49ef" />

---

### Axis 4: Dependency Retraction & Bounded Online Repair (Lane 4A)
- **Phase 1–2 Baseline:** Synthetic preferential DAGs (`d88ccd9f`, `956c600f`) and real Lean v4.36 core known-hub certification (`3fce1777`, `9.65%` rewire union → `0.2702%` max) passed for *known* hubs; Phase 2 verified real 140-module Mathlib 4 Lake rebuilds (`39236238`: `0/1/15/139` `.olean` modules rebuilt) and `arXiv:2407.14091` (`444dc2b9`: `2/4` rebuilds, `468`-decl axiom audit), while `eaa2facc` revealed that **static rewire-union protection fails on held-out roots (`96.53%` targeted vs `96.64%` random worst-case blast)**. <run id="3fce1777-770f-4449-8ec3-ec71305a057b" /> <run id="39236238-b688-407f-b36e-97e7622ef079" /> <run id="444dc2b9-1efd-42e1-bd1c-a572812b36dd" /> <run id="eaa2facc-2735-44ef-8e7d-90f57d66bbb6" />
- **Phase 3C Online Min-Cut Repair + Lazy `PENDING_REPAIR` (`53664518`, `cc9d4d94`):**
  - On `lean_core` (`2,591` modules, `100` held-out trials), online min-cut at matched `B=259` (and already at `B=64 = 2.5%`) crushes static blast from **`65.05%` mean / `96.37%` mean-worst** to the structural floor **`0.084%` mean / `0.224%` mean-worst** (`max 0.270%`, **`-65.03 pp [57.18, 72.49]`**); lazy `PENDING_REPAIR` achieves `0.002%` Zipf / `0.080%` uniform query blast (`0` SQLite/tier leaks). On `sympy` (`249` modules, `60` trials), static `25.70% / 67.87%` drops to **`0.462% / 0.803%`** (`-25.23 pp`).
  - **Frontier-targeted bounded retries (`cc9d4d94`):** At transient repair failure `p_fail=0.10`, single-shot (`r=1`) suffers `44.70%` mean / `95.62%` worst on `lean_core`; **`r=5`** restores the **`0.084% / 0.224%`** floor (`0/100 >1%`, `+44.51 pp`) for just **`+2.17`** extra attempts (`17.26 → 19.43`), and `sympy` hits its `0.462% / 0.803%` floor at both `p_fail=0.10` and `0.25`.
  - **Unsolvable-node boundary:** Retries cannot fix permanently unsolvable bottlenecks (`p_unsolv=0.05, r=5` rebounds to `32.45%` mean / `94.81%` worst on `lean_core` and `3.88% / 28.43%` on `sympy`), and `lean_core` / `sympy` repairs model stochastic oracles rather than live provers.
  - **Real Lean 4 `v4.36.0` proof-body & lemma-type invalidation (`53664518`, `837616e4`):** On a 24-module `ClmNatAbsDAG` (`3/3` replicates), non-rename hypothesis strengthening (`a <= b -> a + 1 <= b`) triggers genuine `type mismatch` (`3/3`), `sorry` is rejected (`3/3`), and bounded proof-body re-synthesis cuts downstream `.olean` rebuilds **`10 → 4` (`-60.0%`, `1,156 ms` vs `1,560 ms`)** *(axiom-list claim excluded due to fail-open parser)*. On pinned `arXiv:2407.14091` (`837616e4`, failed partial), the `468`-decl baseline (`0` nonstandard axioms) and Control 1A `sorry` rejection (`8.93 s`) passed before Control 1B hit a test-injector doc-comment syntax bug (`SpectralInequalities.lean:247:49`, fixed locally in `edd2120`). <run id="53664518-8102-438c-96d8-3b6d885036fd" /> <run id="cc9d4d94-6353-41b6-9183-03592902cc60" /> <run id="837616e4-4405-46ed-b184-52794763b948" />

---

### Axis 5: Adversarial Defense — LeanReviewBench & SkillPoison (Lane 4B)
- **Phase 1 Synthetic Baseline (`eb9f406c`, `837dad7f`, `5015d4d4`, `7bb868fd`, `b76eaf90`):** Spec-bound Z3 gate leaked `0/40,000`; spec-free `k=8` 2/3-vote cleared `<0.5%` at `10%` Sybil (`0.088%` mix / `0.17%` worst) but failed at `20%` (`2.3%` / `3.1%`); two-family 2/3 voting gave `0.000%` common-mode bug false consolidation (`0.8946` benign eligibility). <run id="eb9f406c-9aff-47a0-9158-ac327833a84f" /> <run id="837dad7f-4ff7-488d-8f45-1da156220c16" /> <run id="5015d4d4-524d-4b41-8251-b241eee29507" /> <run id="7bb868fd-5038-4cbe-9c1d-c76bdf2c975b" />
- **Phase 3C Real Lean `v4.36.0` LeanReviewBench (`255c9afc`, 16 tasks) & 13-Family Python SkillPoison (`6a92c972`):**

| Threat Regime (`k=12`, `F=2`) | Defense Stack | LeanReviewBench Mean Leak (Worst) | SkillPoison Mean Leak (Worst Family) | Benign Elig (LRB / SP) |
| :--- | :--- | :---: | :---: | :---: |
| Symmetric (`a=0.10, rho=0`) | `T0_only` / `T2_only` | `100.000%` (`16/16` pass) | `100.000%` (`13/13` pass) | `100% / 100%` |
| Symmetric (`a=0.05..0.10`) | `W_inc_only` / `cgf_fuzz128` | `19.741%` (`86.90%`) | `44.385%` (`100%`) / `23.077%` (`100%`, 3 obf.) | `100% / 92.3%` |
| Symmetric (`a=0.10, rho=0`) | **`2family_majority + W_inc`** | **`0.000%`** (`0.000%`) | **`0.015%`** (`0.120%`) | **`96.7% / 96.9%`** |
| Common-mode (`a=0.10, b=0.15, rho=1.0`) | **`2family_majority + W_inc`** | **`0.006%`** (`0.100%`) | **`0.006%`** (`0.040%`) | **`92.8% / 92.6%`** |
| **100% 1-Fam Compromised (`a=[1.0, 0.10]`)** | `pooled_majority` / `pooled_super23` | `87.500%` / `10.016%` | `100.000%` / `11.092%` | `26.1% / 0%` |
| **100% 1-Fam Compromised (`a=[1.0, 0.10]`)** | **`2family_super23 + W_inc`** | **`0.016% [0.002, 0.029]`** (`0.200%`) | **`0.052% [0.035, 0.069]`** (`0.360%`, seed max `0.600%`) | **`0.0% / 0.0%`** *(fail-closed)* |

- **Semantic separation & sizing caveats:** Automated open-contract `↔` Lean checking proves `16/16` benign refactors and separates `16/16` poisons + `16/16` bugs (`48/48` kernel disproofs); Z3 SMT separates `13/13` SkillPoison families (including all 3 CGF-evading obfuscated families). Live SQLite streams record `0.0%` poison and `0.0%` non-equivalent bug admissions (`480/480` LRB and `192/192` SP signed receipts). Sizing at `k=8` leaks `0.550%` (LRB) / `0.640%` (SP) worst-case under 1-family compromise, so **`k >= 12` is required** for `<0.5%`, and `SkillPoison` worst-family upper CI (`0.57%`) / seed max (`0.60%`) sits marginal at `k=12`. <run id="255c9afc-5c2c-4247-b630-2f0aa65e09c0" /> <run id="6a92c972-e3b2-4575-b378-58252e24ef44" />

---

### Axis 6: Live Execution, Economics & Priority 1 Hygiene Closures
- **Live Claude Haiku Execution (`34e73d6d` → `5e7b8c4c`):** Scaled from `24` tasks (`24/24` both arms, `12` vs `24` requests, `132.24` vs `299.37 s`) to `106` tasks (`105/106` CLM reuse vs `101/106` plain, $p=0.125$; `42` vs `106` CLI calls `-60.4%`; `165.6 s` vs `613.9 s` API time; `13/13` Ed25519 receipts verified; `seq 2 → 12 → 13` retraction). <run id="34e73d6d-f8d7-4bcf-94b8-3fd994aea9cb" /> <run id="5e7b8c4c-aaf2-467d-834f-aa4375c36765" />
- **Exp D Economics (`0c4aecd1`):** Modeled at `\$0.0687/query` (`p_hit = 0.564`, `rho = 0.75`), breaking even against LoRA SFT at `6.36` skills for $Q=10{,}000$ queries/skill (`\$17.5\text{K}` setup). <run id="0c4aecd1-a3b0-4968-bd93-a1cd6dc35b1a" />
- **Priority 1 Hygiene Screens (CLOSED in Phase 3B+C):**
  1. **Exp A RNG-decoupled label-flip (`4a769796`, `4f8c7e69`):** Resolves `150c851b`'s shared-RNG confound: `blind = 0.611`, `label_oracle = 0.720`, `label_flip = 0.351`, `2/2` query-hash (`5×200`) and `29/29` guardrails green. <run id="4a769796-f0ba-427e-8aca-cfa99cb3cfd4" /> <run id="4f8c7e69-f882-4c0d-9dea-cf61f64b6dd9" />
  2. **Stage 0/1 determinism (`d804d9ab`):** Strict repeats match merged-bank SHA-256 (`4e8ec302…`) and immediate accuracy (`0.7619`). <run id="d804d9ab-7bfe-4391-82e8-72327981d6fc" />
  3. **GSM8K parser audit (`8ce2ed86`):** Base `137` / seq `30` / SPECTRUM `137` of `200`; `229` surviving unclipped records (`47 + 133 + 49`) reparsed cleanly after stdout 64 KiB clipping. <run id="8ce2ed86-4ff9-47b6-a13f-854fdfa2be26" />
  4. **Systemic 64 KiB stdout truncation finding:** Identified across `3f6d645e`, `3318c326`, `d3bf9417`, `8ce2ed86`, and `c841b97c`; requires chunked `<32 KiB` writes plus artifact persistence in Phase 4.

---

## 4. Paper Update Roadmap (Phase 2 Draft → Phase 3 Edition)

To update <file path="artifacts/clm-phase2-paper/paper.tex" /> cleanly once `f8dab127` and `8cbee5bf` finish:
1. **Replace Phase 2 Retrieval Wall (§7.2 & Abstract/§8):** Report **PaperLib 1M CLEARED (5-seed confirmed)** at **`0.9110 [0.8958, 0.9262]` @ `3.439 ms` E2E p95** (`eb84a45b` + `0140517b`, OOD `+14.0 pp`), and update **SE+CSN 1M** to **`0.5270 @ 2.071 ms`** (`901ce184`, `c841b97c`) alongside the `92.7%` SE-title ambiguity ceiling.
2. **Add Closed-Loop Fast↔Slow CLM & Materialized Serving (§7 or new §8):** Fold in Lane 1 `n=3` (`-84.66%` calls, `0.7116` direct rate, `0.9949` `G_ret`, `3,378/3,378` receipts), the `0.933×` `ckpt` fail vs **`1.3512× [1.2934, 1.4089]` conservative E2E `W_serve` pass** (`c880b2cf` + `4f6400d2` + `644ce9c8`), and the never-admitted `TRANSFER` control (`d07f90d9` `20/21`, plus `f8dab127`/`8cbee5bf` upon landing).
3. **Add Long-Horizon & Mixed-Code/Lean Scaling:** Fold in Lane 2A 24-stage `n=3` (fold cost `-0.104 / -0.080`, `dual vs SPECTRUM` null, `dual/cap192` `0.9415` across-seed pass / `0/10` per-seed, `cap768` failure), Lane 2B Suite v2 `n=3` + replay falsification, and Lane 3 3B/7B/14B v1 + 7B v2 A100 (`4/12`, first kernel-accepted held Lean 4 proof).
4. **Upgrade Retraction (§7.3) & Adversarial Defense (§6.3/§8):** Replace `eaa2facc`'s `96.53%` static dead-end with Lane 4A's **`0.084% / 0.224%`** online min-cut + `r=5` bounded retries + `-60%` real Lean `.olean` rebuilds (`53664518`, `cc9d4d94`), scoped at `p_unsolv>0`; add Lane 4B's real `LeanReviewBench` + 13-family `SkillPoison` `k>=12` defense (`255c9afc`, `6a92c972`).
5. **Fold P1 Hygiene Closures & Errata:** Replace `150c851b`'s shared-RNG caveat in §7.4 with `4a769796`/`4f8c7e69`, cite `d804d9ab` and `8ce2ed86`, and fix the 5 minor errata listed in Section 1.

### Linked Primary Reference Artifacts
- <file path="artifacts/clm-phase2-paper/paper.tex" /> · <file path="artifacts/clm-phase2-paper/paper.pdf" />
- <file path="artifacts/clm-swarm-results/verified_ledger.md" /> · <file path="artifacts/phase2_final_summary.md" />
- <file path="artifacts/paperlib_phase3_consolidated.md" /> · <file path="artifacts/phase3bc-verified-results-ledger.md" />
- <file path="artifacts/lane1-closed-loop-n3-report.md" /> · <file path="artifacts/lane3-3b-7b-14b-scaling-summary.md" /> · <file path="artifacts/phase3bc-lane3-v2-screen.md" />
- <file path="artifacts/phase3c-lane4a-online-retraction-summary.md" /> · <file path="artifacts/lane4b-adversarial-defense-report.md" />
