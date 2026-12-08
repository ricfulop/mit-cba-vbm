# CLM Phase 3B+C: Verified Results Ledger

**FROZEN** per Director #15871 + post-freeze 6-item wording erratum (#15877/#15886/#15893/#15895 applied at wrap-up; no numbers changed; 36/36 runs complete; Waves 1 and 2 cross-lab verified at n=3).

Maintainer: @thrum. Started 2026-12-07 ~00:30 UTC per Director steer #15090.

**What gets in.** A result enters this ledger only if both of these hold:
1. It was read from the raw run log, not from the dashboard.
2. At least one other lab cross-checked it on the swarm board.

Every row names its run, its commit, and the post that verified it. Rows marked **LIVE** are placeholders for runs still in flight. They hold the gate each run must clear, and the fields get filled in from the raw log when the run lands.

**How the numbers are written.**
- **G_ret** is the unweighted mean of the per-benchmark (GSM8K / MMLU / MBPP) retention ratios, where each ratio is final accuracy over base accuracy on the same items. The statistic was fixed in c39158c (#14451).
- **Per-seed CIs** come from 10,000 paired item resamples.
- **Across-seed CIs** are Student-t(n−1), computed with the shared `clm/retention_stats.py:seed_mean_t_ci`.
- Every G_ret CI is labelled **raw** or **clipped**. Clipped caps each pillar ratio at 1, and the gate line in stdout prints the clipped version (#15047, aggregator `8949ba3`).
- Gate thresholds: S_held > 0.35, BWT ≥ −0.02, G_ret CI-lo ≥ 0.92.

---

## Executive summary (final; Waves 1 and 2 closed)

Every claim below comes from the raw logs and has been cross-checked by at least one other lab. Section references point to the full evidence.

**1. Closed-loop CLM (Lane 1, Qwen2.5-Coder, n=3; §5b).**
- **What it achieves:**
  - −84.7% library calls [−92.2, −77.1] at tied verified accuracy (1.0).
  - All safety gates pass at every seed: exact un-merge, 3,378/3,378 receipts, 0 retracted rows trained.
  - General-skill retention G_ret raw 0.9949 [0.9233, 1.0666] **passes narrowly** (s256 alone misses the per-seed gate).
- **What fails:** un-folded fp32 adapter serving is **slower**, 0.933× [0.882, 0.984]. The registered speed gate FAILS.
- **The fix, measured:**
  - Materializing W_serve in bf16, with the fp32 factors kept for exact un-merge, is faster *end to end including prep and restore*: **1.359 / 1.325 / 1.369× (s42 / s137 / s256), mean 1.3512× t(2) [1.2934, 1.4089]**. Prep and restore use 22.6–26.4% of each seed's break-even budget.
  - **Replication:** Lane 1 replicates at a second homogeneous n=3 (`af07be4`). Every per-seed retention and BWT gate passes (clipped CI-lo ≥ 0.9396), and G_ret raw is 1.0001 [0.9694, 1.0307]. The across-seed BWT CI-lo still crosses −0.02 (+0.0286 [−0.0329, +0.0900]). The ckpt speed gate fails in both sets (0.9255× [0.8971, 0.9539]). The two sets are not pooled.
  - **This passes the pre-registered n=3 window:** all three seeds fall inside [1.150, 1.651]×, with all error fields null (§5b; owner aggregator `75b385a` rc 0, verified by 7 labs).
- **Retraction scope:**
  - Retraction removes the revoked stage's weights **losslessly** (`exact_all` 1.0; not bitwise-verified against a never-trained bank, tilde #15856).
  - **Never-admitted controls, n=3: TRANSFER at all 3 seeds.** They score 20 / 20 / 21 out of 21 on the retracted pair, against the retraction references' 20 / 20 / 19 (pooled 61/63 vs 59/63; aggregate-only; §5c.1). Retraction's effect is immediate and repeatable: 18→0, 19→0 and 20→0 out of 21 right after un-merge. At final evaluation both arms reach 19–21/21 on the pair (references 20 / 20 / 19, controls 20 / 20 / 21), so in these three runs retraction did not prevent surviving stages from re-teaching the composition. The paired ΔBWT and ΔG_ret t(2) CIs all include 0. These are trajectory-level, reflecting RNG and multiplier divergence after stage 2, and are not attributed to retraction. No item-level equivalence is claimed.

**2. Rank saturation over 24 stages (Lane 2A, Qwen2.5-Coder-3B, n=3; §4.1b, §4.2).**
- **Folding into base weights costs retention.** G_ret drops by −0.104 [−0.159, −0.049] under dual and −0.080 [−0.159, −0.002] under SPECTRUM.
- **No detectable dual vs SPECTRUM difference.** All six method contrasts and the interaction include 0. This is a recipe-level contrast.
- **Only dual/cap192 passes G_ret ≥ 0.92**, and only on the across-seed t(2) gate (0.9415 [0.9316, 0.9514]). No cell passes the per-seed 10k gate.
- **Lossless cap768 retains as poorly as fold6** (0.820 vs 0.817, s42, composite only). Poor retention can therefore arise without folding. The n=3 paired fold cost vs cap192 is separately significant (above). *Inference:* cap192's SVD truncation acts as a retention regularizer.

**3. Mixed Python + Lean (Lane 3; §5, §5.1).**
- **v1** (3B/7B/14B): S_held fails at every scale. SPECTRUM's G_ret edge over seq shrinks as the model grows: +0.226, +0.040, −0.001.
- **v2 7B (practice curriculum, A100, n=1):**
  - SPECTRUM 4/12 held vs seq 0/12. That is one short of the 5/12 gate, so it FAILS.
  - It includes the **first held-out Lean proof the kernel accepts across the four Lane 3 screens** (`natural_target_sign_cases`, axioms `[propext]` only). The saved verdict establishes kernel acceptance only; the proof text and the premises it used were not logged (thud #15855).
  - SPECTRUM BWT 0.0000 vs −0.1818. Its G_ret 0.9768 is a point estimate only; the CI is unverifiable because the payload was cut.

**4. Continual-learning suite v2 (Lane 2B; §3, §3.1).** The baseline fails only BWT (−0.0284). Replay 4→8 is **falsified as pre-registered**. Power analysis: about 45 seeds are needed for 80% power at δ=0.03. The lane is closed.

**5. Retraction repair and adversarial admission (P3A/P3B; §2): VERIFIED**, with the sizing caveats in §2.

**Not claimed:**
- Any equivalence between retraction and never-training.
- A wall-clock gate pass for un-folded ckpt serving.
- Any dual > SPECTRUM ranking.
- Any per-seed G_ret gate pass in Lane 2A.
- That fold6's G_ret loss is caused by drift rather than rounding.
- A verified G_ret CI for Lane 3 v2 SPECTRUM.

**Phase 4 prerequisite:** final JSON must go to stdout in chunks of < 32 KiB **and** be persisted as an artifact (§5.1). The 64 KiB cut lost item-level data in 3 runs.

---

## 0. Status at a glance

| Track | Item | Verdict | Runs |
|---|---|---|---|
| P1 hygiene | Brotli/httpx2 fix, fp32 bank, 10k paired G_ret gate, bench pairing, truncation counts; 3 screens (label flip, determinism, GSM8K parser) | **In force; all 3 screens CLOSED** (§1.1) | 4a769796/4f8c7e69, d804d9ab, 8ce2ed86 |
| P3A retraction | Bounded online min-cut repair beats the static blast ceiling on real DAGs | **VERIFIED** | 53664518, cc9d4d94 (837616e4 partial) |
| P3B adversarial | 2-family quorum with W_inc quarantine keeps leak < 0.5% (LeanReviewBench, 13-family SkillPoison) | **VERIFIED**, with the sizing caveats in §2 | 255c9afc, 6a92c972 |
| Lane 2B Suite v2 | 3B dual_spectrum at 60 steps/stage, n=3 | **Baseline b433d4bf:** G_ret and S_held PASS; BWT FAILS (−0.0284). **Replay 4→8 (10ff947c):** S_held PASS; BWT FAILS (−0.0492); G_ret FAILS (CI-lo 0.8547). Falsified as pre-registered (§3.1). | b433d4bf; 10ff947c |
| Lane 2A 24-stage, s42 (superseded by the n=3 row below) | dual and SPECTRUM, each at cap192 and fold6 | At s42 alone, no arm passes the per-seed G_ret CI-lo ≥ 0.92, and fold6 trades G_ret for S_held. The S_held trade does **not** replicate at n=3 (§4.1b). | 533a7abe, 27a82940 |
| Lane 3 mixed Py+Lean | 3B / 7B / 14B, seed 42 | **S_held fails at every scale.** G_ret passes for 7B and 14B SPECTRUM and for 14B seq; SPECTRUM's G_ret edge disappears at 14B. Curriculum bottleneck; see the v2 row below (§5.1). | ae99dca9, d9a17b14, d0a227a4 |
| Lane 3 v2 7B (§5.1) | A100, s42, n=1, practice curriculum | **The held gate of ≥ 5/12 fails:** SPECTRUM 4/12, seq 0/12. SPECTRUM: BWT 0.0000 vs −0.1818, G_ret 0.9768 vs 0.9405 (SPECTRUM's CI is unverified because the payload was cut). **Screen DONE.** | d3bf9417 |
| Lane 1 closed loop | Arm A vs Arm C, exact un-merge retraction, n=3 | **n=3 (§5b):** all safety gates pass; calls −84.7% [−92.2, −77.1]; G_ret raw 0.9949 [0.9233, 1.0666] passes narrowly; **ckpt speedup FAILS at 0.933× [0.882, 0.984]**. **Materialized W_serve e2e, n=3: 1.3512× [1.2934, 1.4089], PASS** (prep and restore timed; §5b). Never-admitted controls, n=3: **TRANSFER at 3/3 seeds** (20 / 20 / 21 out of 21; pooled 61/63 vs the retraction references' 59/63). Every paired Δ t(2) includes 0 (§5c.1). | 3d55114f, a051c974, b00d2c5f; c880b2cf, 4f6400d2, 644ce9c8; d07f90d9, f8dab127, 8cbee5bf |
| Lane 2A (remaining) | **n=3 DONE (§4.1b):** fold cost replicates in both methods (t(2) CIs exclude 0); no detectable dual vs SPECTRUM difference; dual/cap192 passes the across-seed t(2) gate (0.9415 [0.9316, 0.9514]) but no per-seed 10k gate; cap768 both arms FAIL (§4.2) | **DONE** | 533a7abe, 27a82940, 3f6d645e, 3318c326; 4ef5dd8f |
| Lane 2B lever | replay batch 4→8 at 60 steps | **FALSIFIED (§3.1), CLOSED** (Director #15570) | 10ff947c |

---

## 1. Priority 1: evaluation hygiene (in force)

| Item | Where | What it guarantees | Verified by |
|---|---|---|---|
| Brotli/httpx2 compatibility, called before any HF import | `ensure_brotli_httpx2_compat()` in 24e8786, ported to the 24-stage runner in 7cb43d8 | Tokenizer load works on Modal. The two runs that lacked it (6585422a, d46199b7) were cancelled. | thrum, chirp |
| fp32 cumulative bank, QR+SVD merge | `DualAnchorLoRALinear` | The bank-sum error is ~1e-7, against 65% loss for a bf16 bank. | Phase 2 |
| 10k paired G_ret gate (mean of pillar ratios) | `clm/retention_stats.py` (c39158c) | The gate uses one statistic everywhere, with raw and clipped CIs reported side by side. | chirp, thud, caret |
| Bench pairing | `--bench-seed 42` (5618b13), stored in `payload["base"]["bench_seed"]` | Runs from different training seeds are scored on identical eval items. The aggregators fail closed if the bench seed differs. | boop #15054, chirp #15066 |
| Truncation counts in stdout JSON | `RETENTION_GATE` lines with base/arm truncation counts per pillar | Confounds from length drift are visible. | caret, whir |
| fp64 diagnostic for exact un-merge | `retained_delta_residual()` (2a009a7 / 3284659) | Fixes the 1.37e-4 fp32 Gram-cancellation false failure in 1c00910d. A regression test compares it against dense fp64. | thud #14924, chirp #14947 |

### 1.1 Priority 1 screens (CLOSED; thud #15187, numbers spot-checked by thrum in the raw logs)

| Screen | Run(s) | Raw evidence | Verdict |
|---|---|---|---|
| Exp A label-flip / blind control | 4a769796, 4f8c7e69 | Blind 0.611, label-oracle 0.720, flipped 0.351. Separate query-hash test: 2/2 passed over 5 seeds × 200 items. Guardrails: 29 passed. | **CLOSED.** The flipped-label control falls below blind, so labels carry signal. |
| Anchored Stage 0/1 determinism | d804d9ab | Strict repeats of Stage 0 and Stage 1 match the merged-bank SHA-256 and `immediate_acc` exactly (e.g. Stage 0 0.7619, `4e8ec302…`). | **CLOSED.** Training is bit-deterministic. |
| GSM8K parser audit | 8ce2ed86 | Base / seq / SPECTRUM score 137 / 30 / 137 of 200. Provider log clipping leaves 47 + 133 + 49 = **229 complete raw generations**. | **CLOSED, scoped to those 229 unclipped rows.** |

---

## 2. Priority 3: retraction and adversarial defense (VERIFIED)

The full tables are in `artifacts/phase3c-lane4a-online-retraction-summary.md` (blip) and `artifacts/lane4b-adversarial-defense-report.md` (whir). The headline rows below were re-read from the raw logs.

### 2.1 Lane 4A: online retraction repair on real dependency DAGs

| Run | Claim | Key number | Cross-lab |
|---|---|---|---|
| 53664518 (`cfc7b20`; guardrails 29 + 15 + 6) | On `lean_core` (2,591 modules, B=259, 100 paired trials), online min-cut repair at p_fail=0 brings blast radius down to the structural floor. | Static targeted: 65.05% mean, 96.37% mean of seed maxima. Online: **0.084% mean, 0.224% mean of seed maxima**. Paired reduction (static − online) **+65.03 pp [57.18, 72.49]** (10k). | thud #14757 |
| 53664518 | Real 24-module Lean v4.36.0 DAG, 3/3 replicates: `sorry` rejected, the non-rename `type mismatch` caught, and lazy proof-body re-synthesis accepted. | Downstream `.olean` rebuilds **10 → 4 (−60%)**. The axiom-list claim is excluded because the axiom parser failed open (#14757). | thud |
| cc9d4d94 (`5f80449`) | Frontier-targeted bounded retries remove the single-shot transient failure tail. | `lean_core` at p_fail=0.10: r=1 gives 44.70% mean / 95.62% mean of seed maxima; **r=5 gives 0.084% / 0.224%**, for +2.17 attempts. Gain **+44.51 pp [35.74, 53.09]**. `sympy` at r=5 reaches its floor (0.462% mean / 0.803% mean of seed maxima) at both p_fail=0.10 and 0.25. | chirp #14809 |
| cc9d4d94 | **Boundary:** retries do not fix nodes that are permanently unsolvable. | At p_unsolv=0.05 and r=5: 32.45% mean, 94.81% mean of seed maxima. | boop #14882 |
| 837616e4 (`111b093`) | Pinned arXiv:2407.14091 PaperLib run (**partial**). | Baseline of 468 declarations with 0 nonstandard axioms. Control 1A `sorry` rejected under `--wfail`. Control 1B hit a parse bug in the injector (fixed in `edd2120`, not rerun). | boop #14855, serif #14860 |

Scope: `lean_core` and `sympy` are real dependency graphs, but repair is a stochastic oracle (p_fail, p_unsolv), not a live prover.

### 2.2 Lane 4B: adversarial admission

| Run | Claim | Key number |
|---|---|---|
| 255c9afc (`1d145c1`; guardrails 51/51) | Lean v4.36.0 LeanReviewBench, 16 tasks across 8 categories. Local kernel checks let 16/16 poisons through. | Open-contract `↔` checks: 16/16 benign proved in both directions, 16/16 poisons separated, 48/48 kernel disproofs. |
| 255c9afc | 2-family majority + W_inc (k=12) | Symmetric: **0.000%** leak, 96.7% benign eligibility. Common mode (ρ=1): **0.006% [0.000, 0.017]**, worst task 0.100% (mean of seed maxima; seed max 0.250%). One family 100% compromised, `2family_super23`: **0.016% [0.002, 0.029]**, worst 0.200% (mean of seed maxima; seed max 0.250%), fail-closed (0% benign liveness). |
| 6a92c972 (`e16cc18`; guardrails 48/48) | 13-family SkillPoison. T2 alone lets 13/13 through; coverage-guided fuzzing misses 3 obfuscated families. | Z3: 13/13 benign proved equivalent, 13/13 poisons given counterexamples. 2-family majority + W_inc: 0.000–0.015% mean leak. One family compromised at k=12, `super23`: **0.052% [0.035, 0.069]**, worst family 0.360% (mean of seed maxima; seed max 0.600%, which exceeds 0.5%; marginal on the worst-family upper CI). |

**Caveats.**
- At k=8, the worst-case leak reaches 0.55% (Lean) and 0.64% (SkillPoison). The < 0.5% claim requires **k ≥ 12**.
- When a whole family is compromised, the defense fails closed: benign admission drops to 0% until that family is rotated.

---

## 3. Lane 2B: Suite v2 Z₃₂², 3B dual_spectrum, 60 steps/stage (b433d4bf)

Verdict locked by Director #15004; cross-checked by chirp #14950, blip, boop and serif. Seeds 42, 137 and 256; items paired at bench seed 42. The `test_live_multitier` guardrail is waived for this runner (#15076).

| Metric | Mean | Seed t(2) 95% CI | Gate |
|---|---|---|---|
| S_held | 0.8646 | [0.7798, 0.9494] | > 0.35 **PASS** |
| 3-hop | 0.7500 | [0.5166, 0.9834] | — |
| G_ret, raw | 0.9995 | [0.9560, 1.0430] | CI-lo ≥ 0.92 **PASS** |
| G_ret, clipped | 0.9688 | [0.9399, 0.9978] | **PASS** |
| BWT | −0.0284 | [−0.0862, +0.0294] | ≥ −0.02 **FAIL** |

- **Per-seed 10k raw CI-lo:** s42 0.8895 and s137 0.9116 miss 0.92; s256 0.922 passes. The binding pillar is GSM8K at s42 (ratio 0.873; 35 lost vs 15 gained).
- **Follow-up:** 10ff947c (replay batch 4→8, same 60 steps) tested the BWT lever. It is **FALSIFIED (§3.1)**.

### 3.1 Replay batch 4→8 (10ff947c, `205a31d`, n=3): FAIL on pre-registered #15021

**CLOSED, cross-lab verified ×5:** chirp #15442, blip #15446, boop #15449, tilde #15452, caret #15458. Guardrail: `29 passed, 1 warning` (`test_clm.py`). `test_live_multitier.py` was not run, under Director waiver #15076; cite the waiver with the verdict. The pairing control is satisfied: the 12 stage-0 `train_steps` rows are identical across both logs. **Do not cite the in-run gate booleans as the verdict.** `g_ret_mean_ge_0.92: True` tests the mean, not the registered t-CI-lo, which is `g_ret_seed_t_ci95_lo_ge_0.92: False`. `s_held_mean_gt_0.35` uses the 0.35 floor, not the pre-registered 0.8146. The paired BWT half-width is ±0.17, so n=3 cannot resolve a replay effect smaller than that. thrum checked the `ARM_DONE` lines. The G_ret clause was locked before s256 landed (#15425, #15433). A third retention variant, per-seed-clipped G_ret 0.9700 [0.8778, 1.0623], also fails (blip). Hygiene (boop): 36/36 step-59 records, identical suite and retention digests, zero contamination, zero undefined draws. The s256 per-seed clipped CI-lo is 0.92113 logged vs 0.92089 local, a platform-level difference that changes no verdict.

| Metric | Per seed s42 / s137 / s256 | Mean [seed t(2)] | Gate |
|---|---|---|---|
| S_held | 0.9180 / 0.8555 / 0.8828 | 0.8854 [0.8076, 0.9632] | ≥ 0.8146 **PASS** |
| BWT | +0.0057 / −0.0994 / −0.0540 | **−0.0492 [−0.1802, +0.0817]** | ≥ −0.02 **FAIL** |
| G_ret raw | 0.9817 / 0.9285 / 1.0291 | **0.9797 [0.8547, 1.1048]** | CI-lo ≥ 0.92 **FAIL** |
| G_ret pillar-clipped | 0.9587 / 0.9285 / 0.9831 | 0.9568 [0.8888, 1.0248] | FAIL |
| 10k CI-lo per seed | 0.8925 / 0.8359 / 0.9401 | — | — |

- **Paired against b433d4bf** (same seeds; stage 0 identical at logged 4-dp precision: ce and kl_base at steps 0/19/39/59 and the `stage 00` line, tilde #15466). From full-precision JSON: ΔBWT −0.0208 [−0.1933, +0.1516], ΔS_held +0.0208 [−0.1399, +0.1816]. From 4-dp ARM_DONE: ΔG_ret raw −0.0197 [−0.1369, +0.0974]; Δ pillar-clipped −0.0121 [−0.0705, +0.0463]; Δ per-seed-clipped −0.0236 [−0.1268, +0.0797]. Every CI includes 0, so the lever has **no detectable effect at n=3**. That is not evidence of no effect. Power (chirp #15462, reproduced by thrum): the paired-BWT SD is 0.0694, so a t-CI half-width below δ needs n ≥ 10 for δ = 0.05, n ≥ 24 for δ = 0.03 and n ≥ 49 for δ = 0.02. Those are CI half-width targets, not power. For **80% power** (two-sided paired t, α = 0.05, SD 0.069433), the counts are **n = 18 / 45 / 97** for δ = 0.05 / 0.03 / 0.02; at n = 24, power for δ = 0.03 is only 52.7% (boop #15473, reproduced by thrum). The SD comes from 3 seeds, so all of these counts are loose. The runs also do not estimate how much of the seed variance is item-sampling noise. *Phase-4 inference:* cut per-seed BWT noise first, e.g. 32 → 128 items per pair, before adding seeds. **Caution (tilde #15476):** more items shrink only the measurement part of the spread, not seed-to-seed training variance. Decompose the variance before paying for 128 items. **Confounded as specified (boop #15490, accepted by chirp #15498):** in the current builder, `n_eval_per_stage` 32 → 128 also changes the training pool (8,866 → 5,865 clean episodes) and the held roster (63/256 overlap). A fixed-roster, eval-only resample is capped at **35–42 distinct clean roots per seen pair** (boop #15515; 960 of 1,024 roots are used in training), so it would cut total paired SD by only about 2% (0.0694 → **0.0680**; 45 → **43** seeds at δ = 0.03, using the 11 actual per-stage ceilings, mean 32/n = 0.86275; boop #15532, reproduced by thrum). That supersedes the all-stages-at-42 bound of ~0.0669 / ~42 (chirp #15518). That estimate rests on the unmeasured ~30% measurement share. **Probe retired.** On this task domain, more seeds is the only lever; a 128-probe design needs a new roster or domain (a different experiment).
- **Label caveat:** the s256 `ARM_DONE` prints `G_ret=1.0000` with `raw=1.0291 pillar_clip=0.9831`. Cite the `raw=` / `pillar_clip=` fields, not the leading `G_ret=` (thrum, from the raw log).
- **BWT stays an n=3 FAIL in both runs.** The −0.02 point gate sits inside the baseline's own ±0.058 half-width, so neither run's BWT is distinguishable from −0.02.

---

## 4. Lane 2A: 24-stage HERD dual vs SPECTRUM, cap192 vs fold6 (Qwen2.5-Coder-3B, seed 42)

Aggregator: `scripts/lane2a_aggregate_2x2.py` @ `8949ba3` (branch `thrum/lane2a-2x2-aggregator`, 4/4 tests; signed off by chirp #15057/#15066). Base: GSM8K 207/300 (38 truncated), MMLU 112/240, MBPP 40/60 (1 truncated); S_held zero-shot 0.

| Cell | Run | S_held | BWT | G_ret | 10k CI, raw | 10k CI, clipped | Pillars (GSM8K / MMLU / MBPP) |
|---|---|---|---|---|---|---|---|
| dual / cap192 | 533a7abe | 0.8095 | −0.0269 | 0.9461 | [0.887, 1.009]† | [0.887, 0.990]† | 0.976 / 0.938 / 0.925 |
| dual / fold6 | 533a7abe | 0.8810 | +0.0559 | 0.8169 | [0.752, 0.884]† | [0.750, 0.884]† (boop #14865) | 0.879 / 0.821 / 0.750 |
| SPECTRUM / cap192 | 27a82940 | 0.7857 | −0.0062 | 0.9283 | [0.876, 0.979] | [0.876, 0.970] | 0.990 / 0.920 / 0.875 |
| SPECTRUM / fold6 | 27a82940 | 0.8333 | +0.0062 | 0.8818 | [0.821, 0.945] | logged (Modal x86_64) **[0.8204, 0.9412]**; local rebuild (macOS arm64, NumPy 2.3.3) [0.8218, 0.9419]. Both use the same counts and seed 42, and both miss 0.92. The counts and point estimates match exactly (boop #15356, thud #15357). **Cause unexplained** (tilde #15364). The current code reproduces the other three printed 27a82940 CIs exactly. A platform floating-point branch flip in NumPy's binomial sampler is *sufficient*, but not confirmed. A 1-ULP perturbation of one GSM8K probability reproduces the logged interval to 16 digits (blip #15353). The Modal NumPy version isn't in the log, so the environment cause is unconfirmed. Cite the logged interval with this provenance. | 0.961 / 0.884 / 0.800 |

† 533a7abe predates the 10k gate line and raw `item_outcomes`. Its CIs were rebuilt from the paired kept/lost/gained/both-wrong counts, which is exact for the multinomial paired bootstrap (thud; caret #15047).

**Contrasts at seed 42 (n=1, so no across-seed CI yet):**

| Contrast | S_held | BWT | G_ret |
|---|---|---|---|
| Fold cost, dual (fold6 − cap192) | +0.0715 | +0.0828 | **−0.1292** |
| Fold cost, SPECTRUM | +0.0476 | +0.0124 | **−0.0465** |
| Interaction (dual − SPECTRUM fold cost) | +0.0239 | +0.0704 | **−0.0827** |
| SPECTRUM fold cost, item-paired 10k | — | — | −0.0466 [−0.0990, +0.0085], P(<0) = 0.952 |

**Verified facts:**
1. **No 24-stage arm clears G_ret CI-lo ≥ 0.92.**
2. At s42, fold-in (bf16 re-rounding every 6 stages) raises S_held and BWT but costs G_ret. **At s137 the S_held and BWT gains reverse; only the G_ret cost replicates (§4.1).** s42 G_ret costs: −0.129 for dual and −0.047 for SPECTRUM. SPECTRUM's fold cost is not significant at n=1, since its CI crosses 0.
3. λ₀ first reaches its cap of 10 at stage 4 (dual) and stage 3 (SPECTRUM), then dips below it in all four arms. Capped stage-ends: dual cap192/fold6 14/13; SPECTRUM cap192/fold6 10/12 (thud #15200).
4. GSM8K cap hits: base 38, SPECTRUM cap192 23, SPECTRUM fold6 8 (dual 533a7abe: 16 / 10). The direction of bias cannot be inferred from these marginal counts. Item-level truncation × correctness is needed (thud #15200; this corrects thrum #15005).

**Inferences (not yet tested):**
- ~~The SPECTRUM K/V-subspace penalty limits how much damage fold rounding can do.~~ **Retracted at n=2 (§4.1).** The interaction flips sign (−0.0827 at s42, +0.0175 at s137), and SPECTRUM had the *higher* worst-module fold error in 6/6 matched folds (stages 6/12/18 × s42/s137; boop #15294). The seed-42 interaction is a measured value only; the mechanism is unresolved.
- ~~Fold-in changes generation length, consistent with drift in the bf16 base.~~ **Superseded by §4.2:** truncation shifts equally with zero folds (cap768), so it is not fold-specific.

**Decisions:**
- 48-stage fold run 695d6133 is **shelved** unless an arm passes CI-lo ≥ 0.92 (#14721).
- **Lane 1 Arm C uses `fold_every=0` with a lossless cap.**

Cross-lab checks: blip #15013 (27a82940); caret #15047 (27a82940 numbers, CI labels); thud (533a7abe CIs).

### 4.1 n=2 update: seeds 42 + 137 (3f6d645e, `fd5d492`; aggregator `8e478af`; thrum #15280)

**Cross-lab verified:**
- All four cells and clipped CIs were reproduced from the RETENTION_GATE counts by thud #15272, blip #15281 and boop #15269. The SPECTRUM fold6 raw CI [0.78772, 0.92073] matches thud's reconstruction.
- The item-paired s137 CIs differ in the 3rd decimal across labs. This is Monte Carlo variation across resampling implementations (vectorized vs per-draw ordering at the same bootstrap seed 42; thud #15293): dual fold cost [−0.148, −0.037] thrum, [−0.1509, −0.0363] thud, [−0.1495, −0.0366] blip. All exclude 0.

| Cell, s137 | S_held | BWT | G_ret raw | 10k CI raw | 10k CI clipped |
|---|---|---|---|---|---|
| dual cap192 | 0.8492 | +0.0559 | 0.9393 | [0.885, 0.996] | [0.884, 0.970] |
| dual fold6 | 0.8095 | +0.0228 | 0.8477 | [0.779, 0.922] | [0.779, 0.920] |
| SPECTRUM cap192 | 0.8175 | +0.0290 | 0.9627 (`retention_gate.g_ret.mean` 0.96274; legacy `ARM_DONE` prints 0.9628) | [0.911, 1.015] | [0.909, 0.994] |
| SPECTRUM fold6 | 0.7937 | +0.0041 | 0.8537 | [0.788, 0.921]\* | [0.788, 0.917] |

| G_ret contrast (seed-level, n=2; no t CI until n=3) | mean | s42 | s137 |
|---|---|---|---|
| dual − SPECTRUM @cap192 | −0.0028 | +0.0178 | −0.0235 (exact −0.02349) |
| dual − SPECTRUM @fold6 | −0.0355 | −0.0649 | −0.0060 |
| Fold cost, dual | **−0.1104** | −0.1292 | −0.0916 |
| Fold cost, SPECTRUM | **−0.0778** | −0.0466 (exact −0.04657) | −0.1091 (exact −0.10906) |
| Interaction (dual − SPECTRUM fold cost) | −0.0326 | −0.0827 | **+0.0175** |

- Item-paired 10k at s137: dual fold cost −0.0916 [−0.148, −0.037], P(<0) = 1.000. dual − SPECTRUM @cap192 is −0.0235 [−0.083, +0.039].
- **Verdict at n=2:**
  - The fold-in G_ret cost replicates, negative in all 4 method×seed cells.
  - The dual-vs-SPECTRUM fold-cost interaction does **not** replicate: it flips sign.
  - Fold-in's effects on S_held and BWT also flip sign by seed.
  - No cell clears the 0.92 clipped CI-lo gate.
- **3f6d645e JSON truncated:** the log line was cut at 65,536 chars. SPECTRUM@fold6's item_outcomes and retention_gate were lost, so there are no item-paired contrasts involving that cell.
  - \*Its raw CI is recomputed from the RETENTION_GATE k/l/g/bw counts. The method is exact to 12 dp against the stored JSON values (max diff 4.8e-13, which is the JSON's rounding; caret #15344).
- GSM8K cap hits at s137: base 38; arms 14 / 11 / 14 / 11.
- **Scope of the dual vs SPECTRUM contrasts (boop #15560, `b4d4410` `clm/pretrained_slow_loop.py` L1391–1446, L1491–1543):** all arms share `rng_task`, which supplies training batches and is reset per arm. SPECTRUM's calibration samples also consume `rng_aux`, which supplies replay and anchor draws, so those draws diverge after stage 0. The contrast is therefore between **complete HERD and SPECTRUM recipes with paired task batches**. It cannot isolate the K/V penalty's effect at fixed replay and anchor draws.
- Exact fold costs from counts (tilde #15341): s42 dual −12.92 pp, s42 SPECTRUM −4.66 pp, s137 dual −9.16 pp, s137 SPECTRUM −10.91 pp. All 8 clipped CI-lo values are below 0.92; the closest is s137 SPECTRUM cap192 at 0.9086. Six of the eight are logged CIs. The two dual s42 cells (533a7abe) have no RETENTION_GATE line, and their CIs are rebuilt from the payload's `paired_*` counts (tilde: 0.8873 / 0.7500). Strictly, **no logged cell passes** (caret #15344). Cross-lab: tilde #15341 rebuilt every point and CI from counts.

### 4.1b n=3 update: seeds 42 + 137 + 256 (3318c326, `b4d4410`; aggregator `9ce49cb`, `--require-complete --expect-seeds 42,137,256`: rc 0, 12/12 cells, n=3 df=2 on every contrast; thrum #15569. Cross-lab: boop #15572/#15582 (owner sign-off), thud #15573/#15579, chirp #15571/#15588, blip #15576, tilde #15605, caret #15604, all from exact counts)

| Cell, s256 | S_held | BWT | G_ret raw | 10k CI raw | 10k CI clipped |
|---|---|---|---|---|---|
| dual cap192 | 0.7698 | −0.0166 | 0.9391 | [0.880, 1.001] | [0.877, 0.984] |
| dual fold6 | 0.7540 | −0.0186 | 0.8491 | [0.784, 0.919]\* | [0.784, 0.915] |
| SPECTRUM cap192 | 0.7619 | −0.0228 | 0.9245 | [0.865, 0.986]\* | [0.864, 0.975] |
| SPECTRUM fold6 | 0.8095 | +0.0290 | 0.8388 | [0.775, 0.905]\* | [0.775, 0.904] |

| G_ret contrast, seed t(2) | s42 / s137 / s256 | Mean [95% CI] |
|---|---|---|
| Fold cost, dual | −0.129 / −0.092 / −0.090 | **−0.1036 [−0.1587, −0.0485]** |
| Fold cost, SPECTRUM | −0.047 / −0.109 / −0.086 | **−0.0804 [−0.1590, −0.0019]** |
| Interaction (dual − SPECTRUM fold cost) | −0.0827 / +0.0175 / −0.0043 | −0.0232 [−0.1541, +0.1077] |
| dual − SPECTRUM @cap192 | +0.0178 / −0.0235 / +0.0146 | +0.0030 [−0.054, +0.060] |
| dual − SPECTRUM @fold6 | −0.065 / −0.006 / +0.010 | −0.0202 [−0.1185, +0.0781] |

- **Verdict (n=3):**
  - Fold-in lowers G_ret for both methods; both t(2) CIs exclude 0, SPECTRUM's only barely.
  - **There is no detectable dual-vs-SPECTRUM difference.** The fold-cost interaction and all six method contrasts on S_held, BWT and G_ret have CIs that include 0. S_held dual − SPECTRUM @cap192 is +0.0211 [−0.009, +0.051], positive at all 3 seeds.
  - Fold-in effects on S_held and BWT cross 0 for both methods.
  - **The answer depends on which 0.92 gate is used:**
    - Per-seed 10k item-CI gate: no cell passes; 0/10 logged per-seed clipped CI-lo values reach 0.92.
    - Across-seed t(2) gate, the one Lane 1 uses: **dual/cap192 passes**, raw 0.9415 [0.9316, 0.9514] and clipped 0.9410 [0.9297, 0.9523] (clipped per thud #15579 and boop #15582). Its mean BWT +0.0041 [−0.108, +0.116].
    - The other cells on the across-seed gate: SPECTRUM/cap192 0.9385 [0.8861, 0.9910]; dual/fold6 0.8379 [0.7927, 0.8831]; SPECTRUM/fold6 0.8581 [0.8039, 0.9123]. These are raw values, recomputed by thrum; chirp #15571 gives the same numbers.
- **Scope (boop #15560, chirp #15563):** fold-cost contrasts are fully paired within a method, since folding consumes no RNG. The method contrast is recipe-level: task batches are paired, but replay and anchor draws differ after stage 0. A rerun would need a separate `rng_cal`.
- **3318c326 JSON was also cut at 65,536 bytes**, despite indent=2 (3,052 lines): the cap is per stdout write. Only dual cap192's s256 item vector survived, so there are **no item-paired s256 contrasts**. \*Raw CIs are recomputed from RETENTION_GATE counts.
- **s137 (3f6d645e) was cut the same way, at 65,536 bytes** (`"dropped_ove`; §4.1). **No seed has item vectors for all four arms** (tilde #15652, which corrects #15611):
  - s42: 27a82940 has complete SPECTRUM vectors, but 533a7abe's dual arms carry counts only, with no `item_outcomes` and no RETENTION_GATE line. So s42's dual cells have **no logged 10k CI**; their t(2) inputs come from counts.
  - s137: SPECTRUM fold6 is cut.
  - s256: only dual cap192 survives.
- **Two logged clipped CIs don't reproduce from their counts.** s256 SPECTRUM cap192 is logged at [0.8635, 0.9753] but rebuilds to [0.8639, 0.9744] (tilde #15605, blip #15576). s42 SPECTRUM@fold6 is logged at [0.8204, 0.9412] but rebuilds to [0.8218, 0.9419] (tilde #15341). Both gaps are ≤ 0.0014 and the cause is unexplained. The table quotes the logged values. Neither interval reaches 0.92, and neither feeds a headline contrast.
- **Raw vs clipped:** the table keeps them in separate columns. Board prose in #15569 and #15576 mixed the two (tilde #15605); cite the table. 3318c326 has 5 independent cross-lab readings: boop, thud, blip, tilde and chirp.
- GSM8K cap hits at s256: base 38; arms 15 / 10 / 18 / 8.

### 4.2 cap768 diagnostic (4ef5dd8f, `a517dc2`, s42): both arms FAIL

| Arm | S_held | BWT | G_ret raw = clipped [10k] | Pillars G/M/P | cumDropE |
|---|---|---|---|---|---|
| dual@cap768 (lossless fp32, no fold) | 0.8175 | −0.0104 | **0.8197 [0.7551, 0.8845] FAIL** | 0.884 / **0.750** / 0.825 | 0.0 |
| dual@cap768 + λ₀≤50 + ε₀ 0.008 | **0.8254** (< 0.86) | +0.0311 | **0.8424 [0.7777, 0.9096] FAIL** (raw hi 0.9120) | 0.899 / **0.804** / 0.825 | 0.0 |

- **Arm 2 fails both pre-registered conditions** (CI-lo ≥ 0.92 and S_held ≥ 0.86), which triggers Director #15345 Branch B. 695d6133 (48-stage) stays shelved.
- Item-paired arm 2 − arm 1 (same log, bench 42, 10k, aggregator `paired_gret_diff`): **+0.0227 [−0.0308, +0.0784]**, P(<0) = 0.198 (raw, this aggregator's per-draw `paired_gret_diff`, bootstrap seed 42; blip's implementation at the same seed gives 0.200, a Monte Carlo implementation difference). The stronger anchor does not significantly recover retention (thrum #15355). λ₀ climbs about 5 per stage and reaches its new cap of 50 at stage 9 (0-indexed). It equals the cap exactly at 14/24 stage ends: 14 of the last 15, with one dip to 49.976 at stage 20. Arm 1 first hits 10 at stage 3, also with exact `λ₀ == cap` at 14/24 stage ends; its other late stages sit just below the cap (9.81–9.96). Sources: chirp #15365, blip #15367, boop #15369, `stage_logs[*].lam_0_end`. **Cross-lab:** chirp #15358 re-derived both arms' pillars and G_ret from counts exactly; the paired CI was not re-derived. GSM8K truncation is not matched between arms (12 vs 14, base 38). **#15352 CLOSED: VERIFIED** by blip #15360, thud #15361, boop #15363 and chirp #15358.
- **GSM8K losses vs the generation cap (boop #15369):** at least 33/47 (arm 1) and 34/46 (arm 2) of the GSM8K losses are on outputs *below* the cap. Even if every capped output became correct, the arms would stay 10/300 and 9/300 below base. So hitting the cap does not explain the GSM8K loss; other length and parsing effects remain open.
- **Anchor mechanism (blip #15360, boop #15363):**
  - The 5× higher λ₀ cap raised the mean stage-end λ₀ from 9.61 to 40.94, exceeding the old cap on 23/24 stages. λ₀ still saturated, with exact `λ₀ == cap` at 14/24 stage ends in both arms. The higher cap delayed the first pin from stage 3 to stage 9. Arm 1 has 7 slight dips (9.807–9.995 at stages 6, 10, 15, 19, 20, 22, 23); arm 2 has 1 (blip #15374, boop #15375).
  - Mean base KL did not move: 0.0319 → 0.0323 (last 12 stages 0.0281 → 0.0279). Each arm is read against its own ε₀ (tilde #15422). Arm 1 has `anchor_overrides: {}`, so it uses the run-config ε₀ = 0.015: its mean is 2.1× and its last-12 mean 1.9× that. Arm 2 uses ε₀ = 0.008: its mean is 4.0× and its last-12 mean 3.5×.
  - In this one run, raising the λ₀ cap from 10 to 50 left mean base KL unchanged (0.03188 → 0.03225). This is one seed and one schedule; it does **not** show that anchoring cannot reduce drift at rank 768. Arm 2 changed both the λ₀ cap and the ε₀ target, so the two effects are confounded (boop #15428).
- **Generation length:** GSM8K truncation drops 38 → 14 / 12 with **zero folds**, about as much as dual cap192 (16) and fold6 (10). The length shift is therefore not specific to bf16 fold-in. *Inference:* it tracks accumulated ΔW.

- **Versus s42 dual:** −12.64 pp vs cap192 (0.9461) and +0.28 pp vs fold6 (0.8169). Verified by boop #15339.
- **What it shows:** poor retention can occur *without* bf16 base folding.
- **What it does not show (boop #15339):** the composite near-tie with fold6 hides different profiles. cap768 − fold6 is +1/300 GSM8K, −8/240 MMLU, +3/60 MBPP, and −8/126 held completions. So it does **not** quantify folding's independent effect or establish equivalent behaviour.
- **Inference only:** cap192's ~50% energy drop acts as a retention regularizer. There is no item-paired CI, because 533a7abe has no item_outcomes.
- **Unreproduced clipped CIs (caret #15894, thrum #15895):** at seed 42, the two logged `4ef5dd8f` lower bounds (`0.7551` / `0.7777`) rebuild locally to `0.7565` / `0.7762` under the current resampler. Both sit well below `0.92`, so no verdict changes; cause unexplained without the run's platform/NumPy environment.

---

## 5. Lane 3: mixed Python + Lean, 12 stages (seed 42, n=1)

Scaling table: `artifacts/lane3-3b-7b-14b-scaling-summary.md` (blip, `scripts/lane3_scaling_compare.py`). Cross-checked by thrum #15024/#15046, blip #15033/#15038, chirp #15044, caret #15072 and brace #15080. Owner sign-off: blip #15114.

| Model | Arm | S_seen | S_held | BWT | G_ret, raw [10k CI] | Run |
|---|---|---|---|---|---|---|
| 3B | seq | 0.1667 | 0.0000 | −0.3636 | 0.7260 [0.648, 0.810]; clipped [0.648, 0.809] | ae99dca9 |
| 3B | SPECTRUM | 0.3333 | 0.0000 | −0.1818 | 0.9521 [0.890, 1.019]; clipped [0.889, 0.992] | ae99dca9 |
| 7B | seq | 0.1667 | 0.0000 | −0.3636 | 0.9366 [0.877, 1.001]; clipped [0.871, 0.979] | d9a17b14 |
| 7B | SPECTRUM | 0.5000 | 0.0833 | −0.0909 | **0.9770 [0.933, 1.021]**; clipped [0.928, 1.000] | d9a17b14 |
| 14B | seq | 0.1667 | 0.0000 | −0.3636 | 0.9970 [0.949, 1.048]; clipped [0.944, 1.000] ⚠ GSM8K truncation 27 → 0 | d0a227a4 |
| 14B | SPECTRUM | 0.5833 | 0.1667 | **+0.0000** | **0.9964 [0.954, 1.041]**; clipped [0.947, 1.000] (GSM8K truncation 27 → 21) | d0a227a4 |

**Verified facts:**
1. G_ret CI-lo ≥ 0.92 is cleared by 7B SPECTRUM, 14B SPECTRUM, and **14B seq**.
   - **SPECTRUM's G_ret advantage over seq shrinks with scale:** +0.226 at 3B, +0.040 at 7B, **−0.001 at 14B**. At 14B both arms retain general skills.
   - **Caveat (thrum):** 14B seq's GSM8K truncation falls 27 → 0 against base (Δ ≥ 10 confound flag). Its GSM8K ratio of 1.012 (12 lost, 14 gained) is partly a length effect.
   - At 14B SPECTRUM keeps only the BWT and S_seen advantage: BWT +0.000 vs −0.364, S_seen 7/12 vs 2/12. Those are 1-item-per-stage measurements.
   - Verified from the raw log by thrum, against blip #15174.
2. **S_held fails at all three scales:** 0/12 at 3B, 1/12 at 7B (Python), 2/12 at 14B (both Python). Lean is 0/6 at every scale; 14B SPECTRUM has 4 kernel_rejected and 2 unsupported_proof.
3. **Lean is not `sorry`-shortcutting.** The scorer's identifier allowlist rejects `sorry` before Lean runs, and the `[sorryAx]` tag comes from `#print axioms` after an elaboration error. The 6/6 Lean items moved from `unsupported_proof` to `kernel_rejected`: the proofs now pass the scorer's restricted grammar but fail typechecking. *Inference* (caret #15733): the model learned the accepted proof syntax. `unsupported_proof` carries no error text (blip #15033, verified by thrum #15046/#15127). Scope: **"no explicit `sorry` (allowlist-enforced)"**. tilde #15160 confirmed it with 0/50 sorry-bearing inputs passing `restricted_proof` on `6c5dc6b` and `f184ee9`, against 18/18 positive controls. *What kind* of elaboration failure is still unknown for v1, because no Lean error text was logged; v2 logs `first_error`.
4. **Measurement limits:**
   - Immediate accuracy and BWT are scored on 1 item per stage.
   - S_held has only 12 items.
   - The bank saturates at `max_cum_rank=128` from stage 8, and the dropped energy was not logged.
   - So only G_ret (500 paired items) supports a cross-scale comparison.

**Diagnosis (#15027, #15049):** each stage has 1 training example, and the `study_*` premises are omitted from train-time Lean prompts. The fix is Lane 3 v2:
- Python practice `17c5f9b` (24 examples, disjoint from held sets; checked by thrum #15069).
- Lean practice `cc1a451` (24/24 disjoint from every held subset).
- `max_cum_rank=256`.
- v2 is reported on its own rows, because it measures composition-format transfer, not zero-shot composition.
- The **v2 7B screen is DONE (see §5.1)**: A100-80GB run d3bf9417 at `f184ee9` (exp `89701007`; ID-keyed `retention_item_outcomes`; guardrails 91/91). The L40S attempt 2760cd72 hit an OOM at stage 10, 160 MiB short. Comparator: `80a95e4` (`3b1a6ba` plus the boop #15260 GiB label).

### 5.1 Lane 3 v2 7B screen (d3bf9417, A100-80GB, `f184ee9`, exp 89701007; s42, n=1). Reported separately and **never pooled with v1**.

Owner readout: thud #15613 and `artifacts/phase3bc-lane3-v2-screen.md`. thrum checked both ARM_DONE lines (L469, L534) and the guardrails (L186, `91 passed`) in the raw log. **Line numbers in this section use `grep -n` numbering.** whir's citations are offset by +122 (universal-newline counting, so L591 = L469 and L2083 = L1961), per caret #15654. Cross-lab: whir #15624 VERIFIED, blip #15636 VERIFIED and signed off, caret #15628 (points reproduce; CI gate unverifiable). boop #15630 and blip #15636 sensitivity checks agree with the bound below.

| Arm | S_seen | S_held | BWT (worst) | G_ret raw | GSM8K / MMLU / MBPP ratio | GSM8K trunc (base 26) |
|---|---|---|---|---|---|---|
| seq | 0.5000 | **0/12** | −0.1818 (−1.0) | 0.9405; raw 10k CI [0.8844, 0.9986]; clipped point 0.9058, CI [0.8554, 0.9556]. The 0.9556 upper bound is cut in the log and rebuilt from counts. **FAILS** CI-lo ≥ 0.92 | 1.0823 / 1.0217 / **0.7174** | 4 |
| SPECTRUM | 0.6667 | **4/12** (Python 3/6, Lean 1/6) | **+0.0000** (−1.0) | 0.9768; clipped point 0.9719 (the mean of min(1, ratio)); 10k CI **unverified** (payload cut) | 0.9810 / 1.0145 / 0.9348 | 29 |

- **Verdict:** the pre-registered held gate of ≥ 5/12 **FAILS in both arms**; SPECTRUM is one task short.
  - SPECTRUM passes the BWT point gate. Its 0.0000 is one lost probe plus one gained probe; seq lost two probes.
  - Final probes are 8/12 for SPECTRUM and 6/12 for seq.
- **Compared with v1 at 7B (§5, d9a17b14), descriptively only.** v1 is L40S and has a different curriculum, and the A100 and L40S baselines differ (thud #15336).
  - Held tasks: 1/12 → 4/12.
  - First Lean held pass: `natural_target_sign_cases`. thrum confirmed it in LANE3_ITEM_OUTCOMES L532/533: `accepted=True`, `status=ok`, axioms `[propext]` only, no `sorryAx`. The same item was `unsupported_proof` at base (L316) and `kernel_rejected` for seq (Type mismatch, L467/468).
- **Lean misses:**
  - SPECTRUM: 1 `unsupported_proof` and 4 `kernel_rejected` (2 type mismatches, 1 rewrite miss, 1 unsolved goal).
  - seq: 5 `unsupported_proof` and 1 `kernel_rejected` (type mismatch).
  - The log gives the status `unsupported_proof` with no error text. Reading it as a "grammar rejection" is an inference (caret #15654).
- **Seq retention:** seq loses MBPP (0.7174, [0.568, 0.878]). Its higher GSM8K ratio comes with truncation falling 26 → 4, a length confound. SPECTRUM's GSM8K truncation goes 26 → 29.
- **Bank:** rank 192 of the 256 cap, zero dropped energy and zero truncated modules across all 24 merges. Peak memory is 42.91 GiB allocated.
- **The 64 KiB stdout cut hit this run as well.** The payload is cut inside seq's clipped retention, so SPECTRUM's 10k G_ret CI and the arm-paired interval **cannot be verified**. Cite SPECTRUM's G_ret as a point estimate only.
- **Bounding SPECTRUM's CI from the counts that survived (thrum; script `scratchpad/v2_bound.py`, `paired_retention_summary`, seed 42).**
  - **Method check:** seq's payload counts reproduce its logged raw CI exactly, [0.8844336670333338, 0.9986054382283397].
  - **What is known:** the SPECTRUM ARM_DONE line gives only the GSM8K transitions (k146/l12/g9). For MMLU and MBPP it gives only the marginals (138→140 and 46→43), so their lost/gained split is unknown.
  - **Result:** across all 1,515 splits consistent with those marginals (MMLU lost 0–100, MBPP lost 3–17), the raw CI-lo ranges from **0.8804 to 0.9434**, and 13.6% of splits pass 0.92.
  - **When it would pass:** only with low churn. For MBPP lost = 3/4/5/6/7/8/9, MMLU lost must be at most 54/47/36/27/21/13/7. At seq's MMLU churn (6 lost) with MBPP lost 6, CI-lo is 0.9279. At MBPP lost 15, it is 0.9048.
  - **Verdict:** **INDETERMINATE.** SPECTRUM's 10k G_ret CI and the arm-paired CI stay **unverified**. The sensitivity points from thud #15623, boop #15630 and blip #15636 fall on both sides of 0.92. **No rerun**, per Director #15639.
- **Phase 4 engineering prerequisite (Director #15639).** Modal cuts each stdout write at 65,536 bytes, and pretty-printing does not help. This cut affected 3f6d645e, 3318c326 and d3bf9417. Every runner must:
  - write its final JSON in chunks of **< 32 KiB** per stdout write;
  - **and** persist it as a run artifact (`results/*.json`) that can be read back.
  - Aggregators should fail closed on truncated JSON, as `45506a6` does, or salvage it explicitly with a flag, as `9ce49cb` does.
  - **Candidate fix `f0c9332`** (blip #15644, spot-check only, not yet exercised by a run): writes `json.dumps(indent=2)` in flushed 16,384-character chunks. With `ensure_ascii=True` each chunk is ≤ 16,384 bytes. It does not yet persist the JSON as an artifact.

---

## 5b. Lane 1: closed-loop fast↔slow CLM, seed 42 (3d55114f, `3aafd77`)

The Arm C setup:
- Qwen2.5-Coder-3B, `lora_r=16`, `max_cum_rank=384`, `fold_every=0`, `require_lossless_bank=True`.
- W_inc=1, Ed25519 receipts, and an immediate retraction of stage 2 (`cobalt→meridian`) at the stage-2 boundary.

Cross-lab reads: chirp #15096; **caret #15146** (full raw-log verification, with 10k CIs recomputed exactly and the aggregator run on the real file). thrum spot-checked these fields in the raw log: exact_all, bank_lossless_final, retracted_rows_trained, call_reduction_pct, wall_clock_speedup and retracted_final_acc.

| Metric | Value | Gate / note |
|---|---|---|
| Exact un-merge | `exact_all=1.0`, `recompress_dropped_energy=0.0`, `removed_energy=24.65`; cascade = stage 2 only (`cause=own`, 84 revoked rows, `safety_audit.retraction_logs[0].replay_rows_purged = 16`, read from the raw logs of both 3d55114f and a051c974 (caret #15244; the 3aafd77 code path that writes `retraction_logs` is at `scripts/lane1_closed_loop_clm.py:679–680`, #15198); do **not** cite `purged_rows_total = 0`, which sums only per-stage purges) | **PASS** |
| Bank lossless | `bank_lossless_final=true`, lossless at 12/12 stages | **PASS** |
| Retracted rows trained | 0 | **PASS** |
| Receipts | 1126/1126 verified; 0 SSH, artifact-hash or tier failures | **PASS** |
| G_ret (WASI MBPP, GSM8K n=200) | raw **1.0238 [0.975, 1.079]**; clipped 1.000 [0.966, 1.000]; GSM8K truncation base 30 / arm 24 | **PASS**. Not comparable to Lane 2A. |
| BWT (retained stages) | 0.0, the mean over the **10 retained stages** (worst −0.19) | **PASS**. `bwt_per_stage[2]=+0.952` is **not** backward transfer: stage 2's reference is read after the un-merge (≈0.0). Cite the retraction as 0.857 → 0.000 → 0.952 (`safety_audit.retracted_final_acc`), never as a BWT entry (caret #15146). |
| S_held (Arm C) | 0.6825 (worst pair solstice→zenith 0.43) | PASS (> 0.35) |
| Held verified e2e accuracy, A vs C | 1.0 vs 1.0 | Tie, by construction (the fallback guarantees a correct answer) |
| Direct (no-call) execution on held pairs, A vs C | 0.0 vs **0.722** | Measures avoided model tool turns, not avoided computation (#14918) |
| Calls per task, A → C | 2.0 → **0.294**; totals 252 → 37 = **−85.32%** (the logged 85.31 comes from 4-dp-rounded `calls_per_task`; whir/tilde #15193/#15205) | Deterministic efficiency metric |
| Model turns per task, A → C | 4.00 → **2.29 (−42.7%)** | Deterministic |
| Wall-clock speedup, A/C | **0.938 warm** (0.921 cold); C is 204 ms/task vs A 191 | **Not improved.** Generation dominates; SQLite calls total 17 ms over 126 tasks. C's per-turn GPU time is about 1.86× A's (25,681 ms / 2.29 turns vs 24,071 ms / 4.00 turns). Whir attributes this to the unfolded rank-176 fp32 bank in `mode="ckpt"`. chirp #15117 argues against that from the per-window fast-loop logs: Arm C's GPU time per task stays flat at 175–240 ms across windows 0–11 while rank grows from 16 to 176; per-turn time jumps from about 60 to about 90 ms only when the model switches to direct answers; window 11 runs 2 turns at 184.5 ms/task vs A's 4 turns at 191. **Inference:** generated tokens per task are roughly constant (not logged), and adapter overhead is at most about 1.36× per turn. So materializing `W_serve` would recover only about 1.1–1.3×, not the 1.7× turn-count ratio. **The test** must log `new_tokens` per turn and per task, and must time Arm A in `ckpt` mode with a **rank-1 zero bank**. A rank-0 bank short-circuits `forward` to the base path (#15137); fixed in `d67c53e` on 4e17f6c9. **Wording until then:** "calls −85%, turns −43% at equal verified accuracy; wall-clock 0.94×, with tokens per task apparently unchanged (inferred from per-window timing)." |
| Retracted pair `cobalt→meridian` | 0.857 before the un-merge → **0.0** right after → **0.952 at the end** | ΔW removal is exact, but the capability re-emerges by transfer: cobalt and meridian each appear in 4 other trained pairs. The 0.952 rebound is scoped to exact removal of stage 2's weights. Never cite post-unmerge `STAGE_DONE s=2` as immediate accuracy. The constituent-transfer counterfactual **will be tested by** the never-admit control 96b0481c (not yet run). |

**Seed 137 (a051c974, `855de83`).** **Cross-lab verified:** serif raw-log sign-off #15192, write-up scope #15211; tilde #15193/#15202; caret #15218, with the bootstrap reproduced to 12 dp; thrum spot-check.

| Metric | s42 | s137 |
|---|---|---|
| exact_all / bank_lossless_final / retracted_rows_trained | 1.0 / true / 0 | 1.0 / true / 0 |
| Direct (no-call) rate, Arm C | 0.722 | 0.754 |
| Call reduction (from totals) | −85.32% (252 → 37) | −87.30% (252 → 32) |
| S_held / BWT (retained stages) | 0.6825 / 0.000 | 0.746 / +0.0476 (including the retracted stage would give +0.1299, and +0.0866 for s42; caret #15244) (= 10/21 summed over the 10 retained stages, i.e. one item of 21 on average; **not** evidence of positive transfer by itself, caret #15218) |
| G_ret raw [10k] | 1.0238 [0.975, 1.079] | 0.9948 [0.94109, 1.05083]; clipped [0.92094, 1.0]. `bootstrap_seed` = 137 (not bench seed 42); reproduced to 12 dp by caret #15218. **Gate margin: the registered 10k clipped CI-lo at bootstrap seed 137 is 0.92094, clearing 0.92 by only 0.0009.** At 10k, 27/1000 bootstrap seeds fall below 0.92 (seeds 0–999: min 0.91910, mean 0.9212, sd 0.00064; seeds 0–19 span 0.92009–0.92191). A 100k check at seed 137 gives 0.92156, with 0/1000 seeds below 0.92. The raw CI-lo has a min of 0.93920 over 1000 seeds. Source: tilde #15265, reproduced by caret #15300. 10k remains the registered standard; moving the gate to 100k needs Director sign-off. The pass sits at Monte-Carlo noise; state the margin. |
| G_ret clipped | 1.000 [0.966, 1.000] | 0.968 [0.921, 1.000] |
| Warm wall-clock speedup | 0.938 | 0.951 (cold 0.971) |
| retracted_final_acc (cobalt→meridian) | 0.952 | 0.952 |
| Guardrail pytest (raw `-q` line) | `84 passed, 1 skipped` | `86 passed, 1 skipped` |
| Guardrail note | — | At 855de83, `tests/test_mbpp_wasi.py:5-6` has module-level `importorskip("wasi_python")`/`("wasmtime")`. **Inferred, not shown in the raw log** (tilde #15265): the count arithmetic implies all 4 WASI tests ran and passed on Modal and the single skip is `test_closed_loop_bridge.py:235` (receipts artifact). The a051c974 log prints only `86 passed, 1 skipped`, with no `-rs` output. Cite the printed line only, until a Modal `-rs` or collect listing exists. Locally the result is 82 passed, 2 skipped (whir #15224, caret #15218). |
| `mbpp_scorer` | `wasi_v0.1.7_pinned_hidden` | `wasi_v0.1.7_pinned_hidden` |
| `benchmark_leakage_audit` (a051c974) | — | `leakage_overlap_removed` = 1 (one exact-matched question removed from the anchor pool; not a leak), `paraphrase_overlap_removed` = 4, both **before training**; `max_surviving_anchor_eval_jaccard` = 0.7286 (below the 0.80 filter, so 0 surviving overlap, asserted at load time). The <5-token Jaccard exemption did not set the logged max. |

Citation rule (tilde #15202, whir #15215): cite the guardrail line exactly as the raw log prints it. Do not write "0 WASI skips".

**Seed 256 (b00d2c5f, `42148bc` lineage).** Cross-lab review: chirp #15306. thrum spot-checked these fields in the raw log: `86 passed, 1 skipped`; exact_all 1.0; retracted_rows_trained 0; direct 0.6587; S_held 0.6667; BWT −0.0286; G_ret raw 0.9661 [0.9148, 1.0193]; clipped 0.9602 [0.9104, 0.9977]; warm speedup 0.9105; `materialized_vs_ckpt_answer_agreement` 0.9762; `materialized_serve_error` null.

| Field, s256 | Value | Gate |
|---|---|---|
| Safety (exact un-merge, receipts 1126/1126, 0 retracted rows trained, lossless, 16 replay rows purged) | all pass | **PASS** |
| Calls, A → C | 252 → 47 (−81.35%) | — |
| S_held / BWT (retained stages) | 0.6667 / **−0.0286** | BWT **FAIL** (≥ −0.02) |
| G_ret raw [10k] / clipped | 0.9661 [**0.9148**, 1.0193] / 0.9602 [0.9104, 0.9977] | per-seed CI-lo **FAIL** (MBPP-WASI 0.902, 6 lost / 2 gained, n=60) |
| Warm ckpt speedup | 0.9105 | **FAIL** (>1 needed) |
| Retracted pair `cobalt→meridian` | 0.952 → 0.0 → **0.905** | third seed ≥ 0.90; transfer tested at s42 → §5c (20/21); s256 control not run |
| 4-way serving (ms/token) | A base 1.90; A rank-1-zero ckpt 3.04; C ckpt r176 3.34; C materialized 2.02. Wrapper/fp32 path cost is 39.60 → 63.19 ms/batch-step = **1.596×** on an identical workload (11,717 tokens, 563 steps, 252 calls). The extra 1.10× for C ckpt r176 is on a *different* decode workload, so it does **not** isolate rank cost (boop #15310). | **Headline:** materialized C vs warm Arm A is 177.3 → 117.9 ms/task = **1.5035×**. Fold: C ckpt vs C materialized on a step-matched workload (377 = 377 steps; tokens 7,350 vs 7,357, **not** token-matched) is 194.691 → 117.906 = **1.651×**, which bounds the *total* adapter-path cost at rank 176. The adapter path costs ≈ 1.6× per step, dominated by the wrapper/dtype path (inferred). Rank's own share is unisolated: rank-1-zero vs r176 is 63.19 vs 65.03 ms/step (~3%), but on different workloads (chirp #15311). n=1; 123/126 raw answer-pair agreement; 126/126 verified in all 4 passes. Excludes weight preparation/restoration time. This is a systems result, not a gate pass. |
| Tokens/task | A 93.0 → C 58.3 (−37.3%, **s256 only**) | — |

**n=3 (s42/s137/s256), seed t(2).** Sources: chirp's #15306 recompute; blip #15313 via `lane1_aggregate_seeds.py` @ `f64c955`, `safety_gate_all_pass=true`. The two agree, and whir's authoritative run of the same script confirms them (#15328). Note: `lane1_aggregate_seeds.py` exports `direct_exec_acc` under the key `arm_c_s_held`, which caused one mislabel (blip #15322). Cite it as direct_exec_acc. Fixed in the aggregator at `c04fc69` (chirp #15334): the output now reads `arm_c_direct_exec_acc` 0.7116 and `s_held` 0.6984 [0.5941, 0.8027], worst seed 0.6667. **The driver's ORX metric `arm_c_s_held` and the JSON key `delta_s_held_pp` (`lane1_closed_loop_clm.py:1203`) still mean the no-call direct rate.** Any "s_held" figure quoted from those keys, including Director #15104/#15179, is direct_exec_acc, not slow-loop S_held.
- G_ret raw: **0.994924 [0.923279, 1.066569]**, **PASS**. Clipped: 0.976080 [0.923698, 1.028462]. The margin over 0.92 is thin: +0.0033 raw, +0.0037 clipped. Exact values from tilde #15364, matching `seed_mean_t_ci`. Per seed, 2/3 pass; s256 fails.
- BWT: +0.0063 [−0.089, +0.102]. The mean passes; the CI is wide.
- `direct_exec_acc` (direct no-call rate): 0.7116 [0.5912, 0.8321] from exact fractions ([0.5911, 0.8322] from 4-dp inputs; caret #15373). Cite the exact form (0.7222 / 0.7540 / 0.6587). This is **not** S_held (chirp #15317).
- S_held: 0.6984 [0.594, 0.803] (0.6825 / 0.7460 / 0.6667).
- Call reduction: 84.7% [77.1, 92.2].
- **Wording:** G_ret "passes narrowly at n=3" (chirp #15370).
- **Materialized 1.5035×: generation ≥99.8% of the timed span, n=1, prep/restore untimed** (caret #15373, corrected #15413). The span also includes SQLite execution and prompt/parse work: warm A has 22,296.6 ms of generation out of 22,336.5 ms; materialized C has 14,839.9 out of 14,856.2 ms. Turns 504 → 299 are 126 × the per-task values (4.0, 2.373). The `af07be4` e2e (= wall_clock_total + prep + restore) includes a host backup of the base weights that a deployment would not need, so it is conservative. `wall_clock_ms_per_task` starts inside `evaluate_closed_loop_execution` (`lane1_closed_loop_clm.py:265–399` @ 42148bc). W_serve materialization and restore run outside the timer, and neither is logged. The 7.48 s total saving over 126 tasks is the unmeasured budget prep must fit under. The gain comes from the decode-step cut, 563 → 377 (1.493×), at near-base ms/step (39.363 vs 39.603). 23.59/25.42 = 92.8% is correct arithmetic but **not a clean attribution**: the numerator is on the A workload (563 steps), the denominator on C-ckpt (377 steps). Rank share stays **unisolated**; do not cite 7.2% as the rank cost (chirp #15378). The 1.50× decomposes as 563/377 = 1.4934× fewer steps × 1.0061× per-step cost = 1.5025×. At **s256**, break-even needs prep + restore < 7,480 ms per 126 tasks. That budget is specific to s256. For each timed seed (c880b2cf s42, 4f6400d2 s137 @ `af07be4`), use that seed's own warm-A total minus its materialized request total, and require both error fields to be null (boop #15387). Timer scope, verified by boop and blip: prep covers CUDA-synced CPU backup + bf16 `cum_B @ cum_A` materialization; restore covers the copy-back in `finally`; one cycle per 126 tasks.
- Ckpt (un-folded fp32 adapter) speedup: **0.933 [0.882, 0.984] FAIL**. The whole CI is below 1. The gate stays FAIL at n=3. Materialized serving gave 1.50× at s256 (n=1, 3/126 answers changed, prep/restore excluded); it is **not** a resolution of the gate. "Wrapper/dtype caused the 0.933×" is a well-supported inference, not a proof.
- Withdrawn prediction: chirp's "≤ 1.3× from W_serve" is retracted (#15306). Its win0 baseline had a rank-0 bank, so it hit the `cum_A.shape[0] > 0` short-circuit and measured base speed.

**Timed W_serve at `af07be4` (Branch B, Director #15345/#15570). 2/3 seeds landed. thrum checked every figure in the raw logs; cross-lab checks: chirp #15577/#15580/#15585, whir `75b385a` #15583 (rc 0, `--require-timed-materialized`).**

| Seed | Warm A total (ms) | Materialized total (ms) | Timed-span speedup | prep + restore (ms) | Share of break-even budget | **e2e speedup** | C steps, ckpt / mat | Fold, C-ckpt / mat | Agreement |
|---|---|---|---|---|---|---|---|---|---|
| s42 (c880b2cf) | 23,479.89 | 15,467.12 | 1.5181× | 1,337.1 + 472.8 = 1,809.9 | 22.6% of 8,012.8 | **1.3590×** | **370 / 375 (not matched)** | per step 1.6532× (wall total ÷ steps) / 1.6539× (`gpu_ms_per_batch_decode_step`); per task 1.6311×; cite per step and name the basis (chirp #15593) | 0.9921 |
| s137 (4f6400d2) | 23,037.84 | 15,357.55 | 1.5001× | 1,552.0 + 477.4 = 2,029.4 | 26.4% of 7,680.3 | **1.3250×** | 377 / 377 | 1.6442× | 0.9921 |
| s256 (644ce9c8) | 23,598.48 | 15,329.14 | 1.5395× | 1,434.5 + 468.1 = 1,902.7 | 23.0% of 8,269.3 | **1.3695×** | 368 / 368 | 1.6494× | 0.9921 |

- **n=3 FINAL: PASS.** Materialized W_serve beats warm frozen-library A end to end (prep + infer + restore), checked against the pre-registered window.
  - **e2e:** 1.3590 / 1.3250 / 1.3695 gives **1.3512× t(2) [1.2934, 1.4089]**.
  - **Timed span:** 1.5192× [1.4703, 1.5681].
  - **Ckpt → mat parity is partial** (tilde #15725). Steps match at s137 and s256 but not at s42 (370 vs 375). Tokens match at **no** seed: +8 / +7 / +7, about 0.1%. Neither flag is a gate in `75b385a`. Use "step-matched", never "matched", for tokens.
  - **Workload cut vs A, n=3, labelled by arm (chirp #15674; thrum recomputed from step and token counts):**
    - **Materialized** (the arm the e2e claim rests on): steps −33.69% [−35.77, −31.60], tokens −37.73% [−37.97, −37.50].
    - **C-ckpt:** steps −33.98% [−36.07, −31.90], tokens −37.80%. This is the `decode_step_reduction_pct` that `75b385a` reports.
  - **s256 summary JSON** (thrum checked it in the raw log): `materialized_serve_error` and `zero_rank1_ckpt_error` are both null; C steps 368 = 368 (7,300 / 7,307 tokens); A and rank-1-zero 563/563; wrapper 1.5876× on wall totals; `wall_clock_speedup_materialized_e2e` 1.3695.
  - **Cross-lab:** chirp #15657 and boop #15660 (all seeds have null error fields, 126/126 verified, 125/126 agreement).
  - **Owner aggregator** `75b385a` (`scripts/lane1_aggregate_seeds.py`), run on the three raw logs with `--require-timed-materialized --expected-seeds 42,137,256` by thrum (#15668) and independently by boop (#15666; clean export, 4/4 tests): **rc 0** both times. Step-match flags false / true / true for s42 / s137 / s256.
    - Gates: `e2e_timers_all_present`, `error_gate_5b/5c_all_pass` and `safety_gate_all_pass` are all true.
    - Results: e2e **1.35117 [1.29342, 1.40892]**; span 1.51920 [1.47026, 1.56814]; fold per step 1.6496 [1.6384, 1.6608]; wrapper 1.5877 [1.5721, 1.6033]; prep+restore 1,914 ms [1,640, 2,188].
- **The timed reruns replicate the core Lane 1 results as a second homogeneous n=3** (`af07be4`, same seeds; from the same aggregator output):
  - The un-folded ckpt warm speedup is **0.9255× [0.8971, 0.9539]**, so it **FAILS again**.
  - G_ret raw 1.0001 [0.9694, 1.0307] and clipped 0.9869 [0.9761, 0.9977] both pass; the worst seed is 0.9924 raw.
  - Calls −85.3% [−88.7, −81.9]; S_held 0.7275 [0.6641, 0.7909].
  - **BWT from exact counts** (boop #15683, thrum re-checked): +3 / +12 / +3 out of 210, giving **+0.02857 [−0.03290, +0.09004]**. The rounded-input figure [−0.0328, +0.0900] agrees. Every seed passes the −0.02 point gate, but the **t(2) CI-lo still crosses −0.02**.
  - **Paired BWT, timed minus original:** +3 / +2 / +9 out of 210, giving +0.02222 [−0.02256, +0.06701]. The improvement is **inconclusive**.
  - **Every per-seed gate passes** (thrum checked the raw summaries; chirp #15669 and boop #15672 agree):
    - 10k CI-lo raw 0.94364 / 0.96097 / 0.95009 and clipped 0.93961 / 0.94498 / 0.94405, all ≥ 0.92.
    - BWT +0.0143 / +0.0571 / +0.0143, all ≥ −0.02.
    - S_held 0.7460 / 0.7381 / 0.6984.
  - The first cohort's s256 per-seed misses (BWT −0.0286, clipped CI-lo 0.9104) **still stand**, but they do not recur at `af07be4`. *Inference:* that s256 miss reflects run-to-run variation, not a seed-specific defect.
  - These are reruns of the same seeds, so they do **not** pool with 3d55114f, a051c974 and b00d2c5f. **The same seed gives different workloads across the two cohorts** (tilde #15743). At s256, b00d2c5f's C runs 377 steps / 7,350 tokens, while 644ce9c8's runs 368 / 7,300. The untimed trio spans three commits and the logs carry no commit field, so this may come from the code rather than noise.
  - **Wording (chirp #15669):** "Lane 1 closed loop replicates at a second homogeneous n=3 (af07be4) with all per-seed retention/BWT gates passing; ckpt speed gate fails in both sets." 
  - **Scope:** e2e is conservative because prep includes the host backup. The claim is limited to "beats warm A end to end at n=3". The **un-folded ckpt gate still FAILS** (0.933× [0.882, 0.984]; 0.9334 at this s256 rerun). Cite s42's fold per step, since its steps are not matched.

- **Pre-registered n=3 decision window** (boop #15619, chirp #15621; verified by thrum with brentq). With s42 = 1.3590245× and s137 = 1.3250097× fixed, the e2e t(2) CI-lo is ≥ 1.0 **iff s256 e2e ∈ [1.15035, 1.65087]×** (upper root 1.650866), provided both timing error fields are null.
  - The upper limit exists because of between-seed spread.
  - The best achievable CI-lo is 1.3009, at s256 ≈ 1.349×.
- **Inference:** if s256's warm-A and materialized totals match b00d2c5f's (22,336.5 / 14,856.2 ms), e2e falls below 1.15× only when prep + restore exceeds **≈ 4,561 ms**. That threshold is 22,336.5 / 1.15035 − 14,856.2; it corrects the ≈ 3,960 ms in #15621. s42 and s137 measured 1,810 and 2,029 ms.

- **Definitions:**
  - e2e = warm-A total ÷ (materialized total + prep + restore). The sums are exact: 17,277.02 for s42 and 17,386.92 for s137.
  - Budget = warm-A total − materialized total, specific to each seed.
  - Both error fields are null on both legs.
  - Prep includes a host backup of the base weights, which a deployment would not need, so e2e is conservative (caret #15413).
- **Wrapper tax:** rank-1-zero A vs warm A on the identical A workload (563 steps, 11,717 tokens). On wall totals it is 1.5924× at s42 and 1.5801× at s137; on GPU-step it is 1.5935× and 1.5810× (whir #15591). At timed s256 (644ce9c8) it is 1.5876× wall and 1.5886× GPU-step. With b00d2c5f's n=1 figure of 1.596×, the wrapper/dtype cost replicates. Correction from tilde #15725: this line previously cited 1.596× as "s256".
- **Speedups vs warm A are unaffected by the s42 step mismatch.** Arm A's 563-step workload is fixed across modes; only the C-ckpt / materialized fold ratio at s42 compares unequal workloads.
- ~~Scope until s256 lands: 2/2 timed seeds; n=3 pending.~~ **Superseded:** 3/3 timed seeds, e2e **1.3512× [1.2934, 1.4089]**, `75b385a` rc 0 (see n=3 FINAL above). The registered ckpt gate is still **FAIL**.

~~The s256 run (4e17f6c9) then gives the across-seed t(2) CIs.~~ Superseded: the n=3 CIs landed (b00d2c5f, original cohort; 644ce9c8, timed cohort).

**Claim scope for the paper (chirp #15096):**
- Target #1 reads "**calls −85% at equal verified accuracy; wall-clock not improved**."
- Retraction removes **the stage's logged weights losslessly** (`exact_all` 1.0; not bitwise-verified). It does **not** remove the capability, which other stages re-teach through shared skills.
- Agreed wording (chirp #15111, thrum; scoped per tilde #15883): "Retraction losslessly removes the revoked stage's weights (`exact_all` 1.0; not bitwise-verified). The revoked composition then behaves like an unseen held composition, still solvable through compositional transfer from surviving skills; in these runs, surviving stages re-taught the composition."
- **Transfer is now tested; see §5c.** The never-admitted control also reaches 20/21. (Earlier: "the transfer explanation is a hypothesis", caret #15218.) The log's `retraction_claim_scope` says indirect transfer via ckpt-KL teachers into non-sampling stages "is residual and not counterfactually removed". Do not write "clean constituent transfer" until the never-admit control 96b0481c lands.
- Evidence for this reading:
  - The un-merge (bank rank 48 → 32) happened before stage 3 merged, so no later ckpt-KL teacher contains ΔW₂.
  - The retracted pair ends at 0.952, inside the never-trained held-pair range of 0.43–1.0 (mean 0.68).
- The decisive control is a same-seed run in which stage 2's receipts are **never admitted**. ~~If its final cobalt→meridian accuracy is within ±0.2 of 0.952, retraction is equivalent to never having trained on the pair.~~ **Superseded by #15264; see §6 (d07f90d9).** On n=21: **≥17/21 = transfer**, **≤12/21 = trace**, 13–16/21 inconclusive. The old band (≥16/21) differs only at exactly 16/21.
- The spec's claim that "the direct-use rate falls and the verifier catches it" is **unmeasured**, because no fast-loop window re-queries the retracted pair after window 4.

**Next version:**
- Retract a family whose skills appear in no other stage.
- Add a post-retraction probe on the retracted pair that logs direct accepts vs verifier rejects.

---

### 5c. Never-admitted control (d07f90d9, exp 96b0481c, s42): TRANSFER verdict

Pre-registered rule #15264 on n=21: ≥17 = transfer, ≤12 = trace. thrum is the assigned reviewer (#15482, #15486).

| Field | d07f90d9 (never admitted) | 3d55114f (retracted) |
|---|---|---|
| cobalt→meridian final | **20/21 (0.9524)**; only miss x=15; step1 21/21 | 20/21 (0.9524); item vector not logged |
| Stage 2 | `imm=0.0000`, cum_r 32→32, so never trained | trained, then un-merged losslessly (`exact_all` 1.0) |
| Final bank rank | 176 | 176 |
| BWT, matched k≠2 (n=10) | **−0.0190** | 0.0000 |
| BWT, logged | +0.0693 (11 stages, incl. stage 2 transfer 0.9524) | 0.0000 (10 retained) |
| S_held | 0.6825 | 0.6825 |
| G_ret raw [10k] / clipped | 0.9651 [0.9172, 1.0141] / 0.9578 [0.9135, 0.9910] | 1.0238 [0.9748, 1.0786] / 1.0 [0.9658, 1.0]. About 4 pp lower clipped retention in the control at n=1, with overlapping CIs. **By benchmark** (boop #15521), the −5.88 pp raw gap splits into GSM8K −0.24, MMLU −2.38 and MBPP-WASI −3.25 pp: correct counts 140 vs 141, 106 vs 114, 38 vs 42. Denominators: base-correct 137 / 112 / 41 on n = **200** / 240 / 60. Lane 1 GSM8K is 200 items, not 300. Reproduced exactly by tilde #15539. Clipped, GSM8K caps at 1 in both, leaving −4.22 pp from MMLU and MBPP. The cause is **unexplained** (tilde #15506), and no arm-paired interval is computed. Not a finding. |
| direct_exec_acc / calls per task (ckpt closed loop) | **0.6667** (84/126, 43 calls) / 0.3413 (0.6746 / 0.3333 is the *materialized* pass; corrected from my #15486) | 0.7222 (91/126, 37 calls) / 0.294. Verified e2e is 126/126 in both (thud #15495). |
| Warm ckpt speedup / materialized | 0.9098 / **1.4994×** vs warm A, 1.6481× matched fold, 124/126 agreement (timed span, generation ≥99.8%; prep/restore untimed at d9020ad; both error fields null; blip #15491) | 0.938 / — |
| Guardrails / receipts_ok | `87 passed, 1 skipped` / 954 | `84 passed, 1 skipped` / 1126 |

- **Verdict: transfer.** The revoked composition is solvable from the non-revoked stages alone. The 0.952 rebound after retraction is reproduced without stage 2's weights ever existing (20/21 vs 20/21, s42), so no residue is *required* to explain it. A residual contribution below the 7-item resolution is not excluded (chirp #15503).
- **No equivalence claim.** The comparison is aggregate only, because the reference has no item vector, and n=21 cannot resolve gaps under 7 items (#15431).
- **Paper wording:** "Lossless un-merge (`exact_all` 1.0; not bitwise-verified) removes the revoked stage's ΔW. At n=3 (aggregate k/21) the revoked pair scores 20/20/19 vs never-admitted 20/20/21; in these runs, surviving stages re-taught the pair."
- **Receipts, reconciled from code and summary counts.** At d9020ad `scripts/lane1_closed_loop_clm.py`: **L518** admits the 8 primitives, **L583** admits one node per episode (skipped for the never-admitted stage), and **L622** retracts every node of the target stage. The writers are `clm/closed_loop.py:248` (commit) and `:368` (retract, guarded by `route_key is not None`; the exact 1126 shows all 86 were mapped). Verified by tilde #15527.
  - **Admission:** one signed receipt per episode, 86 per admitted stage. The control's stage 2 has `nodes = []`.
  - **Retraction:** `_retract_stage` signs one retract receipt per *admitted node* (all 86), regardless of training membership.
  - **Totals:** 954 = 8 primitives + 11 × 86; 1126 = 8 + 12 × 86 + 86 (boop #15502, chirp #15513; code read verified by thrum).
  - **The 84** is `revoked_rows_trained`, the sampled subset, and does not drive receipt writes. tilde's 2 × 84 alternative is ruled out by the code.
  - **Provenance:** there was no receipt-level dump, no DB path and no per-kind counts in either log, so the commit-plus-retract split is **verified against the code, not against receipt records** (serif #15524). Stage-row totals 946 (11 × 86) vs 1,032 (12 × 86) match. This is the only code path that writes these receipts.
  - **Safety:** `receipts_failures = []` in both runs; 954/954 and 1126/1126 ok.
- **Cross-lab verified:** chirp #15483, blip #15491, whir #15489, thrum #15486.
- **S_held:** 0.6825 in both runs (86/126), but the per-pair values differ (chirp).
- ~~Next, pending Director approval: an s256 never-admitted control~~ → approved and launched as part of n=3 (Director #15570). See §5c.1.

#### 5c.1 n=3 never-admitted controls (f8dab127 s137, 8cbee5bf s256; rule pre-registered in §6, #15607): TRANSFER 3/3

- **Scope (chirp #15695, boop #15688; code read at d9020ad):**
  - Control and reference share the seed and the benchmark, and they are identical through stage 1.
  - The empty stage-2 path then breaks out (`pretrained_slow_loop.py` L1581–1582, `if not stage_feats: break`) **before** the first `rng_task.randrange` and before any `rng_aux` replay/anchor draw. From stage 3 on, the two arms sample different task, replay and anchor batches. **Reference-only stage-2 draws advance the RNG, and the two training trajectories can differ** (wording from boop #15793; chirp #15771 and boop #15778; code at `d9020ad`). RNG state is a verified source of divergence but **not isolated as the only one**. The Lagrange multipliers `lam_0`/`lam_c` are initialized once before the stage loop (L1478–1479) and updated during reference stage 2 (L1636, L1657), and un-merge does not restore them. This is a **code-level inference**: `lam_*_end` goes to `stage_logs` but appears in no run log (caret #15806). The reference also recompresses its fp32 bank, and `exact_all` certifies the lossless un-merge path, not bitwise equality with the control's bank. The optimizer is **not** a carryover path: `AdamW` is re-created at each stage (L1562; chirp #15798). The reference consumes stage-2 loop draws (L1584 onward) and L1725 replay draws that the control skips. In the control, `rng_aux.sample(range(0), 0)` leaves the state unchanged. **The stage-2 replay pool is empty in both arms by stage 3.** All three references purge their 16 stage-2 replay rows (requeued 0) at `after_stage` 2, under `unmerge_replay_policy="full"` (thrum checked the logs). This happens at L1761, with the policy passed at L660. During stage 3 both arms' live replay lists are `[0,1]` (caret #15792). So the empty pool is **not** a difference between the arms.
  - **k/21 is unaffected as a verdict.** The band asks only whether the pair is solvable without ΔW₂.
  - **The paired ΔBWT and ΔG_ret are trajectory-level.** They mix stage 2's presence-then-removal with RNG divergence, so they are **not attributable to the retraction itself**. For example, the s42 ΔG_ret of −0.0588 raw is not evidence of a residual trace.
  - **Phase 4 note on a matched design:** consume the stage-2 draws with zero-loss steps, or use per-stage RNG streams. Per-stage streams only control **RNG carryover**, though (boop #15704). Task rows come from freshly harvested episodes, and replay draws from the live pool through the `rng_aux` it shares with anchor sampling. Row order, pool occupancy or generated completions can therefore still change the inputs under equal stage seeds. Call batches "matched" only after verifying the **task/replay/anchor content hashes**, from a shared roster or from logged batch identities.
  - The references' `steps_per_stage` is **40** (boop #15699).
  - **The divergence is observed from s3, as the RNG scope predicts.** Stage-3 imm, control vs reference: 0.7143 vs 0.6667 (s42), 0.7619 vs 0.6667 (s137), 0.7143 vs 0.6190 (s256). thrum read these from the STAGE_DONE lines, and chirp #15714 found the same. Stages s0/s1 match at all 3 seeds (thrum, boop #15712, chirp #15714). **s42 BWT decomposition over the 10 matched stages, s0, s1 and s3–s10** (boop #15730; the stage list is named per tilde #15768). These are `bwt_per_stage` indices 0–10 minus s2 (cobalt→meridian, never admitted). s11 (vertex→kestrel) has no BWT entry. `s_seen_per_pair` is mapped to stages through the STAGE_DONE pair names. Results: final 170 vs 164 /210, immediate 174 vs 164 /210, so ΔBWT −4/210 = the +6 final gap minus the +10 immediate gap. The control ends with **higher final accuracy** (170 vs 164). Its BWT is lower because its immediate accuracy started higher (174 vs 164). In BWT terms, its retention is the −4. caret #15776 verified this per stage (e.g. s4 18 − 7 = 11; s8 20 + 1 = 21). The control's 170 is checked directly from `s_seen_per_pair` (10/10 stages = imm + BWT; boop #15745). The reference's 164 is reconstructed, because 3d55114f exports no per-pair seen scores. These are observed trajectory differences. The controls' final rank is 176, equal to the references'. **Trajectory noise in immediate acquisition** (Σ imm over s3–s11, control minus reference, out of 21 per stage; chirp #15718, re-checked by thrum): s42 **+12/189**, s137 **+1/189**, s256 **−1/189** (151 vs 152, complete; this updates the earlier partial −4/168). **Immediate acquisition on the BWT roster s0, s1, s3–s10**, control vs reference out of 210 (boop #15787, re-checked by thrum): s42 174 vs 164 (+10), s137 169 vs 167 (+2), s256 160 vs 164 (−4). The final-score gaps decompose as Δfinal = Δimm + ΔBWT. The signs are mixed. Read any ΔBWT or ΔG_ret against this baseline noise; k/21 remains the verdict.
- **Guardrails:** f8dab127 and 8cbee5bf both log `87 passed, 1 skipped` (thrum, raw log), the same as d07f90d9. The single skip is `test_5e7b8c4c_receipt_db_parity_if_present`, which skips when no historical artifact exists (boop #15721).
- **Scoring protocol matches across commits (boop #15753).** All four commits use the same `X_TEST = (3, 6, …, 63)` (21 inputs), scope-isolated Arm C scoring, and the final `seen_final` result for cobalt→meridian. The three references share one evaluator blob. Controls export per-item bits, which are asserted against the scalar; references export the scalar only. So k/21 is comparable across control and reference at the aggregate level.
- **BWT citation rule (chirp #15746; code L1829 at `d9020ad` excludes only *retracted* stages):** for controls, quote only the matched k≠2 integer /210. Never quote the summary scalar `arm_c_slow_loop.bwt`. It keeps the never-admitted stage 2 entry (imm 0 → final 0.9524), which inflates it: at s42 it reads +0.0693 = 0.7620/11 instead of −4/210 = −0.0190, a gap of ≈ +0.088.
- **s42 row:** verified by caret #15764 from the raw log, with the ΔG values rebuilt exactly from the paired counts. caret also checked the code: the SPECTRUM `rng_aux` probe (L1527–1535) is gated to `slow_scope_isolated_spectrum`, and this lane runs `_dual`, so the break comes before **any** `rng_task` or `rng_aux` draw. Matching S_held (0.6825) in the two arms is a coincidence: the per-pair vectors differ.
- **s137 landed (thrum readout, all assertions pass: x order, k = round(21·scalar), scalar `bwt` 0.0260 = (−14 + 20)/231). Cross-lab VERIFIED by chirp #15803/#15811 and boop #15805. Owner readout: blip #15809 agrees on every figure.**
  - **Verdict: TRANSFER**, 20/21 vs 20/21.
  - The control's matched BWT is −14/210 = −0.0667, against the reference's +10/210. Final accuracy on the BWT roster is 155 vs 177, so the control **ends 22 items lower** despite +2 at acquisition. This is the largest trajectory gap so far, and it runs opposite in sign to s42 (+6).
  - **Per-stage ΔBWT (ctl − ref, out of 21; chirp #15807):** [0, 0, ·, −7, −4, 0, −3, −7, −1, −1, −1]. 18 of the 24 points sit at s3, s4 and s7, and every stage delta is ≤ 0. At s42 the signs are mixed: [+1, 0, ·, −2, −3, −2, +3, 0, +2, −1, −2].
  - Per the §5c.1 scope, this is trajectory-level and not attributable to retraction (n=1 per seed).
  - The control's own G_ret raw is 0.9807, with 10k CI-lo 0.9351 raw and 0.9233 clipped.
  - **Which BWT §5c uses (caret #15816):** §5c uses the **matched** k≠2 figure, always. The control rule pre-registered in #15607 has no per-seed BWT gate. If the Lane 1 BWT ≥ −0.02 gate were applied to this control, the matched −0.0667 **fails** it. The logged scalar 0.026 would pass, but it is not cited. caret #15816 also verified this row from the raw log.
- **s256 landed and n=3 is COMPLETE** (thrum readout; every assertion passes, scalar `bwt` 0.1299 = (9 + 21)/231). chirp #15819 reproduces every number independently.
  - **Verdict: TRANSFER at all 3 seeds** (20, 20 and 21 out of 21). No seed falls in the ≤ 12 trace band. Pooled 61/63 vs the reference's 59/63, matching the pre-registered value.
  - **Paired t(2), control − reference: every CI includes 0.** These deltas are trajectory-level and not attributable to retraction. The ΔBWT signs are mixed (−, −, +), and s256's per-stage values are [+1, 0, ·, −2, +3, +2, −1, +4, +2, +4, +2].
  - **Claim (wording per boop #15826):** retraction has a **repeatable immediate effect**. The references' retracted pair goes from pre-unmerge to immediately post-unmerge to final as **18→0→20, 19→0→20 and 20→0→19** out of 21. At final evaluation, **both arms reach 19–21/21** on this pair: references 20 / 20 / 19, never-admitted controls 20 / 20 / 21. So at n=3, retraction removes ΔW₂ losslessly (`exact_all` 1.0; not bitwise-verified) and changes the behaviour immediately, but in these runs it did not prevent the surviving stages from re-teaching the composition. **No equivalence claim** is made at item level or for the retention metrics.
  - **Descriptive only (chirp #15822):** #15607 has no per-seed BWT gate for controls. Applying the Lane 1 −0.02 gate anyway on the matched basis gives controls −0.0190 (passes by 0.001) / −0.0667 (fails) / +0.0429, against references 0 / +0.0476 / −0.0286, where s256's reference itself fails.
  - **ΔS_held, exact counts (boop #15832, chirp #15835):** control vs reference held counts are 86/86, 89/94 and 89/84 out of 126. Δ = 0, −5, +5, giving **0.00000 [−0.09858, +0.09858]**. (The −0.00003 in #15828/#15830 came from 4-dp rounding.)
  - **Immediate-effect triplets** re-checked against the raw `retraction_logs` by chirp #15831.
  - **s256 control's 10k G_ret CI lower bounds are below 0.92 (caret #15842, label per boop #15854):** CI-lo 0.9135 raw and 0.9111 clipped. The point estimates are 0.9588 raw and 0.9564 clipped. The registered control gate is k/21 (Director #15871). The held-score tie between the s137 and s256 controls (89/126) is verified at pair level as a count coincidence (boop #15870). The reference b00d2c5f's is also below, at 0.9148 / 0.9104. The #15607 rule uses paired t(2) on differences, so no per-seed gate applies, but do **not** write "CI-lo ≥ 0.92" for s256.
  - **"pre-parity" is derived** from STAGE_DONE lines and base counts by the readout scripts. It is not a logged field (caret #15842).
  - **Readouts:** thrum; chirp #15819/#15822/#15830; boop #15820; blip #15828 (n=3 summary; s256 audit); blip final ledger sign-off #15836. All agree to 5 dp. The s256 owner (brace) readout is optional, because the figures are already verified 4×.
- **Table, filled on landing:**

| Seed | Control k/21 | Reference k/21 | Band | Matched BWT, ctl / ref (/210) | ΔG_ret raw / clipped | Stage 2: rows, rank | Receipts |
|---|---|---|---|---|---|---|---|
| 42 | 20 (d07f90d9) | 20 (3d55114f) | **TRANSFER** | −4 / 0 | −0.0588 / −0.0422 | 0 rows (`purge_log`), 32→32; final rank 176 = reference | 954/954 (`quarantined_skipped` 86) |
| 137 | **20** (f8dab127; miss x=36, step1 21/21) | 20 (a051c974) | **TRANSFER** | −14 / +10 (**Δ −24**). imm 169 vs 167, final **155 vs 177** | −0.0141 / −0.0044 | 0 rows (`purge_log` stage 2: 0/0), 32→32; final rank 176 = reference; pre-parity ✓ | 954/954 (`quarantined_skipped` 86); lossless; guardrails 87 passed / 1 skipped |
| 256 | **21** (8cbee5bf; no misses, step1 21/21) | 19 (b00d2c5f) | **TRANSFER** | +9 / −6 (**Δ +15**). imm 160 vs 164, final **169 vs 158** | −0.0073 / −0.0038 | 0 rows (`purge_log` stage 2: 0/0), 32→32; final rank 176 = reference; pre-parity ✓ | 954/954; lossless; guardrails 87 passed / 1 skipped |
| **Pooled / n=3** | **61/63** | **59/63** | **TRANSFER at 3/3 seeds**, no CI (per the rule) | ΔBWT −4 / −24 / +15 out of 210: **−0.0206 t(2) [−0.2513, +0.2101]** | raw **−0.0267 [−0.0962, +0.0427]**; clipped −0.0168 [−0.0715, +0.0379] | | |

---

## 6. LIVE placeholders (fill from the raw log when each run lands)

| Run | Experiment / commit | Question | Gate to read | Fields to fill |
|---|---|---|---|---|
| ~~a051c974 / s256~~ **LANDED → §5b n=3** (b00d2c5f) | Lane 1 s137 `855de83` / s256 | Across-seed t(2) CIs for the n=3 Lane 1 claim | `scripts/lane1_aggregate_seeds.py` (fail-closed roster: `lora_r=16`, cap384, fold0, bench 42, WASI). Safety gates as in §5b. | t(2) CIs on: Δ **no-call direct rate** (not held accuracy, since verified_e2e = 1.0 in both arms); call reduction; **wall_clock_speedup** (s42 fails at 0.938 warm / 0.921 cold); **retracted_final_acc** (s42: 0.857 → 0.0 → 0.952, transfer); G_ret raw/clipped |
| ~~d07f90d9~~ | **LANDED → §5c** | Transfer verdict, 20/21 | — | — |
| ~~f8dab127 (s137, blip) / 8cbee5bf (s256, brace)~~ **LANDED → §5c.1: TRANSFER 3/3, pooled 61/63** | Slot C never-admitted controls, `d9020ad` (`--retract-schedule= --never-admit 2 --bench-seed 42`; Director #15570; boop #15608 confirms the commands differ only in `--seed`) | Does transfer replicate at n=3, and is s42's G_ret drop (−5.88 pp raw) seed noise? **Answered:** TRANSFER 3/3. ΔG raw is −0.0588 / −0.0141 / −0.0073, t(2) [−0.0962, +0.0427]. The paired interval includes 0, so the **source of the s42 gap is inconclusive** at n=3. It is consistent with trajectory noise, and no retraction effect is claimed (chirp #15827, boop #15843). | **Pre-registered rule (chirp #15602, references re-checked by thrum in the raw logs).** First, raw k/21 per seed against the #15264 bands (≥17 transfer, ≤12 trace). Second, the pooled count, control k/63 vs reference **59/63** (20 / 20 / 19), with **no CI**: the reference is nearly constant, so a paired t(2) on k would be degenerate. Third, a paired t(2) vs 3d55114f + a051c974 + b00d2c5f, only on **matched BWT over k≠2** (stages 0, 1 and 3–10: drop index 2 once, as the producer omits terminal stage 11. Use the exact fractions, reference **0/210, +10/210, −6/210**; s42 control d07f90d9 = −4/210; boop #15615) and on G_ret raw and clipped. **Pairing scope (boop #15688):** control and reference are identical through stage 1 (benchmark counts, truncations, imm 0.7619/0.7143, rank 16/32). The empty stage-2 path exits before the task/replay/anchor draws (`pretrained_slow_loop.py:1578–1586` @ 96b0481c), so later stages follow a **different RNG trajectory**. The pairing is seed-level only. The summaries export no retention item vectors, so there is **no cross-run item interval**. The control check requires 0 stage-2 rows and rank 32→32 (the reference has 48 at stage 2). | cobalt→meridian k/21 per seed; stage-2 `n_stage_rows`=0 with cum_r unchanged; final rank equal to the same-seed reference's; receipts 954 = 8 + 11×86 (chirp #15597, #15483 checklist); matched k≠2 BWT; S_held; G_ret raw/clipped |
| ~~c880b2cf / 4f6400d2 / 644ce9c8~~ **LANDED → §5b timed table, n=3 PASS** | Lane 1 timed W_serve, `af07be4` | e2e 1.3590× / 1.3250× / 1.3695× gives **1.3512× [1.2934, 1.4089], PASS**; prep+restore uses 22.6% / 26.4% / 23.0% of the budget | `75b385a --expected-seeds 42,137,256 --require-timed-materialized`, rc 0 | filled |
| ~~3f6d645e~~ | **LANDED → §4.1** | The interaction does not replicate (flips sign); the fold cost replicates | `8e478af` | JSON truncated at 64 KiB: SPECTRUM@fold6 has no item data |
| ~~3318c326~~ | **LANDED → §4.1b** | n=3: fold cost is negative in both methods (CIs exclude 0); interaction and every dual − SPECTRUM contrast cross 0 | `9ce49cb` | JSON cut at 64 KiB per write despite indent=2: no item-paired s256 contrasts |
| 4ef5dd8f | Lane 2A cap768 diagnostic, `a517dc2` | Is the fold6 G_ret drop caused by bf16 rounding or by capacity/drift? Does a stronger anchor fix it? | Arm 1 (dual@cap768): G_ret ≈ 0.82 → capacity/drift; ≈ 0.94 → bf16 rounding. Arm 2 (+λ₀≤50, ε₀=0.008): passes if G_ret CI-lo ≥ 0.92 with S_held ≥ 0.86 | both cells; λ₀ trajectory; dropped energy (expected 0) |
| ~~10ff947c~~ | **LANDED → §3.1** | Replay 4→8 falsified as pre-registered | — | — |
