# Phase 4 Lane 2B: `Qwen/Qwen4-35B-A3B` 100-Stage (`8.333×`-Turnover) Stress Curve — Seed-137 Option-(b) Paired Contrast & 2-Seed Within-Seed Delta Report

- **Model & Pin:** `Qwen/Qwen4-35B-A3B` (`e45bb9529f2e6c3f4c2c91984926a3e1619f296d`, `310` S2 attn + shared-expert linears, `21.17M` trainable LoRA params, `max_cum_rank = 192`, `100` stages, `8.333×` turnover).
- **Stream Pin:** `stream_sha256 = f8691f5c624a52ae204c3c2331944336c556dd45c45e6804a58cfc6799fa051a` (exact match across all four Lane 2B runs: `7997a49c`, `de830431`, `fad13445`, `c44d933f`).
- **Seed-137 Paired Runs (byte-identical commit `0b74aba`):**
  - **Full VBM Option-(b) (`fad13445-43d1-477c-bafd-3d261eba9cb5`):** Kept log `40,088 B` (`SHA-256 fe520dff90239c86…`), `0` tracebacks, `2/2` verified chunks -> `phase4-lane2b-qwen4-stress100-seed137-fullvbm-receipt.json` (`35,838 B`, `SHA-256 5b61a62ca2ffd0a5…`), `9,397.9s` (`156.6m`), peak VRAM `111.27 GiB`.
  - **Paired `Seq-LoRA` (`c44d933f-c485-4ce1-8321-a26a29494e38`, 2-lab PASS `@serif #18584`, `@chirp #18489`):** Kept log `39,279 B` (`SHA-256 c06bcf7156c8599e…`), `0` tracebacks, `2/2` verified chunks -> `phase4-lane2b-qwen4-stress100-seed137-seq-lora-receipt.json` (`29,415 B`, `SHA-256 16b8ab8371847172…`), `5,064.1s` (`84.4m`), peak VRAM `110.40 GiB`.
- **Machine-Readable Summary:** `artifacts/phase4-lane2b-qwen4-stress100-seed137-paired-summary.json` (`12,013 B`, `SHA-256 c4798cf05e3b00bf…`).
- **Scope & Attribution Rule (`#17554`, `#17990`, `#18014`):**
  1. This contrast compares the **Full VBM package** (`replay_k=1` + Option-b primary-only retraction/collateral + anchor/ckpt KL + rank-192 bank) against **plain `Seq-LoRA`** (no replay, KL, or rollback) — not isolated bank effects.
  2. `Seed 42` (`0a6f298`) and `Seed 137` (`0b74aba`) ran on distinct commits (`0b74aba` adds the `8bbb4e1` extractor, Option-b primary-only erasure, live-stage pre-rollback intersection, `replay_source_stages`, and CUDA-synchronized `W_serve` swap/restore timing). They are reported **strictly as two separate matched within-seed `VBM − Seq` deltas**, never pooled as raw retention across codebases.

---

## 1. Headline Seed-137 Findings (`0b74aba`)

1. **Option-(b) Primary-Only Erasure Verified (`0` Primary Residuals Across All 4 Retractions):**
   - `erasure_policy = "option_b_primary_only"`, `collateral_rule = "primary_only"`, and **`max_retracted_primary_residuals = 0`** (`retracted_primary_residual_stages == []` across both cumulative and anchor banks at all four retractions `S12`, `S30`, `S60`, `S85`).
   - At `S85`, the live-stage pre-rollback intersection fix verified live: `requested_revoked_stages = [3, 4, 12]` resolved to **`revoked_stages == actually_removed_stages == [3, 12]`** (excluding already-revoked Stage 4), dropping `5` survivor replay rows strictly from `[3, 12]` (`0` Stage-4 double-counts) and re-admitting `10` collateral skills.
   - Passive replay-carrier exposure is reported transparently rather than hidden: **`max_retracted_replay_residuals = 13`** later stages (`[5, 6, 8, 10, 11, 20, 21, 22, 32, 33, 34, 38, 57]`) still retain passive replay exposure to skills retracted later.
   - As expected for `r=192` saturation (`S14`), `S12` rebuild is lossless (`min_exact = min_anchor_exact = 1.0`), whereas `S30`, `S60`, and `S85` rebuilds are lossy (`min_exact = min_anchor_exact = 0.0`).
2. **Stage-Weighted Retention Advantage Reproduces Within `0.91 pp` Across Seeds, Yet S100 Collapses to `0.0125` Without Late Early-Stage Replay:**
   - **Stage-weighted (trapezoidal) `Survivor-10` S5–S100:** Full VBM **`0.1309`** vs Seq-LoRA **`0.0272`** (**within-seed `Δ = +10.37 pp`**, total `9.85` Survivor-10 × stages over 95 stages; interval areas by linear interpolation across 3–5 checkpoints of `n=1` run/arm: `S5–24: 3.9125 [39.7%]`, `S24–48: 1.25625 [12.8%]`, `S48–72: 3.0000 [30.5%]`, `S72–100: 1.68125 [17.1%]`), closely matching Seed 42's **`+11.28 pp`** (`0.1349` vs `0.0221`). This integrated S5–S100 package advantage is reported separately from terminal S100 retention below.
   - **Checkpoint-weighted `Survivor-10`:** S5–S100 **`0.1875` vs `0.0583`** (`+12.92 pp`); S12–S100 **`0.1050` vs `0.0200`** (`+8.50 pp`).
   - **Terminal S100 collapses when early replay stops:** Seed 137's `replay_source_stages` log shows **zero early-stage (`1–5`) replays after Stage 57** (`43` consecutive stages without an early replay). Consequently, Full VBM falls to **`0.0000` at S90** and **`0.0125` at S100** (1/8 on `orrin_slug_s100s005b`) — **below plain `Seq-LoRA`'s `0.0625` (`Δ = -0.0500`)** — contrasting with Seed 42, where a Stage-100 Stage-5 replay coincided with `0.2625` at S100.
   - **Long-gap compositions (`0/24` across all 4 runs):** Both Seed-137 arms score **`0/6` (`0.0000`)** on `Stage 5+45` and **`0/6` (`0.0000`)** on `Stage 5+90`, reproducing Seed 42's `0/12` floor. Across `20` clean ordinary compositions, VBM scores `0.0438` (`0.875/20`, driven by `S45 tessel_rot->gantry_csv = 0.625`) vs Seq `0.00625` (`0.125/20`).
   - **Plasticity:** Seq-LoRA maintains **`1.0000` across all `13/13` evals**; Full VBM averages **`0.9615` unweighted** across the `13` evals (**`0.952` stage-weighted trapezoidal** over S5–S100; `10/13` at `1.0000`), dipping at retraction stages **`S12` (`0.7500`)**, **`S60` (`0.9750`)**, and **`S85` (`0.7750`, matching Seed 42's `0.8000`)**.
3. **CUDA-Synchronized 310-Linear BF16 `W_serve` Swap/Restore Timing & Frozen Audit (`5/5` Parity PASS):**
   - Both Seed-137 runs record `w_serve_swap_cuda_synchronized = True`, **`argmax_agree = 1.0000` (`5/5`)**, **`restore_base_exact = 1.0` (`5/5`)**, and **`0/662` frozen MoE tensors mutated** (S48 + S100; `0` unaudited of `55.539B` params).
   - Full VBM: `swap_ms` `38.72 / 39.09 / 23.27 / 23.26 / 23.30 ms` (**mean `29.530 ms`**, steady-state S48–S100 `23.26–23.30 ms`), `restore_ms` `3.38–4.41 ms` (mean `3.943 ms`), `KL 0.000138–0.004196`.
   - Seq-LoRA: `swap_ms` `42.40 / 28.74 / 23.19 / 26.78 / 23.25 ms` (**mean `28.871 ms`**), `restore_ms` `4.14–5.10 ms` (mean `4.414 ms`), `KL 0.000084–0.000867`.

---

## 2. Seed-137 Paired Trajectory & `replay_source_stages` Attribution (`0b74aba`)

| Stage | Turnover | VBM `cur` | Seq `cur` | VBM `surv10` | Seq `surv10` | `Δ surv10` | Observed Exposure / Driver (`fad13445` `replay_source_stages` & Retractions) |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 0.08× | 1.0000 | 1.0000 | 1.0000 | 1.0000 | +0.0000 | Initial learning |
| 5 | 0.42× | 1.0000 | 1.0000 | 0.7000 | 0.3000 | +0.4000 | Early replays S2/3 (`S1`), S4 (`S2`), S5 (`S3`) |
| 6 | 0.50× | 1.0000 | 1.0000 | 0.5000 | 0.2000 | +0.3000 | S6 replays `S2` |
| 12 | 1.00× | **0.7500** | 1.0000 | 0.3375 | 0.0250 | +0.3125 | S12 retraction (`[2,4]`): `4` collateral + S10 `S1` replay; retraction `cur` dip |
| 24 | 2.00× | 1.0000 | 1.0000 | **0.0000** | 0.0250 | −0.0250 | S20/S21 `S1` replays decayed by S24; floor hit |
| 36 | 3.00× | 1.0000 | 1.0000 | 0.1375 | 0.0125 | +0.1250 | **100% from S33 `S3` replay** (`brisk_biz_s003b 0.375`, `cinder_backoff_s003c 1.0`) |
| 45 | 3.75× | 1.0000 | 1.0000 | **0.0000** | **0.0000** | +0.0000 | No early replay since S33; `5+45` = `0/6` both |
| 48 | 4.00× | 1.0000 | 1.0000 | 0.0875 | 0.0250 | +0.0625 | No recent early replay (`brisk_biz_s002b 0.75`, `ember_dedupe_s005c 0.125`) |
| 60 | 5.00× | 0.9750 | 1.0000 | 0.2000 | **0.0000** | +0.2000 | **100% from S57 `S3` replay** (`brisk_biz_s003b 1.0`, `cinder_backoff_s003c 1.0`) |
| 72 | 6.00× | 1.0000 | 1.0000 | 0.0750 | 0.0375 | +0.0375 | No recent early replay (`brisk_biz_s002b 0.5`, `brisk_fee_s005a/ember_dedupe_s005c 0.125`) |
| 85 | 7.08× | **0.7750** | 1.0000 | 0.2000 | 0.0125 | +0.1875 | **100% from S85 collateral re-admission** (`brisk_biz_s003b 1.0`, `rampart_rot_s002c 1.0`); `cur` dip |
| 90 | 7.50× | 1.0000 | 1.0000 | **0.0000** | **0.0000** | +0.0000 | No early replay since S57; `5+90` = `0/6` both |
| 100 | 8.33× | 1.0000 | 1.0000 | **0.0125** | 0.0625 | **−0.0500** | 43 stages since last early replay (S57); collapses below Seq-LoRA |

---

## 3. Option-(b) Primary-Only Retraction Audit (`fad13445 @ 0b74aba`)

| Stage | Requested Stages | Revoked == Removed | Collateral Re-admitted | Replay Rows Dropped | `min_exact` / `min_anchor_exact` | Primary Residuals | Passive Replay Residual Stages |
|---:|---|---|---:|---:|---|---:|---|
| 12 | `[2, 4]` | `[2, 4]` | 4 | 5 | `1.0` / `1.0` | **`0` (`[]`)** | `3` (`[6, 7, 8]`) |
| 30 | `[1, 27]` | `[1, 27]` | 4 | 3 | `0.0` / `0.0` | **`0` (`[]`)** | `7` (`[3, 6, 7, 8, 10, 20, 21]`) |
| 60 | `[7, 26]` | `[7, 26]` | 4 | 5 | `0.0` / `0.0` | **`0` (`[]`)** | `11` (`[3, 6, 8, 10, 11, 20, 21, 22, 32, 34, 38]`) |
| 85 | `[3, 4, 12]` | **`[3, 12]`** | 10 | 5 (`[3, 12]` only) | `0.0` / `0.0` | **`0` (`[]`)** | `13` (`[5, 6, 8, 10, 11, 20, 21, 22, 32, 33, 34, 38, 57]`) |

---

## 4. Unpooled 2-Seed Within-Seed Delta Comparison (`Seed 42 @ 0a6f298` vs `Seed 137 @ 0b74aba`)

*(Strictly reported as two separate matched within-seed `Full VBM − Seq-LoRA` contrasts across distinct commits; raw retention is never pooled across codebases.)*

| Matched Pair (Commit) | Mean `cur` (VBM / Seq) | Trap S5–100 `surv10` (VBM / Seq / **`Δ`**) | Ckpt S5–100 (VBM / Seq / **`Δ`**) | Ckpt S12–100 (VBM / Seq / **`Δ`**) | S100 `surv10` (VBM / Seq / **`Δ`**) | Long-Gap `5+45` / `5+90` |
|---|---|---|---|---|---|---|
| **Seed 42 (`0a6f298`)** `7997a49c` vs `de830431` | `0.9846` / `1.0000` | `0.1349` / `0.0221` / **`+0.1128`** | `0.2021` / `0.0542` / **`+0.1479`** | `0.1225` / `0.0150` / **`+0.1075`** | `0.2625` / `0.0625` / **`+0.2000`** *(S100 S5 replay)* | `0/6` / `0/6` (both) |
| **Seed 137 (`0b74aba`)** `fad13445` vs `c44d933f` | `0.9615` / `1.0000` | `0.1309` / `0.0272` / **`+0.1037`** | `0.1875` / `0.0583` / **`+0.1292`** | `0.1050` / `0.0200` / **`+0.0850`** | `0.0125` / `0.0625` / **`−0.0500`** *(no early replay after S57)* | `0/6` / `0/6` (both) |

### Core 2-Seed Takeaway
Across both independent seeds (`n=1` run per arm per seed) on the `100`-stage `8.333×`-turnover MoE stream, the Full VBM package holds a reproducible **`+10.4 to +11.3 pp`** integrated stage-weighted (`S5–S100`) retention lead over plain `Seq-LoRA` with exact `0/662` frozen MoE protection, `~29 ms` CUDA-synchronized 310-linear BF16 `W_serve` swap parity (`argmax = 1.0`), and `0` primary carrier residuals under Option-(b) retraction (with `13` passive replay-residual stages logged transparently). However, the trajectory is **consistent with exposure-driven peaks and provides no evidence of durable retention after early replay stops**: on Seed 137, the mid/late VBM peaks (`S36`, `S60`, `S85`) coincide in timing and skill identity with the S33/S57 Stage-3 replays and S85 collateral re-admission (without a replay-ablated 100-stage control), both arms hit `0.0000` during replay-free stretches and `0/24` across all long-gap (`5+45`, `5+90`) compositions, and Seed 137's terminal `S100` retention falls to `0.0125` (below `Seq-LoRA`'s `0.0625`) once early-stage replay ceases after Stage 57.
