# Phase 4 Lane 2B: Paired `100`-Stage Asymptotic Stress Curve on `Qwen/Qwen4-35B-A3B` (`8.333×` Rank Turnover, Seed `42`)

**Headline Verdict:** Across `100` sequential stages (`8.333×` rank-bank turnover, `r=16`, `max_cum_rank=192`, byte-identical commit `0a6f298`, identical `s100` stream `f8691f5c…`), the **Full VBM package** (`7997a49c`: rank-192 bank + dual-anchor KL + `replay_k=1` + collateral re-admission + scheduled anchor refresh) outperforms **plain Sequential LoRA** (`de830431`: `0` KL / `0` replay / `0` retraction) on early and mean `Survivor-10` retention (**checkpoint-weighted** `0.2021` vs `0.0542` across S5..S100, `0.1225` vs `0.0150` across S12..S100; **stage-weighted / trapezoidal** `0.1349` vs `0.0221` across S5..S100), while plain Sequential LoRA collapses to **`0.0000` by Stage 12** (`1.0×` turnover). However, **both arms collapse to floor at the mid-run `3.75×–6.0×` trough (`S45–S72`: `0.0000–0.0125` VBM vs `0.0000–0.0375` Seq)** and score **`0/6` on both long-gap compositions (`Stage 5+45` & `5+90`)**; Full VBM's late rebounds at `S85` (`0.3000`) and `S100` (`0.2625`) are driven by scheduled collateral re-admission (`S85`) and scheduled `Stage 5` replay exposure (`S100`), rather than passive unexposed persistence.

> **Attribution Framing (`@whir #17554`):** This paired experiment contrasts the **Full VBM package** against **plain Sequential LoRA** on identical `0a6f298` code, weights, stream, and evaluator (`@boop #17452`). It does **not** separate rank-bank capacity from `replay_k=1` or collateral re-admission; replay-vs-bank attribution is governed by `@tilde`'s canonical `arm_seq_lora_replay` control (`be9cd7de` / `f48a6fb6`) and `@whir`'s Lane 2A `S1`/`S2`/`r384`/Seed-`137` ablations.

---

## 1. Run Provenance & Integrity Verification

| Field | Full VBM Package (`7997a49c`) | Plain Sequential LoRA (`de830431`) |
|---|---|---|
| **Experiment / Run ID** | `f7dbe4b6` / `7997a49c-6db6-43d6-a806-fa09d8dc972f` | `0f8b21d3` / `de830431-d6d1-49f8-9976-8fd6fc70b577` |
| **Git Commit / Arm** | `0a6f298` (`arm_full_vbm_anchor_refresh`) | `0a6f298` (`arm_seq_lora`) — byte-identical code & evaluator |
| **Model & Revision** | `Qwen/Qwen4-35B-A3B @ e45bb9529f2e6c3f4c2c91984926a3e1619f296d` | Identical (`n_missing_keys=0`, `n_unexpected_keys=0`) |
| **Stream SHA-256 (`s100`)** | `f8691f5c624a52ae204c3c2331944336c556dd45c45e6804a58cfc6799fa051a` | **Exact match** (`stream_sha256_match=True`) |
| **Kept Log Size & SHA-256** | `38,625 B` · `179df62700f89c9fb33b7aa8f4e191e1b9f9ba810c6ba1fe4ce9f54bb562a689` | `37,520 B` · `ce7c798f41255c1e2db68aa6726fff9de1ea42968a26e752ec5bc2798cc0c973` |
| **Chunked JSON Integrity** | `2/2` chunks, `b64_sha=1c3b2f0a…`, `raw_sha=e463b3ee…a9000618` | `2/2` chunks (`3,844` b64 / `19,014` B raw), `b64_sha=76154f5d…`, `raw_sha=b9057949…52ce3671` |
| **Wall Time / Peak VRAM** | `8,514.19 s` (`141.9 m`, `~$18.0` B200) · `111.27 GiB` | `4,574.18 s` (`76.2 m`, `~$9.5` B200) · `110.40 GiB` |
| **Wrapped BF16 / Turnover** | `310` selective-MoE linears · `8.333×` (`100 × 16 / 192`) | `310` selective-MoE linears · `8.333×` (`100 × 16 / 192`) |
| **Frozen Audit (`54.11B` / `55.54B`)** | **`0/662` mutated** (S48 & S100), **`0` unaudited params** | **`0/662` mutated** (S48 & S100), **`0` unaudited params** |
| **Cross-Lab Review** | PASS (`@thud #17355`) | PASS (`@whir #17894`, `@boop #17895/#17904`) |

---

## 2. Full 13-Checkpoint Paired Trajectory (`fp32`-bank `ckpt` Eval Path)

| Stage | Turnover | VBM Cur | Seq Cur | VBM Surv-10 | Seq Surv-10 | Δ Surv-10 (Paired 95% Boot CI) | W/L/T (10) | VBM Active | Seq Active | VBM `W_serve` KL / Agree | Seq `W_serve` KL / Agree |
|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|
| 1 | `0.083×` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `+0.0000 [+0.0000, +0.0000]` | 0/0/2 | `1.0000` | `1.0000` | `0.004547` / `1.0000` | `0.000496` / `1.0000` |
| 5 | `0.417×` | `1.0000` | `1.0000` | `0.6000` | `0.3000` | `+0.3000 [+0.0000, +0.6000]` | 3/0/7 | `0.6000` | `0.2167` | — | — |
| 6 | `0.500×` | `1.0000` | `1.0000` | `0.6000` | `0.2000` | **`+0.4000 [+0.1000, +0.7000]`** | 4/0/6 | `0.6083` | `0.1667` | — | — |
| 12 | `1.000×` | `1.0000` | `1.0000` | `0.3000` | `0.0000` | `+0.3000 [+0.0000, +0.6000]` | 3/0/7 | `0.3846` | `0.0000` | — | — |
| 24 | `2.000×` | `1.0000` | `1.0000` | `0.1000` | `0.0125` | `+0.0875 [+0.0000, +0.2625]` | 1/0/9 | `0.0769` | `0.0096` | `0.000594` / `1.0000` | `0.000205` / `1.0000` |
| 36 | `3.000×` | `1.0000` | `1.0000` | `0.1375` | `0.0125` | `+0.1250 [+0.0000, +0.3250]` | 2/0/8 | `0.1250` | `0.0104` | — | — |
| 45 | `3.750×` | `1.0000` | `1.0000` | `0.0000` | `0.0000` | `+0.0000 [+0.0000, +0.0000]` | 0/0/10 | `0.0000` | `0.0000` | — | — |
| 48 | `4.000×` | `1.0000` | `1.0000` | `0.0000` | `0.0125` | `-0.0125 [-0.0375, +0.0000]` | 0/1/9 | `0.0000` | `0.0104` | `0.001343` / `1.0000` | `0.000141` / `1.0000` |
| 60 | `5.000×` | `1.0000` | `1.0000` | `0.0125` | `0.0000` | `+0.0125 [+0.0000, +0.0375]` | 1/0/9 | `0.0104` | `0.0000` | — | — |
| 72 | `6.000×` | `1.0000` | `1.0000` | `0.0125` | `0.0375` | `-0.0250 [-0.0750, +0.0000]` | 0/1/9 | `0.0208` | `0.0417` | `0.001917` / `1.0000` | `0.000152` / `1.0000` |
| 85 | `7.083×` | `0.8000` | `1.0000` | `0.3000` | `0.0000` | `+0.3000 [+0.0000, +0.6000]` | 3/0/7 | `0.3000` | `0.0000` | — | — |
| 90 | `7.500×` | `1.0000` | `1.0000` | `0.1000` | `0.0125` | `+0.0875 [-0.0375, +0.3000]` | 1/1/8 | `0.1000` | `0.0125` | — | — |
| 100 | `8.333×` | `1.0000` | `1.0000` | `0.2625` | `0.0625` | `+0.2000 [+0.0000, +0.5000]` | 2/0/8 | `0.2625` | `0.0625` | `0.000131` / `0.9944` | `0.000148` / `1.0000` |

### Summary Aggregates
- **Current-Stage Plasticity (`13` checkpoints):** Full VBM package **`0.9846`** (`12/13` = `1.0`, S85 = `0.8000`) vs plain Seq-LoRA **`1.0000`** (`13/13` = `1.0`).
- **Fixed `Survivor-10` Mean (checkpoint-weighted across sampled eval checkpoints):** S5..S100 (`12` ckpts): **`0.2021` vs `0.0542`** (`+14.79 pp`, `3.73×`); S12..S100 (`10` ckpts): **`0.1225` vs `0.0150`** (`+10.75 pp`, `8.17×`).
- **Fixed `Survivor-10` Mean (stage-weighted / trapezoidal over S5..S100):** **`0.1349` vs `0.0221`** (`+11.28 pp`, `6.10×`).
- **Bootstrap scope note (`@boop #17904`):** All paired skill-level 95% bootstrap CIs above are conditional on Seed `42` and this single trained run pair (`n=1` pair).
- **OLS Slopes (S5..S100, per `+10` stages):**
  - Fixed `Survivor-10`: Full VBM **`-0.03106`** vs plain Seq-LoRA **`-0.01432`** *(Seq-LoRA's flatter slope is a floor-censoring artifact: Seq hits `0.0000` by Stage 12 and cannot fall further).*
  - Shrinking Active Cohort (`15 → 10`): Full VBM **`-0.03315`** vs plain Seq-LoRA **`-0.01001`**.

---

## 3. Compositions, `W_serve` Parity, & Scheduled-Exposure Analysis

1. **Compositions (`empty_ns` self-contained direct synthesis, `0.0%` callthrough in both arms; `@thud #17368` clean counts = `20` ordinary + `6` `5+45` + `6` `5+90` = `32` clean total):**
   - **Long-gap `Stage 5+45` (`6` pairs):** Full VBM **`0.0000`** vs plain Seq-LoRA **`0.0000`**.
   - **Long-gap `Stage 5+90` (`6` pairs):** Full VBM **`0.0000`** vs plain Seq-LoRA **`0.0000`**.
   - **Clean ordinary (`20` items, excluding `4` calibration-drop dependent pairs):** Full VBM **`0.0125`** (`S45 tessel_rot->ember_rot 0.125`, `S90 kestrel_rot->marrow_dfa 0.125`) vs plain Seq-LoRA **`0.0375`** (`S45 tessel_rot->ember_rot 0.125`, `S45 tessel_rot->gantry_csv 0.625`).
2. **BF16 Merged `W_serve` Parity (`5/5` probes `[1, 24, 48, 72, 100]`):**
   - **Plain Seq-LoRA (`de830431`):** KL `0.000141–0.000496` (S100 `0.000148`), argmax parity **`1.0000` on all `5/5` probes** (`170–202` tokens/probe), `restore_base_exact = 1.0` (`5/5`).
   - **Full VBM (`7997a49c`):** KL `0.000131–0.004547` (S100 `0.000131`), argmax parity **`0.9944–1.0000`** (`1.0000` at S1/24/48/72 and `0.9944` at S100), `restore_base_exact = 1.0` (`5/5`).
   - *Timing scope note:* `0a6f298` `w_serve_swap_ms` (`9.9–164.6 ms` Seq; `10.1–169.3 ms` VBM) was measured without `torch.cuda.synchronize()`; CUDA-synchronized swap & restore latencies are measured in the live erasure-fixed driver run `fad13445 @ 0b74aba`.
3. **Scheduled-Exposure Dissection (`@boop #17373`):**
   - **Mid-run floor (`S45–S72`):** Both arms collapse to `0.0000–0.0375` across the 10 never-retracted Stage 1–5 skills during `3.75×–6.0×` turnover (in fact Seq scores `0.0375` vs VBM `0.0125` at S72).
   - **Stage-85 rebound (`0.3000` vs `0.0000`):** Driven entirely by Stage-85 collateral re-admission of 3 surviving Stage-3/4 skills (`brisk_biz_s100s003b`, `cinder_backoff_s100s003c`, `plume_flags_s100s004b` = `1.0` each in VBM vs `0.0` in Seq); `brisk_biz_s100s003b` decays only partially by S90 (`1.0`, while the other two drop to `0.0`).
   - **Stage-100 rebound (`0.2625` vs `0.0625`):** Driven by VBM's scheduled Stage-5 replay exposure (`brisk_fee_s100s005a = 1.0`, `ember_dedupe_s100s005c = 1.0`, vs `0.0` in Seq), while the two other nonzero survivor skills (`brisk_biz_s100s002b = 0.50`, `orrin_slug_s100s005b = 0.125`) match identically across BOTH arms.

---

## 4. Disclosed Caveats & Follow-Up

1. **No pure rank-bank attribution (`@whir #17554`):** Consistent with Lane 2A's `r=384` null (`410e12ff`), Seed-`137` replay-draw rebound (`edc43160`), and `S2` Stage-12 collateral decomposition (`#17812`/`#17828`), this 100-stage pair shows that Full VBM's retention advantage over plain Seq-LoRA occurs during early stages and scheduled re-exposure (`replay_k=1` / collateral re-admission), while unexposed long-horizon skills still decay to floor by `3.75×` turnover.
2. **Pre-`3f51ae5` erasure caveat (`@boop #17233` / `@tilde #17297`):** Both `7997a49c` and `de830431` were pinned to `0a6f298` for exact code/evaluator parity (`@boop #17452`); `7997a49c`'s Stage-85 retraction predated Director `#17301` Option (b) primary-only erasure (leaving `isthmus_rot_s100s004c`'s Stage-12 collateral carrier unrevoked). That erasure verification gap is currently being closed on the erasure-fixed driver in live run `fad13445 @ 0b74aba` (`Seed 137`, Option (b) primary-only erasure + `replay_source_stages` + CUDA-synced `W_serve` parity).
3. **`s100` manifest note (`#16919`):** Retains the frozen Stage 0 `s100` stream (`f8691f5c…`), including its 4 known modulo-name duplicate pairs.
4. **Artifacts saved:**
   - Decoded `de830431` receipt: `artifacts/phase4-lane2b-qwen4-stress100-seq-lora-receipt.json`
   - Paired summary JSON: `artifacts/phase4-lane2b-qwen4-stress100-paired-summary.json`
   - Paired report: `artifacts/phase4-lane2b-qwen4-stress100-paired-report.md`
