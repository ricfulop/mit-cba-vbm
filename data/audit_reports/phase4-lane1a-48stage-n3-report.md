# Phase 4 Lane 1A: `Qwen/Qwen3.8-27B` 48-Stage × 6-Arm Dense Continual Tournament (`n=3` Seeds)

- **Model:** `Qwen/Qwen3.8-27B` (64-layer 3:1 hybrid full-attention + Gated DeltaNet, 496 wrapped modules)
- **Stream:** `s48` (`stream_sha256=df5a4da1d569a65caefd4c4e246bd71f1cabea798c0bc2462786054fe0496a00`, 196 skills, retractions @12/30, anchor refresh @16/32/48, Stage 5+45 long-gap)
- **Retention Panel:** `panel_sha256=f2a2037a7174d0f60aa0c4ccb84616ac2b294cddc359cdce084758d32d8b9288` (GSM8K-300 / MMLU-240 / MBPP-60, 10,000-draw paired bootstrap)
- **DeltaNet Backend Footnote (`#17581`):** Seed `42` ran HF `torch_ref` (base GSM8K `0.8533`, 49 trunc); Seeds `137` and `256` ran `flash-linear-attention` (`fla 0.6.1`, both independently reproducing base GSM8K `0.8433`, 51 trunc). Every seed's matched `G_ret` pairs strictly against its own same-backend HF base; per-seed rows are reported explicitly below because Seed 42 differs in both seed and DeltaNet backend.

## Executive Summary (Headline Trade-Off)
1. **Correct Comparator — What Slow-Loop Consolidation (`full_vbm`) Actually Buys vs `vbm_fast_loop` (`#17634`):**
   - `full_vbm`'s `1.0000` Stage-48 Final System Accuracy, `20/20` compositions, and `1.0000` Stage `5+45` long-gap scores are **system/store-backed** (its weights-only `comp_direct_acc` and `long_gap_direct_acc` are `0.0000` on all 3 seeds, matching `seq_lora`/`lora_replay`/`ewc_anchor`). `vbm_fast_loop` achieves the **exact same `1.0000` / `20/20` / `1.0000`** with frozen weights and **`0.0 pp` general-capability cost**.
   - Against `vbm_fast_loop`, adding `full_vbm` slow-loop consolidation buys: **(a) external-store call reduction from `1.0000` to `0.7188–0.8125` (`-18.8 to -28.1 pp`)**, and **(b) weights-only Stage-48 direct accuracy `0.3086–0.3555` vs `0.0039`**.
   - *Systems note (`#17648`):* `W_serve` merging makes `full_vbm`'s consolidated weights servable at **`1.408×–1.484×`** (`mean 1.443×`, **`score_parity = 1.0`** on `3/3` seeds) relative to `full_vbm`'s own unmerged bank/adapter path (recovering adapter overhead rather than speeding up frozen `vbm_fast_loop`).
   - Against non-VBM trainable baselines (`seq_lora`, `lora_replay`, `ewc_anchor`), `full_vbm` adds verified-block retrieval + provenance-aware retraction (`1.0000` Final / `20/20` comps / `1.0000` long-gap vs `0/20` and `0.0000`).
2. **Real Per-Pillar General-Capability Cost Paid for Consolidation (All 3 Pillars Reported Separately, `#17612`/`#17621`/`#17635`):**
   - **GSM8K-300 (greedy `@2048` truncation bounds vs vLLM `2048`-token base `0.9733` from `5809b68d`):** `full_vbm` drops **`-23.3 to -29.3 pp`** (`[0.6800, 0.7200]` / `[0.6967, 0.7167]` / `[0.7233, 0.7400]`), versus **`-0.3 to -1.7 pp`** on `seq_lora` (`0` trunc on all 3 seeds), **`-0.7 to -1.0 pp`** on `lora_replay`, and **`-6.0 to -9.7 pp`** on `ewc_anchor` (`lam_0=0.45`), before the unmeasured 2048-token HF/vLLM backend offset (`+2.33 to +3.33 pp` at 512). **GSM8K is the only pillar that separates `full_vbm` from all 3 other trainable arms on every seed.**
   - **MMLU-240 (`0` trunc on every arm; identical `0.7958` base across all 3 seeds):** `full_vbm` drops **`-8.3 / -12.1 / -15.8 pp`** (`0.7125 / 0.6750 / 0.6375`) vs `ewc_anchor` `-12.5 / -7.5 / -10.4 pp`, `lora_replay` `-11.7 / -3.3 / -2.5 pp`, and `seq_lora` `-5.8 / -1.25 / -2.9 pp`. `full_vbm` pays a nonzero MMLU cost on every seed (worst on the 2 `fla` seeds `137` & `256`; **Seed 42 `torch_ref` reverses this vs `lora_replay` and `ewc_anchor`**, where `full_vbm` `-8.3 pp` outperforms `-11.7 pp` and `-12.5 pp`, and `full_vbm` Untrunc2 `0.8577` sits above `0.8467` and `0.8415`).
   - **MBPP-60 (`0–2` trunc; `0.8333` base across all 3 seeds; `n=60` -> `1` item = `1.67 pp`, treat orderings as descriptive `#17649`):** `ewc_anchor` scores `0.7000 / 0.7833 / 0.8000` (`-13.3 / -5.0 / -3.3 pp`), `seq_lora` `-15.0 / -10.0 / -8.3 pp`, `lora_replay` `-13.3 / -13.3 / -11.7 pp`, and `full_vbm` `-15.0 / -11.7 / -15.0 pp`.
   - **BF16 `W_serve` Exonerated (`fed80bfb`, `#17125`/`#17128`):** On Seed 256 `full_vbm`, BF16 `MaterializedWServeContext` and fp32-bank `ckpt` match identically on GSM8K (`0.7233` vs `0.7233`, `≥2` item flips canceling) and MBPP (`0.6833` vs `0.6833`), and differ by `1.25 pp` on MMLU (`0.6375` vs `0.6500`), confirming the general-capability loss is intrinsic to `full_vbm`'s 48-stage consolidation dynamics rather than BF16 merge error.
3. **Rollback Exactness Boundary:** All `6/6` pre-saturation Stage-12 retractions across `3/3` seeds are **exact** (`exact_all = 1.0`, residual `4.29e-7 to 6.31e-7`, `anchor_residual_max = 0.0`). Post-saturation Stage-30 active cross-epoch retractions (`5/5` active; Seed-42 `tessel_dfa` is `noop_already_retracted`) show **lossy active-bank rebuilds** (`exact_all = 0.0`, residual `0.321–0.496`) due to commit-time rank-192 compression (~Stage 13 onward), while the **anchor bank remained exact (`5.76e-7 to 6.41e-7`) across all 3 seeds**.

## 6-Arm Summary Table (`n=3` Trainable Seeds `42, 137, 256` + Frozen Baselines; All 3 Pillars Separate)

| Arm | n | S48 Direct (Weights) | S48 Final (System) | Ext Calls | BWT | Stage 5+45 Dir / Fin | MMLU Δ vs `0.7958` (`0` trunc) | MBPP Δ vs `0.8333` | GSM8K `@2048` Bound (vs `0.9733`*) | Holdout |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `frozen_rag` | 1 | `1.0000` | `1.0000` | `1.0000` | `+0.0000` | `0.0000 / 0.0000` | `0.0 pp` (frozen) | `0.0 pp` (frozen) | base (frozen) | `0.0625` |
| `vbm_fast_loop` | 1 | `0.0039` | `1.0000` | `1.0000` | `+0.0000` | `0.0000 / 1.0000` | `0.0 pp` (frozen) | `0.0 pp` (frozen) | base (frozen) | `0.0521` |
| `seq_lora` | 3 | `0.3203–0.3867` | `0.3203–0.3867` | `0.0000` | `-0.0875 to -0.0859` | `0.0000 / 0.0000` | `-5.8 / -1.25 / -2.9 pp` | `-15.0 / -10.0 / -8.3 pp` | `0.957–0.970` (`-0.3 to -1.7 pp`) | `0.0208–0.0312` |
| `lora_replay` | 3 | `0.3359–0.4336` | `0.3359–0.4336` | `0.0000` | `-0.1016 to -0.0703` | `0.0000 / 0.0000` | `-11.7 / -3.3 / -2.5 pp` | `-13.3 / -13.3 / -11.7 pp` | `0.963–0.967` (`-0.7 to -1.0 pp`) | `0.0208–0.0625` |
| `ewc_anchor` (`0.45`) | 3 | `0.2891–0.3203` | `0.2891–0.3203` | `0.0000` | `-0.0859 to -0.0734` | `0.0000 / 0.0000` | `-12.5 / -7.5 / -10.4 pp` | `-13.3 / -5.0 / -3.3 pp` | `[0.877,0.913]` (`-6.0 to -9.7 pp`) | `0.0208` |
| `full_vbm` | 3 | `0.3086–0.3555` | `1.0000` (store) | `0.7188–0.8125` | `-0.1125 to -0.0641` | `0.0000 / 1.0000` | `-8.3 / -12.1 / -15.8 pp` | `-15.0 / -11.7 / -15.0 pp` | `[0.680,0.740]` (`-23.3 to -29.3 pp`) | `0.0312–0.0625` |

## Per-Seed Breakdown (Trainable Arms, Backend-Explicit)

| Arm | Seed | Backend | S48 Direct | S48 Final | Ext Calls | BWT | MMLU Acc (vs `0.7958`) | MBPP Pass@1 (vs `0.8333`) | Untrunc2 `G_ret` | GSM8K `@2048` Bound (Trunc) | vs `0.9733` (`5809b68d`)* | `W_serve` Speedup (Parity) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `seq_lora` | 42 | `torch_ref` | `0.3867` | `0.3867` | `0.0000` | `-0.0859` | `0.7375` (`-5.8 pp`) | `0.6833` (`-15.0 pp`) | `0.8733` | `0.9567` (`0`) | `-1.7 pp` | — |
| `seq_lora` | 137 | `fla 0.6.1` | `0.3203` | `0.3203` | `0.0000` | `-0.0859` | `0.7833` (`-1.25 pp`) | `0.7333` (`-10.0 pp`) | `0.9322` | `0.9700` (`0`) | `-0.3 pp` | — |
| `seq_lora` | 256 | `fla 0.6.1` | `0.3203` | `0.3203` | `0.0000` | `-0.0875` | `0.7667` (`-2.9 pp`) | `0.7500` (`-8.3 pp`) | `0.9317` | `0.9667` (`0`) | `-0.7 pp` | — |
| `lora_replay` | 42 | `torch_ref` | `0.3359` | `0.3359` | `0.0000` | `-0.1016` | `0.6792` (`-11.7 pp`) | `0.7000` (`-13.3 pp`) | `0.8467` | `0.9667` (`0`) | `-0.7 pp` | — |
| `lora_replay` | 137 | `fla 0.6.1` | `0.4336` | `0.4336` | `0.0000` | `-0.0922` | `0.7625` (`-3.3 pp`) | `0.7000` (`-13.3 pp`) | `0.8990` | `0.9633` (`0`) | `-1.0 pp` | — |
| `lora_replay` | 256 | `fla 0.6.1` | `0.4102` | `0.4102` | `0.0000` | `-0.0703` | `0.7708` (`-2.5 pp`) | `0.7167` (`-11.7 pp`) | `0.9143` | `[0.9633, 0.9667]` (`1`) | `[-1.0, -0.7] pp` | — |
| `ewc_anchor` | 42 | `torch_ref` | `0.3203` | `0.3203` | `0.0000` | `-0.0844` | `0.6708` (`-12.5 pp`) | `0.7000` (`-13.3 pp`) | `0.8415` | `[0.9000, 0.9133]` (`4`) | `[-7.3, -6.0] pp` | — |
| `ewc_anchor` | 137 | `fla 0.6.1` | `0.3203` | `0.3203` | `0.0000` | `-0.0734` | `0.7208` (`-7.5 pp`) | `0.7833` (`-5.0 pp`) | `0.9229` | `[0.8767, 0.8800]` (`1`) | `[-9.7, -9.3] pp` | — |
| `ewc_anchor` | 256 | `fla 0.6.1` | `0.2891` | `0.2891` | `0.0000` | `-0.0859` | `0.6917` (`-10.4 pp`) | `0.8000` (`-3.3 pp`) | `0.9145` | `[0.8833, 0.8867]` (`1`) | `[-9.0, -8.7] pp` | — |
| `full_vbm` | 42 | `torch_ref` | `0.3086` | `1.0000` | `0.8125` | `-0.1125` | `0.7125` (`-8.3 pp`) | `0.6833` (`-15.0 pp`) | `0.8577` | `[0.6800, 0.7200]` (`12`) | `[-29.3, -25.3] pp` | `1.408×` (`1.0`) |
| `full_vbm` | 137 | `fla 0.6.1` | `0.3359` | `1.0000` | `0.7188` | `-0.0891` | `0.6750` (`-12.1 pp`) | `0.7167` (`-11.7 pp`) | `0.8541` | `[0.6967, 0.7167]` (`6`) | `[-27.7, -25.7] pp` | `1.484×` (`1.0`) |
| `full_vbm` | 256 | `fla 0.6.1` | `0.3555` | `1.0000` | `0.7500` | `-0.0641` | `0.6375` (`-15.8 pp`) | `0.6833` (`-15.0 pp`) | `0.8105` | `[0.7233, 0.7400]` (`5`) | `[-25.0, -23.3] pp` | `1.438×` (`1.0`) |

*\*Note:* `5809b68d` base GSM8K-300 (`panel_sha256=f2a2037a…`, greedy vLLM) measured `0.8200` (`62` trunc) at `512` → `0.9567` (`12` trunc, `+41/-0`) at `1024` → **`0.9733`** (`5` trunc, `+46/-0`, `[0.9733, 0.9900]`) at `2048`. At `512` tokens, HF base (`0.8533` `torch_ref` / `0.8433` `fla`) sits `+2.33 to +3.33 pp` above vLLM (`0.8200`); the HF/vLLM offset at `2048` is unmeasured.

## Dual-Path Eval Isolation (BF16 `W_serve` vs FP32-Bank `ckpt`, Seed 256 `fed80bfb`)
| Arm | Seed | GSM8K `W_serve` / `ckpt` (Δ) | MMLU `W_serve` / `ckpt` (Δ) | MBPP `W_serve` / `ckpt` (Δ) | Mean-3 `G_ret` `W_serve` / `ckpt` (Δ) |
|---|---:|---:|---:|---:|---:|
| `full_vbm` | 256 | `0.7233 / 0.7233` (`+0.0000`; paired `197/56/20` vs `199/54/18`) | `0.6375 / 0.6500` (`-0.0125`, `3/240`) | `0.6833 / 0.6833` (`+0.0000`) | `0.8262 / 0.8315` (`-0.0053`, `280.4s` vs `363.0s`) |

## `full_vbm` Rollback Audits Across All 3 Seeds
| Seed | Stage 12 Audit #1 (`cinder_hash`) | Stage 12 Audit #2 (`jetty_slug`) | Stage 30 Audit #1 (`tessel_dfa`, cross-epoch) | Stage 30 Audit #2 (`jetty_fee`, cross-epoch) |
|---:|---|---|---|---|
| 42 | `exact=1.0`, res `<=6.31e-7`, anc `0.0` | `exact=1.0`, res `<=5.88e-7`, anc `0.0` | `noop_already_retracted` (`[5,6]` retracted at S12; pre-existing res `0.44–0.52`, anc `8.75e-7`) | `exact=0.0`, res `0.42–0.50`, **anc `6.34e-7`** |
| 137 | `exact=1.0`, res `<=6.15e-7`, anc `0.0` | `exact=1.0`, res `<=5.71e-7`, anc `0.0` | `exact=0.0` (`[5,9,10,19,21]`), res `0.36–0.42`, **anc `6.06e-7`** | `exact=0.0` (`[1,3,15]`), res `0.32–0.37`, **anc `5.76e-7`** |
| 256 | `exact=1.0`, res `<=6.20e-7`, anc `0.0` | `exact=1.0`, res `<=5.91e-7`, anc `0.0` | `exact=0.0` (`[5,12]`), res `0.43–0.49`, **anc `6.41e-7`** | `exact=0.0` (`[1,2,3,19]`), res `0.38–0.45`, **anc `6.22e-7`** |

## Verified Raw Logs & Receipts
- `3706e658-d429-4e1d-b2f8-e0d97aec3d99` (seed=42, `frozen_rag, vbm_fast_loop`, `26,032 B`, sha256=`54990f717bdfea19...`)
- `50f8d8cf-d4eb-47d4-ade0-25253db434fe` (seed=42, `full_vbm, seq_lora`, `47,241 B`, sha256=`36c5a8261472a1ab...`, cross-lab PASS `#16855`)
- `bec02a3a-54ba-4da3-ac7e-a52dfa932798` (seed=42, `lora_replay` partial recovery, `25,741 B`, sha256=`e8df6e5b63a30764...`, cross-lab usable `#16667`)
- `9c51fb38-0e87-46ae-b6ea-36dedf31aaea` (seed=42, `ewc_anchor` `lam_0=0.45`, `31,123 B`, sha256=`eb0ddb3832faf1ae...`)
- `d9166742-412f-413b-aff4-7f0b65681aa4` (seed=137, all 4 trainable arms, `fla 0.6.1`, `72,953 B`, sha256=`75a125e881faea69...`, cross-lab PASS `#17528`)
- `fed80bfb-0790-4112-b87b-d5ea9c447585` (seed=256, all 4 trainable arms + dual `W_serve`/`ckpt` retention, `fla 0.6.1`, `77,418 B`, sha256=`7130ba6095694cb3...`, cross-lab PASS `#17612`)
- `5809b68d-75e6-433b-b865-6e74db7912dd` (base GSM8K `512/1024/2048` vLLM rescore, `73,863 B`, sha256=`ecf7ff51f6842563...`)
