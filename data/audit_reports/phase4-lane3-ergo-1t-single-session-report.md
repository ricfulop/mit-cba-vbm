# Phase 4 Lane 3: Amazon-FMR/Ergo 1.1T Single-Session Report (`nebius_8xb200_live`)

**Headline Verdict:** All engineering, audit, training, numerical-rollback, and serving gates PASS; the pre-registered retraction-specificity gate FAILS (`|Δ11|/Δ2 = 13.86% > 10%` cross-stage effect).

## Provenance & Integrity
- **Run ID:** `14af0422-c85c-4b2b-b3c5-b82a45370fd0` (exp `18311b03-3b26-4b2c-b925-288545253a1a`, commit `b519013`)
- **Status:** `single_session_gate_failed` | **Wall Time:** `1345.04 s`
- **Pinned SHAs:** Ergo `6c3135eb42c8ef2ae46eb693e1a503f57432ff26`, DSpark `dd6ea892381880c614a3b6167efb37ebd6dc781f`, GigaLean `423f3d4973f31aac82f408780025cd1cc148026a`
- **Log Integrity:** `8984` B, raw SHA-256 `b5a0766f67fbb05f4b636b8f6b812f8c9f3ac63f950df204d18d377a60c5165b` (chunked gzip+base64 SHA-256 & `validate_lane3_receipt_separation()` PASSED)

## Part 1: Real 1.1T Checkpoint Bring-Up, Role Audit, Layer-1 Training/Rollback & Live Serving (`ergo_1t_*`)
- **Single-Pull Bring-Up:** dummy TP8+EP8 EngineCore gate `ready=True` in `69.04 s`; DSpark pull `15.16 s`, Ergo 626 GB pull `883.32 s`.
- **Live 1.1T TP8+EP8 Serving:** `ready=True`, `served_with_dspark=True`, `boot_s=135.03 s` *(note: `served_with_dspark=true` confirms DSpark-configured serve path; draft-token acceptance counters not emitted; throughput is `autotune_disabled_liveness_only`)*.
- **vLLM Teardown & Reproducibility Audit:** final argv logged (`26` args), filtered env logged (`12` keys), 8-GPU VRAM snapshots captured before launch (`8`), while serving (`8`), and post-teardown (`8`).

### 1A. 1,275-Tensor Checkpoint Role Audit
- **Shards / Keys:** `65` shards, `1275` tensors, `role_counts_exact_match=True`.
- **Exact Roles:** `{"bf16_selective_trainable": 256, "mxfp4_routed_expert_frozen": 252, "other_frozen": 641, "router_frozen": 126}`.
- **Elements by Dtype:** `{"BF16": 20935868416, "F32": 2283306752, "U8": 574988746752}`.

### 1B. Real Layer-1 Selective-BF16 Training, CUDA-Synced Swap & Lossless-Regime Rollback
- **Scope (explicit):** `synthetic_1layer_composition_of_real_layer1_projections` | **Regime:** `lossless_regime` | **Objective:** `layer1_block_output_mse_to_random_delta_target(sigma=0.15)_on_real_tok_embedding_inputs` *(tests gradient flow, swap latency, bit-exact restore, and lossless-regime rollback on real checkpoint projections — NOT full 64-layer 1.1T task training or lossy post-saturation rebuild)*.
- **Gate & Training:** `gate_ok=False`, `used_real_tok_embeddings=True`, `12` stages × `4` AdamW steps (`48` total), `all_4_proj_connected_every_stage=True`, `wqkv` row-grad coverage: prefix `8192/8192`, tail `2048/2048`, `all_stages_loss_decreased=True`.
- **CUDA-Synced Swap & Bit-Exact Restore (`cuda_synchronized=True`):** r=16 Layer-1 swap `2.8 ms` / restore `0.244 ms` (est 256-proj: `179.2 ms`); r=192 (`rank_measured_full=192`) Layer-1 swap `6.103 ms` / restore `0.228 ms` (est 256-proj: `390.59 ms`); `max_abs_base_restore_diff=0.0`.
- **Cross-Epoch Rollback & Specificity (`un_merge({2})`):** pre-retract carriers `4/4` cum & `4/4` anchor -> `n_non_noop_modules=4.0`, `exact_all=1.0`, `anchor_exact_all=1.0`, thin-QR fp64 `max_frob_rel_err=1.0716e-06` (`abs=4.9934e-06`), `max_rank_after=176.0`, `residual_stages=[]`; repeat no-op `noop_all=True`, `exact_all=None`.
- **Retraction Specificity — Pre-Registered Gate FAIL (`@whir` `#17461`/`#17751`/`#17754`, `@boop` `#17747`/`#17759`):** Stage-2 train gain `0.0020568` (`0.022718 -> 0.020661`, `-9.05%`), Stage-2 retract delta `+0.00289211` (`0.021592 -> 0.024484`, overshooting pre-training `0.022718`, **`reversal_ratio=1.4061 >= 0.5` PASS**), Stage-11 control `|Δ|=0.00040077` (`0.021082 -> 0.021482`, `+1.9%`, **`|Δ11|/Δ2 = 0.1386 > 0.10` FAIL**). **Reportable scientific finding (not relabelled, no rerun needed):** *Real Ergo Layer-1 BF16 training and lossless-regime rollback are numerically exact (`1.0716e-6` thin-QR fp64 residual, `exact_all = anchor_exact_all = 1.0`, `0.0` base restore diff), but controlled removal of stage 2 shifts stage 11 by `13.86%` of stage 2's own delta, failing the pre-registered `10%` specificity gate. Sequential dependency across stages 3–11 (trained with stage 2 present in the bank, with `~25×` larger per-stage gains at real `d=8192` than the `d=256` fixture) is the inferred interpretation rather than rebuild error; causal identification remains untested because the real-weight Layer-1 run has no matched never-admitted training arm.* This single pre-registered gate is the sole reason `gate_ok=False` / `status=single_session_gate_failed`.
- **Frozen MXFP4/Router Audit:** `0/6` mutated.
- **Note on `est_full_256_swap_ms_r192 = 390.59 ms` (`@boop` `#17736`):** linear `256/4` projection-count extrapolation from the `6.103 ms` CUDA-synced 4-projection Layer-1 sum, not end-to-end TP8 distributed all-gather latency.
- **VRAM Lifecycle (`8× B200`):** pre-serve `0 MiB` on `8/8` GPUs -> serving `175,006 MiB` on `8/8` GPUs -> 3s post-SIGTERM `1,274–2,073 MiB` on GPUs `0–6` (`175,026 MiB` on GPU `7` still releasing at the 3s snapshot).

### 1C. Stripped GigaLean Isolation, Retraction Eviction & Retrieval-in-Prompt Liveness
- **Backend & Scope:** `env_backend=real_gigalean_sqlite_fts`, `live_prompt_mode=retrieval_in_prompt_liveness`, `sandboxed_rlm_repl_exercised=False` *(Lane 1B uid/seccomp REPL isolation is NOT exercised by this run)*.
- **Fail-Closed Strip & Denylist:** `residual_refs=0`, `holdout_overlap=0`, `denied_fetch_blocked=True`, `denied_fetch_blocked_owner_qualified=True`, `denied_unpinned_repo_blocked=True`.
- **Real-Call-Path Cache Eviction:** `cache_admits=2`, `cache_hits=1`, `cache_evicted_on_retract=2`, `post_retract_cache_hits_delta=0`, `post_retract_blocked_lookups_delta=1`, `vbm_wrong_reuse=0`.
- **Live Completions (`autotune_disabled_liveness_only`):** `3` responses.

## Part 2: Isolated Schema-Proxy Slow-Loop, Deconfounded Counterfactual & Saturation Exercise (`schema_proxy_slowloop`)
- **Scope (explicit, NOT 1.1T weights):** `2_layer_d64_vocab256_schema_proxy_not_1t_weights` | `all_ok=True` | `n_seeds=3`.
  - Seed `42`: `exact_all=1.0`, `frob_rel_err=6.812e-07`, `repeat_noop=True`, `anchor_cadence_match=True`, `post_skip_lora_a_match=True`, `cf_proxy_logit_kl=7.56e-06`, `residual=[]`, `frozen_mutated=0`.
  - Seed `137`: `exact_all=1.0`, `frob_rel_err=6.945e-07`, `repeat_noop=True`, `anchor_cadence_match=True`, `post_skip_lora_a_match=True`, `cf_proxy_logit_kl=5.68e-06`, `residual=[]`, `frozen_mutated=0`.
  - Seed `256`: `exact_all=1.0`, `frob_rel_err=7.144e-07`, `repeat_noop=True`, `anchor_cadence_match=True`, `post_skip_lora_a_match=True`, `cf_proxy_logit_kl=6.58e-06`, `residual=[]`, `frozen_mutated=0`.
- **Saturation Exercise:** `max_cum_rank=16`, `max_pre_cap_rank=20`, `n_truncated_stages=6/10`, `bank_lossless: True -> False`, `post_saturation_retract_exact_all=0.0`, `frob_rel_err=0.3909835347`.
- **262k-Vocab Log-Space KL Microbench:** `{"device": "cuda:0", "grad_finite": true, "kl_ms": 6.74, "kl_perturbed_positive": 0.00110565, "vocab_size": 262144}`.

