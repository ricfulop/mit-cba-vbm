# VBM Inference v0.1.0-dev.10 release notes

VBM Inference `v0.1.0-dev.10` layers the empirically validated **v10 proving stack** (`P0 + P1 + P2 + P3`) directly on top of `v0.1.0-dev.9`'s operational soundness guarantees (`S1–S4`) while preserving 100% `vbm_v9` import, store, wire, and telemetry compatibility.

## What's new in `v0.1.0-dev.10`

- **P0 — Adaptive strategy-diverse parallel `PROBE_BATCH` + free Lean-side amplification** (`DEFAULT_STRATEGIES_8`, `select_turn_strategies`, `make_zero_leak_rw_finisher`, `make_safe_simp_finisher`, `amplify_candidates`, `pick_best_feedback`, `VbmV9Controller.prove_and_admit_v10`).
- **P1 — Mid-proof subgoal-triggered retrieval + circuit-breaker failover** (`extract_missing_lemma_queries`, `TieredPublicCatalog.subgoal_retrieve`, `VbmV9Controller.subgoal_retrieve`, and automatic L0 failover in `TieredPublicCatalog` when remote `api.gigalean.org` returns transient errors).
- **P2 — Pure equality `simp`-plumbing whitelist + `<15 ms` prefix goal-state bisection** (`SAFE_SIMP_PLUMBING`, `expand_allowed_public`, `extract_prefix_goal_trace`, `VbmV9Controller.extract_prefix_trace`, and `include_simp_plumbing` on `prove_and_admit`).
- **P3 — Rewrite-overlap ranking on `ReadOnlyPreviewAdapter(details=False)` + speculative helper pre-verification** (`rank_preview_statements` retaining `no_match`, `verify_speculative_helper`, `VbmV9Controller.verify_speculative_helper`).

## Soundness invariants preserved

All `v0.1.0-dev.9` operational soundness checks remain mandatory and fail-closed:
- `S1` Stale-worker recycling (`discard_stale_workers`) on withdrawal and scope narrowing.
- `S2` Pre-probe `.olean` SHA-256 verification across visible roots and transitive ancestors.
- `S3` `offline_recheck` full-closure verification enforcing `held` non-leakage (`held` always overrides `SAFE_SIMP_PLUMBING`).
- `S4` `ReadOnlyPreviewAdapter` live re-authorization (`details=False` retaining `no_match`) and `WorkerScopeGuard` lease enforcement.
