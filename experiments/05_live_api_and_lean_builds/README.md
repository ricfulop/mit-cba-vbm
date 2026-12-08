# 05 — Live API Execution & Real Lean 4 / Mathlib Rebuilds

Snapshots of the live Claude Haiku execution stream with Ed25519 receipts, pinned 140-module Mathlib 4 `Lake` rebuilds, and published Lean 4 formalization controls (extracted from pinned commits `c18e344`, `1354b9c`, and `0dfd35c`).

## Contents
- `live_claude_pilot.py`, `live_multitier.py`, `live_proof_receipts.py`, `live_retract_probe.py` — Live Claude Haiku stream with text routing, Ed25519 receipt verification, and mid-stream retraction (`c18e344`), backed by `lib/live_scoring.py`.
- `lean_mathlib_t0.py` — Incremental `.olean` rebuild timing on a pinned 140-module Mathlib 4 `NatAbs` closure (`1354b9c`).
- `formal_papers_t0.py` — Theorem retraction & 468-declaration transitive axiom audits on a Lean v4.36 formalization of Erdős–Ko–Rado (`arXiv:2407.14091`, `0dfd35c`).

## Verified Headline Results
- **106-task live Claude Haiku stream (`5e7b8c4c`):**
  - **105/106 solved** with VBM reuse vs. `101/106` plain (`p = 0.125`, directional).
  - **-60.4% API calls** (`42` vs. `106`; `64` zero-token local cache/execution hits) and **3.7× shorter API wait time** (`165.6 s` vs. `613.9 s`).
  - `13/13` Ed25519 receipts verified, `0/88` tier mismatches, and mid-stream retraction forced automatic fallback and byte-identical replacement.
- **140-module Mathlib 4 `Lake` rebuilds (`39236238`):** Matched dependency cones `4/4` times (`0` modules in `2.12 s` no-op; `1` leaf `3.69 s`; `15` algebra `20.78 s`; `139` header hub `88.19 s`).
- **Erdős–Ko–Rado Lean v4.36 control (`444dc2b9`):** Theorem rename rebuilt `2/4` modules cleanly (`8.29 s` provider, `10.33 s` stale rejection, `13.90 s` rewired consumer) with all `468` declarations clean on `[propext, Classical.choice, Quot.sound]`.
