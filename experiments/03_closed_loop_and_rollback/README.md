# 03 — Closed-Loop Fast↔Slow Execution, Merged Serving Weights & Rollback

Snapshots of the 3-seed closed-loop execution harness, materialized serving weight timers, exact `un_merge()` rollback, and the never-admitted counterfactual (extracted from pinned commits `af07be4` and `d9020ad`).

## Contents
- `closed_loop_timed_wserve.py` & `aggregate_seeds.py` — End-to-end closed-loop benchmark comparing frozen base + library, unmerged `fp32` adapter wrappers, and materialized `bfloat16` serving weights (`W_serve`) with CUDA-synced prep/restore timers (`af07be4`).
- `closed_loop_never_admit_counterfactual.py` — Counterfactual test where Stage 2 (`cobalt->meridian`) is never admitted or trained (`d9020ad`).
- `lib/` — `closed_loop.py`, `qwen_slow_loop_ops.py` (`DualAnchorLoRALinear`, `fp32` QR+SVD stage bank, `SparseTopKTeacher`, `un_merge()`), and `mbpp_wasi.py`.

## Verified Headline Results (`Qwen2.5-Coder-3B-Instruct`, 3 seeds)
- **Call & token reduction (`3d55114f`, `a051c974`, `b00d2c5f`):** External library calls drop **-84.7%** (`[-92.2%, -77.1%]`), `71.2%` tasks solve directly with zero tool calls (`100%` verified end-to-end via fallback), `3,378/3,378` Ed25519 receipts verify, and Stage-2 retraction strips exact delta energy (`0.0` dropped singular energy, `0` retracted rows trained).
- **Serving speed (`c880b2cf`, `4f6400d2`, `644ce9c8`):**
  - Unmerged `fp32` wrapper serving: **0.93×** (`[0.90×, 0.95×]`, slower due to `1.59×` per-step wrapper cast tax).
  - **Materialized `W_serve` (`bfloat16`):** **1.35× end-to-end speedup** (`[1.29×, 1.41×]`, including `1.91 s` weight prep/restore), **1.52× inference-only speedup**, **`-37.7%` generated tokens**, and `99.2%` answer parity.
- **Never-admitted counterfactual (`d07f90d9`, `f8dab127`, `8cbee5bf`):** Even with `0` training rows from Stage 2, models still solve **`20/21`, `20/21`, and `21/21` (`96.8%`)** of Stage-2 combinations by Stage 12 via surviving primitives—showing exact `un_merge()` guarantees weight provenance rather than conceptual erasure.
