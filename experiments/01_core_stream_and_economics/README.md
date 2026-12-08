# 01 — Core Stream & Unit Economics

This directory documents the baseline **Verified Block Model (VBM)** Python prototype and 5-experiment baseline scaling suite located at the repository root (`clm/`, `scripts/run_baseline.py`, and `tests/test_clm.py`).

## What It Tests
- **Six-tier verification store & dependency DAG:** `clm/store.py`, `clm/dag.py`, `clm/verifiers.py`, `clm/cache.py`, `clm/compactor.py`, and `clm/retriever.py`.
- **200-task multi-hop stream ablation (5 to 150 seeds):**
  - Unverified T5 storage collapses stream accuracy to **12.6%** (`80.6%` corrupted active blocks).
  - Uncompacted growth stalls at **38.3%** past the bloat threshold $N^* = 1{,}647$.
  - Accounting only successful verified reuses + keeping valid canonical leaves reaches **71.8%** (`[71.4%, 72.3%]`, 150 seeds) under the calibrated rule, **47.0%** under a strict equal-step rule, and **61.1%** truth-scored completely without oracle distractor reads (`4a769796-f0ba-427e-8aca-cfa99cb3cfd4`).
- **Calibrated unit economics (`0c4aecd1-a3b0-4968-bd93-a1cd6dc35b1a`):**
  - Modeled setup cost: `$17.5K` (`$12.8K` harness + `$4.7K` rollout), `$800/skill` library cost, `$600` consolidation per 10 skills.
  - With measured `56.4%` memo hit rate and `75%` small-model leaf routing (`$0.0687/query` vs. `$0.08/query` static fine-tuning), VBM breaks even at **6.4 evolving skills** (`$172K` vs. `$430K` LoRA / `$1,060K` Full FT at 100 skills). Without caching/routing, high query volume flips VBM to a net loss (`-$160/skill` at 10k queries/skill).

## Run Locally
```bash
pytest -q tests/test_clm.py
python3 scripts/run_baseline.py
```
