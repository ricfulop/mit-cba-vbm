# 02 — 1-Million-Block Real-Corpus Retrieval (<5 ms)

Snapshots of the sub-5 ms, 1,000,000-block signature-free retrieval runners and supporting modules (extracted from pinned commits `ed641a8` and `833662f`).

## Contents
- `paperlib_5seed_confirm.py` — 5-build confirmation runner over 1,000,000 Lean 4 mathematical declarations (`ed641a8`, matching shard 2 at `95d7bfd`).
- `se_csn_1m_hybrid.py` / `se_csn_1m_ce_distill.py` — 1M StackExchange-Duplicates + CodeSearchNet retrieval and cross-encoder distillation benchmarks (`833662f`).
- `lib/` — `gpu_hybrid.py`, `paperlib_headers.py`, `pipeline.py`, `corpus.py`, `tiny_cross_encoder.py`, `se_csn_diagnostics.py`.

## Verified Headline Results
- **Lean 4 1M (5 independent builds, 5,000 unique queries; `eb84a45b` + `0140517b`):**
  - Frozen baseline (`128` tok): **59.4%** (`[58.0%, 60.9%]`)
  - Fine-tuned 12L dense (MRL-384, 800-char headers): **89.0%** (`[88.0%, 90.1%]`)
  - Dense + GPU BM25 RRF fusion: **90.5%** (`[88.8%, 92.3%]`)
  - **Full VBM (`CUDA-graph encode + GPU BM25 + top-64 reranker`):** **91.1% top-8 recall** (`[89.6%, 92.6%]`) at **3.44 ms p95 latency** (`4,999/5,000 <= 5.0 ms`; OOD gain `+14.0 pp`).
- **StackExchange + CodeSearchNet 1M (`901ce184`, `c841b97c`):** Peaks at **52.7%** (`2.07 ms` E2E), bounded by `92.7%` genuine duplicate-title background in the top-128 candidate pool (`72.9 ms` offline 355M cross-encoder reaches `51.3%` blended).

## Provenance
- Pinned commits: `ed641a8`, `95d7bfd` (`PaperLib` 5-seed), `833662f` (`SE+CSN` diagnostics).
- Full UUIDs: `eb84a45b-dc11-46ea-a1f0-3d97d895c951`, `0140517b-c50b-4732-85a8-cab6bd1f7edf`, `901ce184-68fa-47b4-a5a6-767094650c51`, `c841b97c-4d66-4ab3-9367-2ea37b989269`.
