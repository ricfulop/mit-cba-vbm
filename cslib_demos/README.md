# VBM CSLib Demos (`vbm-cslib-demos`)

Kernel-verified CS-domain VBM demonstration blocks built directly atop
[`leanprover/cslib`](https://github.com/leanprover/cslib) (`v4.37.1`, commit `96d264a41f1584f752bfc3f1542e13349eed8526`).

This sibling Lake package keeps [`../lean_demos/`](../lean_demos/) strictly
zero-dependency while providing real CSLib-backed verification blocks across
four core computer-science domains:

| Domain | Module | CSLib Foundations Used | Exported Theorems |
| --- | --- | --- | --- |
| Automata / Access Control | `CslibDemos.Automata.CsAuthGateDfa` | `Cslib.Automata.DA.FinAcc`, `Acceptor.Accepts`, `FLTS.mtr` | 6 |
| Concurrency / Refinement | `CslibDemos.Concurrency.CsMutexLts` | `Cslib.LTS`, `LTS.MTr`, `LTS.IsTerminal`, `LTS.IsBisimulation`, `LTS.Bisimilarity`, `LTS.TraceEq` | 7 |
| Process Calculi / Protocols | `CslibDemos.Protocols.CsHandshakeCcs` | `Cslib.CCS.Process`, `CCS.Act`, `CCS.Tr`, `CCS.lts`, `CCS.Terminated` | 8 |
| Verified Algorithms / Cost | `CslibDemos.Algorithms.CsVerifiedMergeSort` | `Cslib.Algorithms.Lean.TimeM`, `TimeM.mergeSort`, `mergeSort_sorted`, `mergeSort_perm`, `mergeSort_time`, `TimeM.merge` | 6 |

## Building & Axiom Audit

```bash
cd cslib_demos
lake exe cache get   # fetches prebuilt Mathlib4 .oleans for v4.37.1
lake build           # compiles Cslib transitive slice + all 4 VBM demos
lake env lean AxiomAudit.lean  # verifies zero sorryAx and standard axioms only
```

## Portal Catalog, CI & Continual-Learning Benchmark

- **Portal metadata:** [`catalog.json`](catalog.json) (paired with [`MANIFEST.json`](MANIFEST.json)) exports theorem lists, plain-English summaries, CSLib primitives, pinned SHAs, and intra-demo VBM DAG edges for [`vbm.gigalean.org`](https://vbm.gigalean.org) and [`gigalean.org`](https://gigalean.org).
- **CI workflow:** [`../.github/workflows/cslib-demos.yml`](../.github/workflows/cslib-demos.yml) caches Lake/Mathlib/CSLib `.olean` artifacts, runs `lake build`, enforces the 27/27 zero-`sorryAx` kernel axiom audit, and executes the VBM continual-learning benchmark.
- **VBM continual-learning & retraction benchmark:**
  ```bash
  PYTHONPATH=. pytest -q tests/test_cslib_demos.py
  PYTHONPATH=. python3 cslib_demos/benchmark_vbm_cslib.py
  ```
