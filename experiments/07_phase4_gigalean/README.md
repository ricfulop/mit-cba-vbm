# Phase 4 — Stage 0 Python curricula (private multi-API suite)

`stage0_python_suite.py` deterministically builds two streams from `lib/python_api_suite.py`:

| stream | stages × skills | retractions | long-gap compositions |
|---|---|---|---|
| `s48` | 48 × 4 = 192 | stages 12, 30 (2 skills each, breaking v2 of the same API) | Stage 5 + Stage 45 |
| `s100` | 100 × 3 = 300 | stages 12, 30, 60, 85 | Stage 5 + 45, Stage 5 + 90 |

Each skill is a function of a fictional service API whose contract hides seeded constants;
16 train I/O pairs + 8 held-out eval cases chosen to discriminate the "obvious" convention and
two single-parameter perturbations. Gates (all must hold): exact counts, 0 train/eval input
overlap, 0 composition root-input and sub-call leakage, 0 holdout param/name collisions,
natural-default eval pass < 35%, every control discriminated, byte-identical rebuild.
`lib/suite_scoring.py` holds the sandboxed scorer + base-model calibration hook (pass@1 < 0.35).
