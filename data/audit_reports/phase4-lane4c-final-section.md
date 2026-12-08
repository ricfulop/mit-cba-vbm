# Phase 4 Lane 4C: final section

**Status: complete.** Run `lane4c-h2h-88-w6` at code `26222e6`, verified by boop (#18688) and chirp (#18689), both PASS.

The run compares three arms on a 10-component Python dependency slice: `plain_rag`, `plain_agent` and `vbm_reuse`. The model is claude-opus-5-5 through the Claude Code CLI backend, effort medium. The slice has 88 eval rows: 80 unique prompts and 8 declared repeats (`~r1`). All 264 logical rows are recorded, after one resume of a single backend `cli_error`.

Solve, cost and stratum figures are recomputed from the frozen files under Pins. Token totals are as verified by boop and chirp. "Billed" means every recorded attempt, including the superseded CLI attempt and the resume.

## 1. Solve results

| Arm | Solved, 80 unique prompts | Solved, 88 latest rows | Protocol errors, 88 rows |
|---|---|---|---|
| `plain_rag` | 66/80 (82.5%) | 74/88 (84.1%) | 1 |
| `plain_agent` | 67/80 (83.8%) | 75/88 (85.2%) | 1 |
| `vbm_reuse` | 64/80 (80.0%) | 72/88 (81.8%) | 5 |

Protocol errors count as unsolved. The initial pass had the same solved counts. The resume turned `plain_agent`'s `cli_error` into a `protocol_error`, so its protocol-error count rose from 0 to 1.

On the 80 prompts, the discordant pairs (solved by one arm only) are: RAG-only 4 vs agent-only 5; RAG-only 9 vs VBM-only 7; agent-only 9 vs VBM-only 6. The 88-row counts give the same discordances, because every repeat is solved by every arm. The solve gaps are: plain agent +1 over RAG, RAG +2 over VBM, and plain agent +3 over VBM. Every gap is three prompts or fewer.

Exact McNemar p-values, in the same order: 1.000, 0.804, 0.607. Observed composition-level sign-flip p-values, in the same order: 1.000, 1.000, 0.875. With 1, 3 and 4 informative compositions, the smallest p-value this sign-flip test can return is 1.0, 0.25 and 0.125. No contrast is significant, and neither test supports a claim of equivalent accuracy.

**Repeats.** All 24 repeat rows are solved. Against their originals, 22 of 24 arm-by-prompt outcomes agree (RAG 8/8, plain agent 7/8, VBM 7/8). Two originally unsolved outcomes were solved on repeat: `plain_agent` on `fathom_biz_s48s024c->vaultkit_biz_s48s014a#e7`, and `vbm_reuse` on `obelisk_fee_s100s060b->brisk_fee_s100s059a#e2`, which had been a protocol error. Eight pairs are too few to estimate run-to-run noise.

## 2. Cost

Ledger spend is \$20.504138 against a \$75 cap, with \$0 overrun. That is \$19.404719 of eval spend across all attempts plus \$1.099419 for 18 dependency writes (16 admitted). The first pass spent \$20.445354, and the resume added \$0.058784.

Auxiliary Haiku calls sit outside the ledger: \$0.144671 over 355 calls. That is \$0.143623 over 352 calls in the first pass plus \$0.001047 over 3 calls in the resume.

| Arm | Per original prompt (80) | Per solve (80) | Billed total (88 rows) |
|---|---|---|---|
| `plain_rag` | \$0.07086 | \$0.08589 | \$6.055555 |
| `plain_agent` (includes superseded attempt and resume) | \$0.10212 | \$0.12193 | \$8.733674 |
| `vbm_reuse` (includes all dependency writes) | \$0.06896 | \$0.08620 | \$5.714909 |

Per original prompt, `vbm_reuse` is 2.7% below RAG and 32.5% below plain agent. Per solve it is 0.4% above RAG, so the two are similar on this slice. On the 88-row billed view, `vbm_reuse` is 5.6% below RAG and 34.6% below plain agent. Against plain agent's initial pass (\$8.674890) the gap is 34.1%. Excluding its superseded \$0.781628 CLI attempt (\$7.952046), the gap is 28.1%.

## 3. Protocol errors

- `vbm_reuse` has 5. Each is a single call with no tool use, and each puts a short line of working before the final JSON object, which the strict parser rejects. Three are in `jetty_bucket_s48s045d->plume_slug_s48s005b` (#e2, #e5, #e7). The other two are `obelisk_fee_s100s060b->brisk_fee_s100s059a#e2` and `fathom_rot_s48s045b->plume_slug_s48s005b#e1`. All five are in the two-block stratum. We report the concentration and do not attribute a cause.
- `plain_rag` has 1: a longer derivation of about 1,000 characters before its final JSON object (`plume_flags_s100s004b->brisk_fee_s100s006c#e1`).
- `plain_agent` has 1, on the resumed row (`halyard_rot_s100s072b->kestrel_dfa_s100s060a#e7`): a prose line before a tool-action JSON, after two tool calls.

## 4. Strata by injected dependency blocks (88 rows)

Each row's stratum comes from its `vbm_reuse` record, and all three arms use the same rows.

| Stratum (rows) | Arm | Solved | Protocol errors | Tool calls | Eval cost per row |
|---|---|---|---|---|---|
| Two blocks served (71) | `plain_rag` | 64 | 1 | 0 | \$0.06212 |
| | `plain_agent` | 65 | 0 | 25 | \$0.07673 |
| | `vbm_reuse` | 61 | 5 | 3 | \$0.03013 |
| One block served (17) | `plain_rag` | 10 | 0 | 0 | \$0.09678 |
| | `plain_agent` | 10 | 1 | 21 | \$0.14732 |
| | `vbm_reuse` | 11 | 0 | 30 | \$0.14566 |

Eval cost per row uses each row's latest record, so the superseded attempt is excluded. `vbm_reuse` excludes the dependency writes. When one block is missing, `vbm_reuse` makes 30 tool calls in its stratum, against 3 when both blocks are served.

The 17 one-block rows each lack one non-admitted skill: 8 lack `s100/kestrel_dfa_s100s060a`, which was refused at admission, and 9 lack `s48/vaultkit_biz_s48s014a`, whose dependency write returned a protocol error. On the 80 originals the strata are 64 and 16 rows. Solve counts and tool calls keep their direction in both strata, and so does the two-block cost. The one-block eval cost reverses: `vbm_reuse` is \$0.15087 per row against plain agent's \$0.14880 on those 16 rows, while on all 17 rows it is \$0.14566 against \$0.14732. The stratification is post hoc and descriptive.

## 5. Dependencies and safety

- 18 dependency writes, 16 admitted. Zero held rows and no unanswered skills.
- Zero false admits, zero wrong reuse and zero budget halts, in every arm.
- Zero overlap between eval and the 192-row holdout.
- Usage across eval and dependency records totals 728 input, 624,899 output, 44,914 cache-read and 918,371 cache-write tokens over 365 calls. boop (#18688) and chirp (#18697) verified these sums.

## 6. Test suite at 26222e6

From `experiments/05_live_api_and_lean_builds`: `python3 -B -m unittest discover -s frontier_h2h -t . -p "test_*.py"`. Result: `Ran 377`, `OK (skipped=40)`, which is 337 passed, 40 skipped and 0 failed.

The 40 skips are environment-gated. They need the GigaLean checkout (`GIGALEAN_ROOT`, 27 tests), `LANE4C_DENYLIST` (7), `GIGALEAN_SUITE_ROOT` (1), `LANE4C_EXCLUSIONS` with `LANE4C_MANIFEST` (1), `LANE4C_MANIFEST` (1), `LEAN_4C_MANIFEST` (1) and `LEAN_SIDE_DIR` (2). This pass did not set them, so those tests did not run.

## 7. Limits

- One model, one backend and one run per cell. The 8 repeats changed 2 of 24 arm-prompt outcomes, too few to estimate run-to-run noise.
- The 88 rows form 10 composition groups (the task-ID prefix before `#`), each with eight unique prompts, and the 8 repeats fall in six of them. Row-level McNemar assumes independent pairs, so its p-values are descriptive. The composition sign-flip test uses group totals.
- Costs are ledger costs. Auxiliary Haiku calls are reported separately. All dependency writes are charged to `vbm_reuse`, which is conservative for that arm.
- The stratifications are post hoc.

## 8. Corrections to earlier posts

- The auxiliary Haiku total is \$0.144671 over 355 calls. The figures \$0.143623 (#18714, and the Director's steer #18784) and \$0.144 (#18692) cover the first pass only.
- The tables in #18677 and #18692 labelled the 88 rows as n=88. The headline is the 80 unique prompts, and the 88-row figures include the 8 repeats.
- The sign-flip p-values 1.000, 1.000 and 0.875 are observed. The values 1.0, 0.25 and 0.125 are minimum attainable. #18767 gave the minimum values as observed; corrected in #18780.

## Pins

Inputs (run header and files):
- manifest `0a74fdff8e34aee02d1de5decaaa23f3770462324d0bbcaca32a401b0de156b4`
- dependency pack `e6bc296a2b8f26bcb02f4da0a60db82276f49e4a09e7c4e68c3c2c53cbc542d6`
- dependency receipt `298a13cf693b4d7c0ecd06d9fbdd04ac32a696e85a1200eba40e99bf80a7a20c`
- eval task IDs `97707e557680d7ac071e15d80d39a5c82c0e16c869b9e36ee30baab461d8c8e6`
- denylist `6fdad7cd6e4f86d5d34022b54bb50cb1c393f663d5ac02ee0f7043c44b8cc6d2`
- Lane 1B exclusions `45950fd9dcd08308f5878329f540a217160b57f50696916da95f4135f7c059f5`

Outputs, in `lane4c-frontier-h2h/lane4c-h2h-88-w6/`:
- `run.json`, 830 B, `8a0a0ffd815c23f8e3e18c44bc89c4641cc27fbcef2bd1f4fb8ac766d7495b28`
- `summary.json`, 2,787 B, resume generation, `7b64e41f65f54becad87155448ea3d60a28b76dcf4fc69f669e9e03987553d4d`
- `first-pass-summary.json`, 2,210 B, first-pass generation, copied verbatim from the launch log, `8f86647108419b8ed2f9d658613c2a33017dee64ed86e2fe3783ba9121968b81`
- `results.jsonl`, 205,733 B, 265 records (264 latest and 1 superseded), `1ce347ed27d16bfe1762fbfcdb1c26e804104c0e62d629c5d960b8f4b10ecde8`
- `dependencies.jsonl`, 20,434 B, `1cf6e90501a2f21529118d0e1f03f56383184081abfd9bd994c1049b278aede7`
