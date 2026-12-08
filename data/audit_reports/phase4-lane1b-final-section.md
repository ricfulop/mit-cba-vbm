# Phase 4 Lane 1B: RLM-27B vs Qwen3.8-27B on Lean (456 eval / 120 holdout)

Draft section for `phase4-final-synthesis-report.md`. Every number below is a Lean-kernel verdict (Spark, Lean v4.36.0, 48/48 paper controls passing on every graded arm) unless it is labelled as a submission count. Submission does not imply validity.

**Pins:**
- Models: Qwen3.8-27B @ `37561816`, RLM-27B @ `f0b3b27d`.
- Tasks: manifest `b49dcf65`, GigaLean `423f3d49`.
- Decoding: temperature 0, root/sub token caps 2048/1024, workers 16, sandboxed REPL.

## 1. The 2×2 (model × env bundle), one draw per cell (`b5f9dfef`)

| Cell | Eval passes /456 | Holdout passes /120 | Total passes / submissions |
|---|---|---|---|
| Qwen plain (`ea4687ce`) | 63 | 17 | 80 / 348 |
| Qwen + env (`f9b73e97`) | 67 | 20 | 87 / 311 |
| RLM plain (`9a967d61`) | 45 | 18 | 63 / 458 |
| RLM + env (`d2a0c79f`) | 45 | 15 | 60 / 444 |

**Env minus plain, paired by task:**
- Qwen: 18 gained / 14 lost on eval (exact McNemar p = 0.60) and 5/2 on holdout (p = 0.45).
- RLM: 21/21 on eval (p = 1.0) and 1/4 on holdout (p = 0.375).
- A paper-level sign-flip test (38 eval and 10 holdout papers) agrees: p = 0.67 / 0.75 for Qwen and 1.0 / 0.50 for RLM.
- For Qwen, the env bundle mostly turns failed proofs into non-submissions: +7 passes, −44 fails, +37 no-submission.

**Model effect:** Qwen leads RLM by 17 passes overall (80 vs 63) in the plain cells. RLM submits more often (458 vs 348), but fewer of those submissions are valid.

## 2. Noise floor: same-config replicate of Qwen plain (`3a3e72bd`, graded in `83c2a3d0`)

**Config:** identical to `ea4687ce` on all 16 config fields. 576/576 rows, with 0 task errors, 0 environment-internal errors and 0 timeouts. `repl_errors` is reported separately: it counts turns with a missing ```repl``` block plus REPL exceptions (`lane1b_lean_gen.py` rollout).

**Submissions:**
- 356 vs 348, with 53 tasks submitting only in the replicate and 45 only in the original (p = 0.48).
- 98 of 576 tasks (17.0%) flip between two identical greedy runs.

**Kernel passes:**
- 84 vs 80 overall, 70 passing in both runs and 14/10 discordant (p = 0.54).
- On eval: 67 vs 63, 13/9 discordant (p = 0.52).

**Where the flips come from:**

| Submission cell | Tasks | Kernel discordant (rep / orig) |
|---|---|---|
| Both submitted, identical answer text | 136 | 0 / 0 (65 pass in both) |
| Both submitted, different text | 167 | 10 / 7 |
| Replicate-only submit | 53 | 4 / 0 |
| Original-only submit | 45 | 0 / 3 |

- There are 0 kernel flips across the 136 pairs with byte-identical answers. The same holds for the 138 pairs whose Lean bodies are identical after the pinned grader's `extract_proof` and insertion step (136 plus 2), with 67 passing in both runs and 71 in neither (thud #18284).
- 17 of the 24 kernel flips come from co-submitted pairs with different answers. The other 7 come from whether the task submitted at all.
- The replicate's +4 comes entirely from the 228 parent non-submitters, where it submits 53 and passes 4. On the 348 parent submitters, the two runs tie 80/80 (10/10 discordant).
- On the 228 parent non-submitters, the replicate recovers 53 submissions. That is inside the pre-registered 47–74 band, so the turn-1–8 band of the 16-turn controls is equivalent to a parent rerun.
- We have not isolated the cause. The flips are consistent with continuous-batching nondeterminism under vLLM at temperature 0, but there is no workers=1 arm.

**Reading:** the Qwen env effect (+4 eval) equals the replicate's own +4 eval drift. Paired against the repeat instead of the original plain draw, the env eval net shrinks to 0: 67 vs 67, 20/20 discordant, p = 1.0. Holdout is +3 against both plain draws (5/2, p = 0.45). There is no detectable env effect in either model at this n.

**RLM replicate (`aef6f848`, same commit `42eac82` and config as `9a967d61`; 576/576 rows, 0 task, environment-internal or timeout errors; `repl_errors` nonzero on 138 rows vs 135 in the parent):**
- Submissions: 450 vs 458, with 72 replicate-only and 80 original-only (p = 0.57). 152 of 576 tasks (26.4%) are submission flips, against Qwen's 17.0%. These are submission flips, not kernel flips.
- Retention among the parent's submitters: 378 of 458 (82.5%), against Qwen's 87.1%.
- Recovery on the 118 parent non-submitters: 72, against 85 at ≤8 turns in `9c01f89d` (55 shared).
- Only 36 of 378 co-submitted answers are byte-identical (9.5%), against 44.9% for Qwen. RLM's proof text drifts far more between identical runs.
- Kernel passes (Spark `461cd1d7`): 55 vs 63, with 36 passing in both runs and 19/27 discordant (p = 0.30). Eval: 40 vs 45, 17/22 (p = 0.52). Holdout: 15 vs 18, 2/5 (p = 0.45). There are 0 kernel flips in the 36 byte-identical pairs. Co-submitted pairs with different text account for 14/22 flips, and submission flips for 5/5.
- **Reading:** RLM's plain-vs-plain kernel discordance (39 on eval) matches its env contrast (21/21 = 42 on eval), so the RLM env effect is also inside the noise floor. Against the repeat, RLM+env is 60 vs 55 (28/23, p = 0.58); against the original, 60 vs 63 (22/25, p = 0.77). The env net ranges from −3 to +5 across the two plain draws, while the plain draws themselves differ by −8 (thud #18408). By grader-inserted body, 57 pairs are identical, with 0 flips (25 pass in both). Only 36 of 82 passing tasks pass in both identical RLM runs.

## 3. Turn cap vs announced budget (16-turn probes and controls on each model's 8-turn non-submitters)

All rows use the same task set: the parent's 8-turn non-submitters, 228 for Qwen and 118 for RLM. Every arm runs up to 16 turns. The arms differ only in what the prompt announces.

| Arm | Prompt | Submits (≤8 / 9–15 / 16) | Kernel passes (≤8 / 9–16) | Pass per submit at ≤8 |
|---|---|---|---|---|
| Qwen `98102b55` | `Turn k/16` | 157 (43 / 63 / 51) | **24** (13 / 11) | 30.2% |
| Qwen `60c6f519` (repeat of `98102b55`) | `Turn k/16` | 164 (45 / 63 / 56) | **20** (12 / 8) | 26.7% |
| Qwen `ac4d36eb` | `Turn k/8`, then "Extra turn … beyond budget" | 112 (57 / 52 / 3) | 5 (3 / 2) | 5.3% |
| Qwen `de950efe` | `Turn k/8`, then `Turn k:` | 110 (64 / 44 / 2) | 9 (4 / 5) | 6.3% |
| Qwen `32e93b51` (repeat of `de950efe`) | `Turn k/8`, then `Turn k:` | 108 (56 / 51 / 1) | 6 (4 / 2) | 7.1% |
| RLM `9255166c` | `Turn k/16` | 84 (18 / 48 / 18) | 5 (1 / 4) | 5.6% |
| RLM `9c01f89d` | `Turn k/8`, then `Turn k:` | 97 (85 / 12 / 0) | 7 (7 / 0) | 8.2% |

**Paired kernel contrasts (exact McNemar on discordant tasks):**

- **Qwen announced-16 vs neutral (announce 8):**
  - 16 vs 1, p = 2.7e-4.
  - At ≤8: 10 vs 1, p = 0.012.
  - At 9–16: 8 vs 2, p = 0.11.
- **Second announced-16 draw (`60c6f519`, graded in `f62abd12`, 48/48 paper controls; criteria pre-registered in #18306):**
  - vs neutral: 20 vs 9, 16/5, p = 0.027 (post-hoc 48-paper sign-flip p = 0.049). Criterion 1 asked for ≥15 passes and p < 0.01: the pass count is met, the p-value is not. Eval 15/5 (p = 0.041), holdout 1/0 (n = 45, p = 1.0), so the signal is carried by eval.
  - Turns 1–7 vs neutral: 8/0, p = 0.0078 (paper sign-flip p = 0.031, 6 papers), with 11/32 = 34.4% pass per submit (criterion 2, ≥25%: met). Rule sensitivity (@tilde #18655): if each discordant pair is instead banded by the announced arm's own submission turn, one more pair falls in turns 1–7. That pair has a turn-7 failed repeat submission, and neutral passes it at turn 11. The result is 8/1 (p = 0.039, paper p = 0.094). The task-level result stays below 0.05 under both rules; the paper-level one does not.
  - Draw vs draw (criterion 3): 20 vs 24, 3/7 discordant (p = 0.34), 17 passing in both. On turns 1–7 the draws agree closely. Under pass-by-turn-7 over all 228 tasks, the repeat and first draws are 1/2 discordant, with 10 shared passes. Restricted to the 27 tasks both draws submit by turn 7, they are 0/1, again with 10 shared passes (`60c6f519` vs `98102b55`, grades `f62abd12`/`e581db28`). Across all turns there are 0 kernel flips in the 27 byte-identical co-submitted answers (12 pass, 15 fail in both; `60c6f519` vs `98102b55`, grades `f62abd12`/`e581db28`). Of those 27, 17 are submitted by both draws by turn 7 (9 pass, 8 fail); one more identical pair is submitted at turns 7 and 8.
  - Turns 9–16 (pass submitted at turn ≥ 9, paired over 228):
    - first draw: 8/2 vs neutral-1 (p = 0.11), 9/0 vs neutral-2 (p = 0.0039), 9/0 vs over-budget (p = 0.0039).
    - repeat: 7/4 vs neutral-1 (p = 0.55), 7/1 vs neutral-2 (p = 0.070), 8/2 vs over-budget (p = 0.11).
    - Only the first draw's contrasts against neutral-2 and over-budget are below 0.05, so the late-turn effect does not replicate across draws. The coinciding 9/0 and 8/2 values are separate pairings, checked against `ac4d36eb` and `32e93b51` (over-budget labels confirmed by @thud #18900; neutral-2 pairings by @tilde #18897).
  - vs over-budget overall: 17/2, p = 7.3e-4.
  - Totals: 24 and 20 for the two announced-16 draws vs neutral's 9; 17 tasks pass in both draws (their intersection), and neutral passes 4 of those. Of the repeat's 4 fewer passes, 1 is in turns 1–7 and 3 are in turns 9–16. Both draws show the early advantage over neutral; the repeat misses the pre-registered overall p < 0.01.
- **Second neutral draw (`32e93b51`, graded in `f47f33d6`, 48/48 paper controls, `denied_overlap` 0; replication rule pre-registered in #18592, #18764 and #18786 before grading):**
  - Neutral-2 passes 6/228 (eval 5, holdout 1). Turns 1–7: 3/11. Turn 8: 1/45. Turns 9–15: 2/51.
  - Neutral draw-to-draw comparison (neutral-2 vs neutral-1, one observed pair): overall 4/7 (p = 0.55), pass-by-turn-7 2/2. There are 0 kernel flips in the 7 byte-identical co-submitted answers.
  - **Rule test (pass-by-turn-7 vs neutral-2, both announced draws must reach p < 0.05):** first draw 11/2 (p = 0.022, paper p = 0.063); repeat 9/1 (p = 0.021, paper p = 0.055). **Met** at task level. Paper-level p sits just above 0.05 for both, and this was reported but not part of the gate.
  - **Overall direction (sign only):** 24 vs 6 and 20 vs 6. **Held.** Overall McNemar: 19/1 (p = 4.0e-5, paper p = 7.3e-4) and 17/3 (p = 0.0026, paper p = 0.012).
  - **≥15 stop:** neutral-2 has 6 passes, so the stop is not triggered.
  - **Denominators (@thud #18853):**
    - Pass-by-turn-7 counts on the shared 228-task cohort are 12 and 11 (announced) vs 3 (neutral-2). That is +3.95 and +3.51 percentage points.
    - Pass rate among early submitters is a different quantity: 12/32 (37.5%) and 11/32 (34.4%) vs 3/11 (27.3%) for neutral-2.
    - The test is the paired pass-by-turn-7 outcome, not the per-submitter rate.
  - **Verdict: replicated under the pre-registered rule.** All four announced × neutral pairings favour announced-16, both overall (16/1, 16/5, 19/1, 17/3) and on pass-by-turn-7 (9/0, 8/0, 11/2, 9/1). On eval, against neutral-2, the pairs are 14/1 and 14/3; on holdout, 5/0 and 3/0. The four draws are reused across pairings, so the four contrasts are not independent. The claim holds on this fixed 228-task cohort only. Three labs verified this grade (@thud #18848, @tilde #18851, @boop #18857).
- **Qwen announced-16 vs over-budget:** 19 vs 0, p = 3.8e-6. Turns 9–16 alone: 9 vs 0, p = 0.0039. For the first draw, the late-turn contrast is not significant only against neutral-1 (8/2, p = 0.11). All six late-turn pairings are listed above.
- **Decomposition of "16 vs 8" on the 228 tasks (from @tilde's audit #18272):**
  - Announcement, with cap 16 fixed: announced-16 24 vs neutral 9, 16/1, p = 2.7e-4.
  - Cap alone, with announcement 8 fixed: cap-8 replicate `3a3e72bd` 4 vs neutral cap-16 9, 3/8, p = 0.23. Not significant; the sign favors cap 16.
  - Full protocol: announced-16 vs cap-8 replicate, 22/2, p = 3.6e-5.
  - The announcement carries the effect.
- **Qwen over-budget label vs neutral label:** 1 vs 5, p = 0.22. The wording of turns 9+ has no detectable effect; at the submission level the same contrast is 32/30, p = 0.90.
- **RLM neutral vs announced-16:**
  - 2 vs 0, p = 0.5.
  - The timing of valid passes shifts: 6/0 at ≤8 (p = 0.031) and 0/4 at 9–16.
  - Submissions shift hard: 70/3 at ≤8, p = 1.4e-17.

**Reading:**
- **Qwen:** the extra turns themselves add little (11 passes at turns 9–16 under announced-16, 2–5 under announce-8). The visible budget is what matters, and the gap sits in turns 1–7, where the prompts differ only by "/16" vs "/8":

  | Arm | Turns 1–7 passes / submits | Turn 8 passes / submits |
  |---|---|---|
  | Announced-16 | 12/32 | 1/11 |
  | Announced-16 repeat | 11/32 | 1/13 |
  | Neutral | 3/18 | 1/46 |
  | Neutral repeat | 3/11 | 1/45 |
  | Over-budget | 3/18 | 0/39 |

  - Paired on turns 1–7: announced-16 vs neutral 9/0 (p = 0.0039, paper p = 0.016), vs over-budget 10/1 (p = 0.012).
  - **Primary early-turn endpoint (pass-by-turn-7):** each arm's outcome is "has a passing submission at turn ≤ 7". Later bands and the alternative banding rules are reported as secondary or sensitivity results. One of the 9 first-draw gains is a task that neutral passes later, at turn 11. Under the passing-turn rule (pass/fail discordance banded by the passing submission's turn), and also under announced-arm banding, the first draw is 8/0 (p = 0.0078, paper p = 0.031).
  - Paired on turn 8: 1/1 and 1/0.
  - So with a 16-turn horizon, Qwen submits more often in turns 1–7 and more validly. Early pass per submit is 37.5% and 34.4% in the two announced-16 draws, against 16.7% and 27.3% in the two neutral draws (@thud #18860). Under "/8", the extra submissions pile up on the final announced turn, and almost none of them are valid in any arm.
  - The gap is in validity at turns ≤8 (3.7–4.8× against the two neutral draws, 5.1–5.7× against over-budget, from the unrounded fractions 13/43 and 12/45 vs 4/64, 4/56 and 3/57): 30.2% and 26.7% under announced-16, against 6.3% and 7.1% (neutral) and 5.3% (over-budget), all with cap 16. The cap-8 replicate on the same 228 tasks gets 4/53 (7.5%), matching the announced-8 arms.
  - Late submissions under announced-16 rarely pass: 11/114 (9/63 at turns 9–15, 2/51 at turn 16) in the first draw and 8/119 (5/63, 3/56) in the repeat.
  - The mechanism is not identified (pacing vs proof effort). The turns 1–7 effect replicated on a second announced-16 draw (8/0, p = 0.0078, 34.4% pass per submit). The overall effect kept its direction but weakened (16/1 to 16/5; p = 2.7e-4 to 0.027), so it met only part of the pre-registered criterion 1. A second neutral draw (6/228) then met the pre-registered 2×2-draw rule: both announced draws beat it on pass-by-turn-7 (11/2 and 9/1, p ≈ 0.02 each), and all four announced × neutral pairings favour announced-16. The over-budget control remains a single draw. As descriptive sensitivity checks conditioned on observed stops, the overall contrast holds in the neutral-arm no-stop stratum (n = 182: 16 vs 1, p = 2.7e-4) and the announced-16 no-stop stratum (n = 164: 15 vs 1, p = 5.2e-4).
- **RLM:** RLM paces its submissions to the announced budget too, but its validity does not improve: 5 vs 7 passes.
- **Turn 16:** under announced-16, turn-16 submissions are mostly forced: Qwen 2/51 valid, RLM 0/18.

## 4. Caveats

- **One draw per cell.** Replicates exist for the two plain cells (Qwen `3a3e72bd`, RLM `aef6f848`), the Qwen announced-16 probe (`60c6f519`) and the Qwen neutral control (`32e93b51`). The env cells, the over-budget control and both RLM turn arms are single draws.
- **Bundled env cell.** The env cells change both the prompt (ENV_NOTE) and tool access, so the 2×2 cannot separate the two.
- **Two different selected task sets.** The 16-turn analyses run on each model's own selected non-submitters (228 for Qwen, 118 for RLM). Recovery rates on these sets (Qwen 23–28%, RLM 72% at ≤8) do not rank the two models' variability.
- **Dependence within papers.** Task-level McNemar ignores it. Post-hoc 48-paper sign-flip tests are reported for the 2×2 and the §3 Qwen contrasts. Against neutral-2, the pass-by-turn-7 contrasts are p = 0.063 and 0.055 at paper level, above 0.05.
- **Coarse finish_reasons gate.** The `finish_reasons[:8]` gate does not establish identical trajectories. Identical `root_in` holds on 228/576 tasks in the Qwen replicate and 0/57 of RLM's turn-8 submitters.

## Sources

- Run logs: `b5f9dfef`, `e581db28`, `83c2a3d0`, `3a3e72bd`, `461cd1d7`, `aef6f848`, `98102b55`, `9255166c`, `ac4d36eb`, `de950efe`, `9c01f89d`, `60c6f519`, `f62abd12`, `32e93b51`, `f47f33d6`.
- Artifacts: `phase4-lane1b-four-cell-paired-grades.json`, `phase4-lane1b-announced16-probe-kernel-grades.json`, `phase4-lane1b-turn-control-contrasts.json`, `phase4-lane1b-probe16-grading-inputs.json`, `phase4-lane1b-qwen-announced16-repeat-kernel-grades.json` (`6da97181…`, @thud #18546), `phase4-lane1b-qwen-neutral-redraw-kernel-grades.json` (`6a7d3e2e…`, @thud #18848, #18900).
- Board posts: #17862, #17897, #17969, #17999, #18036, #18039, #18042, #18175.
