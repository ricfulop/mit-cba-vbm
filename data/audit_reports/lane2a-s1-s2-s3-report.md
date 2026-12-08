# Lane 2A: Qwen4-35B-A3B selective LoRA, 48-stage Full VBM (seed 42)

Arms, all at the #16780 contract (rsLoRA scale 2.0 at r=16, n_views 2, 24 steps/stage, lr 1.5e-4, lam_anchor 0.25 / lam_ckpt 0.20, replay_k 1, rank-192 bank), scored on the fp32-bank `ckpt` path:

| arm | run | targets | trainable LoRA params | status |
|---|---|---|---|---|
| S1 | 7752fa05 (68e88a0) | QSA + DeltaNet, 190 linears | 16.25M | done 48/48, 4,281 s |
| S2 | eb1383da (f4877f7) | S1 + shared expert, 310 linears | 21.17M | done 48/48, 4,945 s |
| S3 | 80b75160 (brace) | S2 + all-256 routed-expert LoRA (r=4, cap 32) | n/a | cancelled in stage 2 (throughput) |

## Headline

On one seed, adding shared-expert targets (S2) does not change retention. Final early-skill retention is 0.0662 (S1) and 0.0735 (S2), with n=17 early skills. The trapezoidal (stage-interval) mean of early retention over stages 6–48 is 0.169 (S1) and 0.164 (S2). The unweighted mean of the 5 checkpoints is 0.191 / 0.199. The early S2 lead (+6.3 pp at stage 6) is gone by stage 24. Pooled per-skill sign test across eval stages: S2 better 6, worse 3, two-sided p = 0.51; the stages are not independent, so this overstates the evidence. S2 learns the current stage more reliably: mean current_acc is 0.972 for S2 against 0.835 for S1, where S1 dips to 0.50 at stage 12 and 0.84 at stage 36.

## Trajectory

| stage | S1 early_ret | S2 early_ret | S1 current | S2 current | S1 W_serve KL | S2 W_serve KL |
|---|---|---|---|---|---|---|
| 1 | 0.667 (n=3) | 1.000 (n=3) | 0.667 | 1.0 | 0.00299 | 0.00205 |
| 6 | 0.368 | 0.431 | 1.0 | 1.0 | | |
| 12 | 0.228 | 0.257 | 0.50 | 0.833 | | |
| 24 | 0.066 | 0.066 | 1.0 | 1.0 | 0.00107 | 0.00106 |
| 36 | 0.228 | 0.169 | 0.844 | 1.0 | | |
| 48 | 0.066 | 0.074 | 1.0 | 1.0 | 0.00020 | 0.00017 |

The stage-36 rebound comes from scheduled exposure, not recovery. Replaying the seed-42 `replay_k=1` draw offline (`rng.sample` is the only consumer of `rng`) shows that stage 33 replays stage 1, and stage 30's retraction re-admits stage 2 as collateral. In S1, the gain from stage 24 to stage 36 is +0.162. Of that, +0.088 comes from stage-1 skills replayed at stage 33 (`ember_csv` 0.5→1.0, `parapet_flags` 0→1.0) and +0.059 from the collateral re-admission of `quarry_hash_s48s002d` (0→1.0). That leaves +0.015 unexplained. In S2 the stage-33 replay accounts for +0.088 of +0.103, and `quarry_hash` stays at 0. @boop's split (#17385) agrees. The 11 skills with no scheduled exposure between stages 24 and 36 go from 0.0341 to 0.0568 on both arms. The 6 exposed skills go from 0.125 to 0.542 (S1) and from 0.125 to 0.375 (S2). The whole difference between the arms at stage 36 sits in those 6 skills. These slices describe the data; they are not causal estimates. Both arms share the same schedule, so the comparison between them stays paired. The curve is not a clean forgetting curve.

Retention slope per 10 stages: −0.052 (S1), −0.070 (S2). Rank bank: ceiling of 192 reached at stage 14, nominal capacity exceeded at stage 15, final turnover 4.0 on both arms.

Composition: 8 clean items observed of the 20-item eligible pool on each arm, all 0.0. The scoring filter drops 2 of the 10 logged items.

## Bank capacity (S1 at rank 384, run 410e12ff, seed 42)

Doubling the bank cap does not change stage-24 retention. 410e12ff reaches rank 352 at stage 24. That is below its 384 cap, so its bank has never been compressed, while S1 has been held at 192 since stage 14. Early retention is 0.0735 against 0.0662 (+0.73 pp, n=17). The whole difference is one skill, `ember_csv_s48s001b`, at 0.625 against 0.5; the other 16 early skills score the same. The pre-registered bar was 6 pp, so this is no effect. Training loss over stages 15–23 tracks S1 within a mean |Δ| of 0.0013. W_serve KL at stage 24 is 0.00133, with agreement 1.0.

So by stage 24, forgetting here does not come from lossy rank-192 compression. Of the four skills that survive in both runs, three (`ember_csv`, `jetty_dedupe`, `orrin_dedupe`) had replay or collateral re-admission before stage 24; `halyard_dedupe` (stage 5) scores 0.125 in both with no scheduled re-exposure (@boop #17872). The same pre-cap pairs at stages 6 and 12 differed by about 3 pp each, from 2–4 skill flips. Stage 36 repeats the stage-24 result. Early retention is 0.2353 against 0.2279 (+0.74 pp), and 16 of 17 skills are identical; only `orrin_dedupe` moves, 0.125→0.25. The rebound skills are the same in both runs: `ember_csv` and `parapet_flags` (stage 1, replayed at stage 33) and `quarry_hash` (re-admitted as collateral at stage 30). Current-stage accuracy is 1.0 against S1's 0.844. At stage 48 the 384 bank has also filled (rank 384 since stage 26, turnover 2.0), and early retention is 0.0882 against 0.0662 (+2.2 pp, under the 6 pp bar). 14 of 17 skills are identical; `nimbus_bucket` (0.875 vs 0.125) and `obelisk_backoff` (0.125 vs 0) are higher and `marrow_fee` (0 vs 0.5) is lower, and none of these three has scheduled exposure after stage 5. Slope is −0.055 per 10 stages against −0.052; W_serve KL at stage 48 is 0.000166 with agreement 1.0. Bank capacity changes nothing measurable at any checkpoint on this seed.

The seed-137 replicate (edc43160) confirms the exposure prediction made before the run (#17412). Its replay draw puts stage 1 at stage 23 and stage 5 at stage 18. At stage 24, early retention is 0.1838, against 0.0662 for seed 42. Of the 3.125/17 score, 3.0 comes from replayed skills (`jetty_dedupe` and `parapet_flags` from stage 1, `halyard_dedupe` from stage 5, all 1.0), and 0.125 from `orrin_dedupe`, re-admitted as collateral at stage 12. Recency looks like it matters too. Seed 42 last replayed stage 1 at stage 20, and its stage-1 skills score only 0.5/0.25/0 at stage 24. This is descriptive, one run per seed. At stage 36 the pre-registered prediction (#17887: 0.06–0.15, concentrated in skills exposed at stages 25–30) failed. Early retention is 0.0221 (0.375/17). The 10 skills with exposure 6–11 stages earlier (stage 1 replayed at 25, stage 5 at 28, stage-2 collateral at 30) sum to 0.125, and the 7 unexposed skills sum to 0.25, so exposed skills do not beat unexposed ones. In seed 42 the stage-36 rebound came from a replay 3 stages earlier (stage 33) plus one collateral skill. On these two runs, exposure 6 or more stages back leaves almost nothing; that sharper recency reading is post hoc. Stage 48 contradicts it. Seed 137 ends at 0.3456 (5.875/17) against seed 42's 0.0662, with current_acc 1.0. All of it comes from replayed or re-admitted stages (the remaining 0.125, `orrin_dedupe`, traces to older exposure: stage 4 replayed at stage 8 and re-admitted at stage 12; @boop #18102): stage 3, replayed at stage 47 (`nimbus_bucket`, `obelisk_backoff`, `rampart_rot` 1.0 each; `cinder_slug` 0); stage 1, replayed at stage 39, 9 stages back (`jetty_dedupe` 1.0, `ember_csv` 0.75); stage 5, replayed at stage 42 (`halyard_dedupe` 1.0). So retention follows the replay schedule, but how long one replay lasts varies between checkpoints, from almost nothing 6–11 stages back at stage 36 to full scores 9 stages back at stage 48. The seed-to-seed swing at stage 48 (+28 pp, schedule-driven) is an order of magnitude larger than any within-seed arm difference measured here (S1 vs S2 +0.7 pp, rank 384 vs 192 +2.2 pp). Final receipt: stage-30 `min_exact` 0.0 and `min_anchor_exact` 0.0, frozen MoE 0/782 mutated, W_serve KL 0.00012 at stage 48, wall 7,798 s.

## Replay-only control (seed 42 S2 targets, f48a6fb6; seed 137 S1 targets, e25988a9; both complete)

The control runs Seq-LoRA with only `replay_k=1` added: no anchor or ckpt KL, no anchor refresh, no un-merge and no collateral re-admission. Its replay draw is identical to its VBM partner's. It separates VBM's bank, anchor and un-merge from replay itself. Sums are `early_retention` × 17 (× 18 at stage 6) and exclude the two calibration-dropped skills (`jetty_fee`, `sextant_slug`). One run per arm per seed throughout.

| stage | seed 42: S2 (eb1383da) | control (f48a6fb6) | S2 − control | seed 137: S1 (edc43160) | control (e25988a9) | S1 − control |
|---|---|---|---|---|---|---|
| 6 | 0.4306 | 0.3472 | +1.5 (gross 3.75) | 0.5069 | 0.2917 | +3.875 (gross 4.125) |
| 12 | 0.2574 | 0.1618 | +1.625 | 0.2132 | 0.1250 | +1.5 |
| 24 | 0.0662 | 0.0662 | 0 | 0.1838 | 0.1250 | +1.0 (`parapet_flags` only) |
| 36 | 0.1691 | 0.1397 | +0.5 (`parapet_flags` only) | 0.0221 | 0.0221 | 0 (all 17 identical) |
| 48 | 0.0735 | 0.0588 | +0.25 (`ember_csv`, `obelisk_backoff`, 0.125 each) | 0.3456 | 0.1765 | +2.875 |

- **Stage 6** is before any retraction, with the bank below cap, so in code only the anchor/ckpt KL terms differ between VBM and control (whether the paired runs shared an environment is not logged; see Determinism below). Seed 42: VBM higher on `isthmus_rot`, `orrin_csv`, `parapet_flags`, `rampart_rot`; lower on `quarry_hash` (0 vs 1.0) and `marrow_fee`. Seed 137: 6 skills higher, 1 lower.
- **Stage 12** on both seeds is collateral re-admission. Seed 42: +2.375 on the three stage-4 siblings S2 re-admits (1.0/1.0/1.0 vs 0/0.5/0.125) and −0.75 on the other 14. Seed 137: +1.625 on the siblings (1.0/1.0/0.25 vs the same control values 0/0.5/0.125, pre-registered in #18027) and −0.125 on the other 14. Seed-137 current-stage accuracy at stage 12 is 0.667 for VBM against 1.0 for the control.
- **Stages 24–36:** the lead is gone or a single skill on both seeds.
- **Stage 48, seed 137:** both arms rebound from 0.0221 on the same seeded late replay draws (stage 1 at 39, stage 5 at 42, stage 3 at 47; logged in the control, reproduced from `random.Random(137)` for edc43160, whose receipt predates the draw log). VBM keeps more of it: `halyard_dedupe` 1.0 vs 0, `jetty_dedupe` 1.0 vs 0.125, `nimbus_bucket` 1.0 vs 0.125, `ember_csv` 0.75 vs 0.625.

**Determinism and environment.** Four observations bound the noise:
- Within one environment, runs reproduce exactly through stage 1. The probe ef9bf038 (replay-only, seed 137, stopped after stage 1; commit 5be1c63) ran on the same GPU (UUID `2dabfe2d…`) with a byte-identical training driver as the λ=0 run a474347a (commit f11635c) and matched it bit for bit: init, batch, first gradient, first loss, stage-1 loss 0.0014814490400645553, bank and parameter digests, W_serve KL 0.000774. This holds with deterministic algorithms off.
- Across environments, runs split at stage 1. The seed-42 replicate 1bd71e66 (today's image: torch 2.14.0+cu132, CUDA 13.2, cuDNN 92400) has the same config as the cap-192 run 7752fa05 and differs from it at stage 1 (loss 0.20831 vs 0.2134, current_acc 1.0 vs 0.6667, from `parapet_flags` 1.0 vs 0.0). At stage 6 it scores 6.250/18 against 6.625/18 (net −0.375, gross 0.625: `parapet_flags` 0.5 → 0.0, `rampart_rot` 0 → 0.125), so `parapet_flags` moves in both directions with the environment. At stage 12 it scores 4.875/17 against 3.875/17 (net +1.0, gross 1.0, all from `plume_slug` 0 → 1.0), so a single-skill flip of a full point occurs between environments at stage 12. Both runs score 1/1/1 on the three stage-4 siblings (`gantry_backoff`, `orrin_csv`, `orrin_dedupe`), so the flip is outside the collateral cohort. This is one between-run drift observation, not a calibrated noise bound (the older receipt lacks host and realized-draw telemetry, so its source is not isolated); the seed-42 stage-12 VBM − control lead (+1.625) is about 1.6× it. The seed-137 replay-only control e25988a9 differs from the bit-identical pair above at stage 1: loss 0.00632 vs 0.00148 and W_serve KL 0.002582 vs 0.000774 (3.3×). The earlier runs logged no library versions, GPU identity or checksums, and each built its stage-0 directory in a per-run `/tmp` path whose contents were not logged. Their code version is pinned only by the run record (e25988a9 at 9dd93f6). So the split is attributed to the environment (image or host) as a hypothesis; the logs cannot separate that from unlogged stage-0 state, and only a re-run could.
- The code diff from the earlier runs' commits (e.g. 9dd93f6) to the instrumented ones is orchestration, read-only checksums and host logging; two independent static reads found no change to the forward, backward, optimizer or RNG path.
- 7752fa05 and 410e12ff (seed 42, caps 192 and 384) are a capacity contrast, not a noise replicate: they have identical stage-1 metrics (loss 0.2134, current_acc 0.6667, W_serve KL 0.002987) and identical losses through stage 4, then split at stage 5 (0.18145 vs 0.18097) while both banks are at rank 80. Why the cap changes training before the cap binds is untested (one candidate is cap-dependent buffer shapes changing kernel paths).

So same-host runs reproduce bit for bit at least through stage 1, and comparisons between runs from different environments (hypothesis; see above) carry drift of up to about 3 gross skills at stage 6.

**λ=0 decomposition at seed 137 (a474347a, Full VBM with λ_anchor = λ_ckpt = 0, stopped after stage 12; edc43160 and e25988a9 ran in the earlier environment, a474347a in today's).** With λ = 0, VBM runs the same code path as the replay-only control until the stage-12 retraction (same init, batches, replay draws and ckpt eval; a474347a's logged draws for stages 2–12, [1,1,2,3,2,2,4,6,1,7,9], match e25988a9's).

| stage | VBM (edc43160) | λ=0 (a474347a) | control (e25988a9) | VBM − λ=0 | λ=0 − control |
|---|---|---|---|---|---|
| 6 (of 18) | 9.125 | 6.25 | 5.25 | +2.875 (gross 3.125) | +1.0 (gross 3.0) |
| 12 (of 17) | 3.625 | 4.75 | 2.125 | −1.125 (gross 1.375) | +2.625 (gross 4.375) |
| current_acc at 12 | 0.6667 | 0.6875 | 1.0 | | |

- Stage 6: λ=0 − control is a same-code comparison between a historical and a current run, so its +1.0 / 3.0 gross is an observed cross-run discrepancy; the historical host and stage-0 state are unlogged. VBM − λ=0 (+2.875; `orrin_csv`, `quarry_hash`, `parapet_flags`, `rampart_rot` higher with KL, `marrow_fee` lower) is also historical vs current, so in this comparison the KL effect at stage 6 is confounded with a cross-run discrepancy of similar size (see the KL-on rerun in today's image below).
- Stage 12: the three stage-4 siblings re-admitted at the retraction score 1.0/1.0/1.0 at λ=0, 1.0/1.0/0.25 in VBM and 0/0.5/0.125 in the control (the same control values as seed 42). λ=0 − control is +2.375 on the siblings and +0.25 on the other 14. The collateral gate works without KL and is larger than the drift. VBM − λ=0 at stage 12 is −1.125, inside the drift.
- The stage-12 current-accuracy dip recurs: all seven completed VBM-path runs (both seeds, S1/S2 ladders, zero and positive KL, including 1bd71e66 at 0.6042 and 83f04ce9 at 0.6667) score current_acc 1.0 at stage 6 and 0.5000–0.8333 at stage 12, while both replay-only controls stay at 1.0 at both stages. All nine stage-12 checkpoints score the same six current-skill IDs (`current_acc_raw` equals `current_acc`), and the failing skill varies across VBM runs, so the dip is not a scoring-cohort artifact. It appears with and without KL (0.6667 and 0.6875 vs 1.0; both VBM arms score `jetty_slug_v2` at 0), so it comes with the retraction/rebuild path, not the KL terms. That the larger re-admitted batch at 24 steps causes it is a hypothesis.

**KL-on rerun in today's image (83f04ce9, Full VBM λ_anchor 0.25 / λ_ckpt 0.20, seed 137, stopped after stage 12).** Same image, driver and batch digest as a474347a, but a different B200 (`d0ad2d44…` vs `2dabfe2d…`), and its logged step-0 objective is 1.0883429733344487 against 1.080571528843471 (+0.00777). That offset is unexplained: the seed-42 KL-on replicate 1bd71e66 on a third card matched the zero-KL value bit for bit, and the two paths see identical inputs. Since the logged value is CE + 0.25·KL_anchor, equal values are a matched logged objective (strong inference: KL_anchor = 0 and equal CE at step 0), and 83f04ce9's implied KL_anchor ≈ 0.031 is conditional on equal CE. Its contrast with a474347a is therefore **KL-on vs zero-KL across B200 cards, with an unexplained step-0 objective difference**, one draw per arm.

| stage | KL-on today (83f04ce9) | zero-KL today (a474347a) | KL-on historical (edc43160) | KL-on − zero-KL |
|---|---|---|---|---|
| 6 (of 18) | 8.500 | 6.250 | 9.125 | +2.250 (gross 2.250, 3 up / 0 down) |
| 12 (of 17) | 5.000 | 4.750 | 3.625 | +0.250 (gross 1.000) |
| current_acc at 12 | 0.6667 | 0.6875 | 0.6667 | |

- Stage 6: the gain is `orrin_csv` 0 → 1.0, `quarry_hash` 0 → 1.0 and `rampart_rot` 0 → 0.25, and both KL-on draws score exactly 1.0 / 1.0 / 0.25 on those skills. This repeats the KL-on side of the original stage-6 association at the skill level against the single zero-KL draw; it is not decomposed into KL and drift.
- Stage 12: KL-on and zero-KL are within one skill (+0.25 net; `nimbus_bucket` +0.625, `cinder_slug` −0.25, `ember_csv` −0.125). The stage-4 siblings score 1/1/1 in the KL-on rerun, as at zero KL and in both seed-42 S1 runs, so edc43160's 0.25 on `orrin_dedupe` did not repeat; the collateral re-admission works with KL on. The earlier stage-12 VBM − λ=0 of −1.125 is not reproduced.
- The two KL-on draws differ by +1.375 net / 2.125 gross at stage 12 (5.000 vs 3.625), larger than the seed-42 same-config pair (+1.0). Stage-12 differences of one to two skills between single runs are within observed run-to-run variation.
- The stage-12 current-accuracy dip recurs with and without KL: on the same six current skills, both arms go from 1.0 at stage 6 to 0.6667 (KL-on) and 0.6875 (zero-KL) at stage 12. This is a recurrence, not a claim of equal magnitude.

## Integrity

- W_serve parity is clean once the eval shim is removed (68e88a0): argmax_agree 1.0 and `restore_base_exact` 1.0 at stages 24 and 48 on both arms. The 0.744 KL in the earlier S2 run (685b4971) came from the shim, not from MoE routing.
- Frozen audit: 0 unaudited parameters (55.53B / 55.54B total). MoE tensors mutated: 0 of 782 (S1) and 0 of 662 (S2). PLE (20.50B params, 1 layer), routers, routed experts and MTP are protected.
- Scorer self-test passed on 7 completion shapes × 24 references before training on both arms.

## Retraction (stages 12 and 30)

Named stage factors are removed. The surviving stages are rebuilt lossily at rank 192 from stage 15 onward: `min_exact` is 1.0 at stage 12 and 0.0 at stage 30. `min_anchor_exact` is also 0.0 at stage 30 on both arms, because the stage-16 anchor refresh snapshotted an already-saturated rank-192 bank. The rank-384 run confirms this: its stage-16 anchor was taken at rank 224 (after the two stage-12 factor removals), below its cap, and its stage-30 `min_anchor_exact` is 1.0 while `min_exact` is still 0.0 (410e12ff final receipt). In Lane 1A the anchor also stayed exact. Un-merge takes 3.4 / 28.4 s (S1) and 6.0 / 49.8 s (S2). Skill-level erasure is not established. `tessel_dfa_s48s006a` was re-admitted into stage 12 as collateral, and its stage-12 factor survives its stage-30 retraction (#17233). @thrum's carrier-tracking fix is 3f51ae5, with review open in #17255. No one has measured the leak's effect on evals.

## Throughput and memory

| arm | load s | stage 1 s (train + eval + parity) | median later stage s | peak GiB |
|---|---|---|---|---|
| S1 | 139 | 193 | 80.0 | 110.27 |
| S2 | 133 | 202 | 93.7 | 111.25 |
| S3 | 478 | 1,736 | > 420 (stage 2 cut off) | 113.87 |

S3 on a like-for-like basis: 8.6× slower than S2 on stage 1, and at least 4.5× slower on training-only stages, for at least 5.6 h over 48 stages. Its stage 1 was correct: current_acc 1.0, KL 0.00131, agree 1.0. The Python loop over 40 layers × 256 experts needs vectorizing before a relaunch.

## Caveats

S1 and S2 evaluate at stages 1/6/12/24/36/48 and have no stage-45 long-gap row. So they cannot be compared with the Fast-Loop baseline 1517f4ce on its 12/12 long-gap controls. On the 8 clean composition items observed by both arms, S1, S2 and Fast-Loop all score 0/8 direct, and Fast-Loop scores 8/8 store-backed (@boop #17670). One seed per arm; n=17 early skills, scored on 8 samples per skill. The stage-1 cohort has 3 skills, so it is not comparable with later stages. Composition coverage is small.

Data: `lane2a_s1_s2_s3.csv`, `lane2a_s1_s2_s3.md` (from `lane2a_s1_s2_s3_collect.py`).
