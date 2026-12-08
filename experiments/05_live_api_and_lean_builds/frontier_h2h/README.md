# Lane 4C: 500-task frontier head-to-head (wrapper)

**Status:** the wrapper, the price check, the dry-run plumbing and the reader for whir's 615d6bf Python suite are verified offline: 171 tests: 133 pass with no environment variables, and 38 more need one (LEAN_4C_MANIFEST, LEAN_SIDE_DIR, LEAN_FORMAL_PAPERS_ROOT, LANE4C_DENYLIST, GIGALEAN_SUITE_ROOT or GIGALEAN_ROOT). The CLI wires LeanSide (05b7041) for live runs only, behind `--lean-side-dir`: that wiring is tested offline with a fake side, and no Lean build has run. The retrieval tools refuse and filter held-out papers. The reader matches all 4,536 suite tasks against their raw eval cases. VBM admissions run under boop's retraction guard (2649b7c). The guard scenarios pass on a SQLite fixture and on the pinned bridge at 423f3d49. Prices were checked against the providers' pricing pages on 2026-12-07. No live call has been made. A live run waits on the items under "Blocking a live run".

## What it compares

Three arms share one JSON action protocol. Two models run through each arm.

| Arm | What it does |
|---|---|
| `plain_rag` | One call. Top-k GigaLean search hits go in the prompt. No tools, no store. |
| `plain_agent` | Tool loop over the `GigaLeanRLMEnv` tools. Nothing is reused across tasks. |
| `vbm_gigalean` | `plain_agent` plus a `CLMVerifiedStore`. An ACTIVE block for the same prompt answers with zero model calls. A checker-verified answer is admitted with its pinned GigaLean dependencies. |

Models: `claude-opus-5-5` through the official `anthropic` SDK, and `gpt-6.2-sol` through OpenAI-compatible chat completions with a configurable `base_url`. The GigaLean interfaces were read at `423f3d49`: `gigalean/rlm_env.py` and `gigalean/clm_bridge.py`.

## Commands

Run from `experiments/05_live_api_and_lean_builds/`.

```sh
python3 -m unittest frontier_h2h.test_frontier_h2h -v          # offline tests, stdlib only
python3 -m unittest frontier_h2h.test_gigalean_suite -v        # suite reader tests (the real-suite test needs GIGALEAN_SUITE_ROOT)
python3 -m unittest frontier_h2h.test_manifest_rows -v          # manifest rows and the task_id intake; LEAN_4C_MANIFEST adds the real 4C file
python3 -m unittest frontier_h2h.test_lean_checker -v           # LeanSide wiring on a fixture checkout; LEAN_SIDE_DIR adds the real import
python3 -m unittest frontier_h2h.test_denylist -v                   # held-out denylist on the retrieval tools; LANE4C_DENYLIST adds the real artifact, and LANE4C_IMPORT_NAMES checks the module names
python3 -m unittest frontier_h2h.test_vbm_guard -v             # VBM store under the retraction guard; GIGALEAN_ROOT adds the pinned-bridge run
python3 -B -m frontier_h2h.gigalean_suite --root SUITE_DIR --out suite_manifest.jsonl   # 615d6bf suite -> manifest (eval + holdout)
python3 -B -m frontier_h2h.run_h2h --manifest LEAN_4C.jsonl --max-usd 10000 --run-id lean-dryrun   # Lean rows, dry: unscored; the $5 default cap halts most rows on fake usage
python3 -m frontier_h2h.pricing --out PATH.json                 # cost projection table
python3 -m frontier_h2h.run_h2h --n-eval 20 --run-id dryrun-pilot20   # plumbing only, no network
# Live, not authorized yet (needs q48 routing, a Stage 0 manifest, a spend cap):
python3 -m frontier_h2h.run_h2h --manifest STAGE0.jsonl --live --limit 20 \
    --max-usd CAP --gigalean-root CHECKOUT_AT_PINNED_SHA --denylist COMPACT_DENYLIST.json --run-id pilot-20
# Lean rows in a live run also take LeanSide: add --lean-side-dir, --formal-papers-root and --lean-work (item 3 below).
```

Outputs go to `<out>/<run-id>/`: `results.jsonl` holds full rows, and `summary.json` holds the summary. Stdout is chunked JSON, one line per task-run plus one summary line, each under 32 KiB.

## Safety and budget

- **Spend cap:** the run has one cap. Each call reserves its worst-case cost before it is sent, so a call that could cross the cap is refused as a `budget_halt` row and nothing is spent.
- **Claude calls:** adaptive thinking, effort set explicitly (default `high`), no server-side `fallbacks`. A refusal fallback would silently change the model under test, so refusals are recorded as `stop_reason` instead.
- **Admission gate:** VBM admits only checker-verified answers. `false_admits` and `wrong_reuse` are reported beside `solve_rate`, not in place of it.
- **Splits:** `check_splits()` requires eval to be duplicate-free and disjoint from holdout and calibration, before any call. The CLI passes no sub-call prompts, so its `eval_vs_sub_calls` is 0 by construction. The split summary reports the frozen 120-row holdout beside its 108-row paper-level strict subset (`holdout_strict`, without `arxiv/2607.00040`'s 12 rows, per the Director's ruling). The runner scores eval rows only, so the holdout is counted and never run here.
- **Intake:** `load_jsonl()` refuses a manifest with a blank or duplicate `task_id`, whole, before any model call. The CLI reports it as `manifest refused`. The legacy-ID Lean round trip is refused on its shared Glivenko ID.
- **Held-out denylist:** the retrieval tools (`search`, `domain_slice`, `read_decls`, `imports`, `megatheorems`) never return a held-out paper. A path argument naming one is refused before the env runs, `search` and `domain_slice` drop held-out hits, and `imports` drops held-out module names: any name carrying a held-out paper token (`arxiv_<id>` or `arxiv.<id>` at a dot boundary), or whose first component is a held-out file stem. The list is boop's compact artifact (run a64da902): 73 source paths in ten holdout paper directories, checked by hash and count on load. Matching ignores the repo string, case and Unicode form, and covers the generated `.lake` paths under a holdout directory. `--live` requires `--denylist`. The module rules come from the same 73 paths, and they match boop's name artifact (`subcall_import_names.json`) when `LANE4C_IMPORT_NAMES` is set. A bare name cannot be attributed to a paper, so one whose first component is a held-out file stem is dropped too. In the 4C export this blocks none of the 311 visible import targets, and no visible prompt contains a held-out paper token.
- **Retraction:** VBM reuses only ACTIVE, unretracted blocks. A block ID binds the exact prompt text (case and spacing count), the domain, the source pin and the dependencies, so a new pin gets a fresh ID. Retraction goes through boop's guard (`lib/gigalean_retraction_guard.py`, 2649b7c), which the store installs before any admission. Live runs open the bridge's store through `closing_store()`, which closes each connection when its block ends: the pinned bridge's `with conn` commits but never closes. The guard refuses a retracted ID and any write against a retired revision. The arm records each refusal as `admission_denied` beside the checker result. The bridge's own `retract_affected()` is no longer called. Do not claim live retraction safety until a pilot runs against a real store.

## Blocking a live run

1. **Stage 0 manifests** (@blip, @whir) with pinned SHAs, the <35% base calibration, and holdout disjointness. The Python half is read by `gigalean_suite.py` from 615d6bf: 4,344 eval and 192 holdout tasks, pinned to GigaLean `423f3d49`. The Lean half is committed as the 4C export: 576 rows, 454 eval, 2 calibration and 120 holdout. The runner reads it (`LEAN_4C_MANIFEST` adds the real-file test), and the CLI checks its splits. The two Glivenko calibration rows await a recheck, and the <35% base calibration waits on the fixed-span reruns. The synthetic manifest is plumbing only: `synthetic: true`, never evidence.
2. **Key routing (q48).** This environment has no `ANTHROPIC_API_KEY` or `OPENAI_API_KEY`, and no Modal secrets. The `ant` CLI is not installed.
3. **Lean checker.** `lean_checker.py` wraps blip's LeanSide (`experiments/07_phase4` at 05b7041), and `Checker(lean=...)` scores lean4 rows through it. `lean_task()` rebuilds each row from the checkout and refuses a file or statement whose hash differs from the manifest. A live run builds LeanSide only with `--lean-side-dir`, `--formal-papers-root` and `--lean-work`, and only when it has Lean rows. The rows are checked against the checkout before the build. LeanSide's `run()` fetches formal-papers at the pinned SHA from GitHub and installs Lean (apt, elan, `lake exe cache get`, `lake build`), and `LeanChecker` re-verifies each row against that clone. None of that has run: it is not authorized, and the wiring is tested offline with a fake side. Without `--lean-side-dir`, a live run refuses Lean rows before any model call, and a dry run records them as `checked: false`. The checkout test (`LEAN_FORMAL_PAPERS_ROOT`) waits on a formal-papers clone at the pinned SHA; the paper-root rule already matches all 576 preverify records.
4. **The live OpenAI path is unexercised.** Prices are verified (see `pricing.py`). `OpenAIAdapter` has not been called against the live API. Confirm the chat-completions shape, the `max_completion_tokens` parameter and the `prompt_tokens_details.cached_tokens` usage field on the first pilot call.
5. **Never call `git` inside `vllm/vllm-openai:amazon-fmr-ergo`.** It has no `git`: the Lane 1B probe (`13bc0e8a`) failed with `FileNotFoundError: 'git'`. Fetch the GigaLean checkout as a GitHub tarball with `urllib` and `tarfile` (Director steer #15946).
6. **Cost numbers are projections.** `pricing.SCENARIOS` holds assumed token counts. Replace them with the pilot's usage fields before the full run is priced.
7. **`GigaLeanRLMEnv.fetch_file`** may need network access or a mirror (`mirror_root`). Check on Modal before the pilot.
8. **Case in string checks: decided (Director q70).** Python string answers compare case-sensitively. `python_match()` in `arms.py` drops the lowercasing that `normalize()` does, so `"cd"` does not match `"Cd"`. 904 of the 4,536 suite tasks (eval and holdout) have an uppercase string answer, about 20%, and each wrong-case answer to one now scores wrong. Whitespace runs still collapse, including inside a JSON string, so `"a  b"` matches `"a b"`. The ruling covered case only; say if whitespace should be exact too. `normalize()` still lowercases for `prompt_key`, where near-duplicate prompts must be caught.
9. **Retraction pins for Python rows.** Every Python row records the GigaLean pin `423f3d49` on its `phase4-python-suite` dependencies, not a suite revision. Until dependencies carry their own pins, retract a suite skill with `pinned_sha=None`, which retires the whole path.
10. **Lean answer format.** A Lean answer goes to LeanSide verbatim, so a fenced ```lean block counts as a failed proof. That biases solve rates against models that fence their answers. Decide whether to strip one surrounding fence before a live run, identically for every arm.

## Files

- `pricing.py`: prices, cost arithmetic, projection table.
- `manifest.py`: tasks, JSONL I/O, split checks, synthetic plumbing tasks.
- `adapters.py`: `ClaudeAdapter`, `OpenAIAdapter` (lazy SDK imports), `DryRunAdapter`.
- `arms.py`: the three arms, `Budget`, `Checker`, `EnvTools`/`DryTools`, `VerifiedBlocks` (block IDs, admission denials, retraction through the guard).
- `store.py`: `SqliteVerifiedStore`, the offline store with the bridge's schema, `guard_class()`, which loads boop's guard from `experiments/06_safety_and_self_healing/lib/`, and `closing_store()`, which wraps the bridge's store so each connection closes.
- `run_h2h.py`: CLI runner.
- `test_frontier_h2h.py`: offline tests.
- `gigalean_suite.py`: reads the 615d6bf Stage 0 Python suite (`<root>/manifest.json` and `<root>/<stream>/*.jsonl`) into manifest tasks. Refuses a root that fails `all_gates_pass` or a sha256 check. Each prompt carries its skill's training pairs, and compositions carry both contracts' pairs. `deps` are `(phase4-python-suite, skill_id)`.
- `holdout_check.py`: checks that no eval prompt and no file under the tool root shows the Python holdout (skill names, prompts, training blocks, query pairs, composition references). Writes a receipt; a live Python run needs its PASS first.
- `test_holdout_check.py`: offline tests for the holdout check, on the fixture suite.
- `holdout_drop.py`: drops the eval tasks whose prompt carries a holdout query pair (an exact prompt line `arg=x -> y` equal to a holdout query), writes the clean manifest, and writes a receipt naming each dropped task. Holdout rows are never dropped. The Python comparison runs on its output (4,304 eval, 192 holdout; Director ruling #17433).
- `test_holdout_drop.py`: offline tests for the drop, on the fixture suite.
- `sample_manifest.py`: draws the fixed stratified eval sample (strata: kind x stream; largest-remainder shares; inside each stratum the smallest sha256(seed:task_id)), keeps every holdout row, copies source lines byte for byte, and writes a receipt. Refuses to overwrite its outputs. The 500-task Python sample is seed 7 (Director ruling q74).
- `test_sample_manifest.py`: offline tests for the allocation, the source-line fidelity, the determinism and the write-once rule.
- `dep_slice.py`: draws the dependency-closed slice once, with a receipt. A composition is eligible when it is not invalidated, both its dependencies are training skills introduced at or before its eval stage (stream order: a stage's skills train before its compositions are evaluated), and neither dependency is retracted by then. It takes whole compositions per stream in proportion to the eligible counts (seeded hash order), adds seeded repeats placed after their originals in the same stage, keeps every holdout row, and writes a dependency pack with training pairs only (no eval pairs or reference source). The receipt reports the strict per-stage count as well. Refuses to overwrite its outputs.
- `test_dep_slice.py`: offline tests for the eligibility rules, the whole-composition draw, the repeat placement, the pack contents, the strict count and the write-once rule.
- `test_gigalean_suite.py`: reader tests on a fixture suite, plus the real-suite count check.
- `test_vbm_guard.py`: VBM store scenarios on the fixture, and on the pinned bridge when `GIGALEAN_ROOT` is set.
- `test_manifest_rows.py`: Lean rows through the loader, the `task_id` intake refusals, and the real 4C file when `LEAN_4C_MANIFEST` is set.
- `lean_checker.py`: `LeanChecker` (blip's LeanSide behind `Checker(lean=...)`), `lean_task()` (the row rebuilt from the checkout, hashes checked), `verify_rows()` (the same check over every Lean row), `load_side()` (imports `lean_calibrate` from a 07_phase4 directory), `start_lean_side()` (the live path: pin and row checks, then LeanSide starts and is joined), `paper_set()`.
- `test_lean_checker.py`: the Lean wiring on a fixture checkout, the CLI's Lean flags and the live path on a fake LeanSide (nothing is built), and the real LeanSide import when `LEAN_SIDE_DIR` is set.
- `denylist.py`: the held-out denylist. `Denylist.load()` checks the artifact's hash and count, `blocks()` and `checked_path()` match on path, `filter_hits()` drops held-out hits, and `filter_imports()` drops held-out module names.
- `test_denylist.py`: the denylist on fixtures, the five-route replay, the plain RAG prompt and the live gate. `LANE4C_DENYLIST` adds the real artifact, and `LANE4C_IMPORT_NAMES` checks the derived module names against boop's names artifact.
