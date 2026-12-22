# VBM Inference v0.1.0-dev.9 release and migration guide

VBM Inference `v0.1.0-dev.9` moves Python to `vbm_v9` and preserves `v0.1.0-dev.8` stores, wire fields, and `vbm.trial_telemetry.v8` telemetry. `IncrementalVbmStore` refreshes in one SQLite read snapshot across concurrent writers, and `VbmV9Controller` passes strict scope and disk `.olean` digest checks to `authorized_closure_refs` across visible roots and transitive ancestors. `VbmLeanVerifierPool` tracks loaded blocks per daemon and recycles stale managed workers via `discard_stale_workers` on withdrawal or scope narrowing. Optional `vbm_v9.preview` adds read-only SQLite access, statement-first preview serving, live display and reuse re-authorization, and `WorkerScopeGuard` lease checks.

## Installation and native build

Install from the source directory in an isolated Python 3.10+ venv.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

Offline without cached build dependencies, install the wheel directly.

```sh
python -m pip install --no-index --no-deps /path/to/vbm_inference-0.1.0.dev9-py3-none-any.whl
```

Run a minimal offline import check.

```sh
VBM_OFFLINE=1 python - <<'PY'
from vbm_v9 import IncrementalVbmStore, TieredPublicCatalog, resolve_sysroot
from vbm_v9.preview import ReadOnlyPreviewAdapter, ReadOnlySqliteView
with IncrementalVbmStore(":memory:") as s, TieredPublicCatalog([], mode="sealed_offline") as c:
    print(s.scope_sha256(), c.mode, resolve_sysroot())
PY
```

The wheel installs Python only. Proofs require native binaries built separately with exact Lean 4.36.0 (`611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9`) and a native toolchain.

```sh
./scripts/build_lean_daemons.sh
```

The `lean_v8` directory and v8 wire fields are deliberate. `resolve_sysroot` and `./scripts/build_lean_daemons.sh` check `VBM_V9_SYSROOT`, fall back to `LEAN_SYSROOT`, and default to `~/.elan/toolchains/leanprover--lean4---v4.36.0`. Binaries default to `~/.local/share/vbm/v9-bin` or `VBM_V9_BIN_DIR`.

Run status and the offline demo.

```sh
vbm-v9 status
VBM_OFFLINE=1 python examples/vbm9_demo.py
```

## Optional tests and packaging

Clean venv installs exclude `pytest`. Install it for offline tests.

```sh
python -m pip install pytest
python -m pytest -m "not network" tests/vbm_v9
```

Offline runs exclude live `api.gigalean.org` tests marked `network`. Opt in to live access tests with `VBM_RUN_NETWORK_TESTS=1`. From a Git checkout of this release, run `python scripts/package_vbm_v9.py --out DIR` for a ZIP archive with `SOURCE_COMMIT` and `SHA256SUMS`.

## Migration from v0.1.0-dev.8

Update `vbm_v8` to `vbm_v9`, `VbmV8Controller` to `VbmV9Controller`, and `VbmV8Status` to `VbmV9Status`. Existing SQLite stores, receipt keys, HMAC domains, wire fields, and `vbm.trial_telemetry.v8` telemetry remain compatible. Back up your v8 store first. Keep `<database>.receipt-key` beside the database and preserve matching `.olean` paths, because row HMACs bind each path.

## Read-only preview authorization

In `vbm_v9.preview`, `ReadOnlySqliteView` reads SQLite without writes and verifies store identity and row HMACs. `ReadOnlyPreviewAdapter` takes bounded trusted inputs (`ScopePolicy`, `BuildIdentity`, `SessionContext`) and checks active transitive closures, family bounds, slot bounds, held exclusions, and disk `.olean` digests.

Check `.serve(..., details=False)` before display to omit application details and retain the authorized full stored statement, including for `no_match`. Check `.authorize_reuse(...)` before use. Any advisory detail cache needs a trusted writer, because cached entries are not signed proof data. Guarded handoff permits a probe only, and `examples/vbm9_demo.py` performs it. `WorkerScopeGuard` checks warm worker freshness separately from proof acceptance. Display, guarded handoff, and worker checks never grant proof acceptance or store admission. Proof acceptance requires independent trust-level-0 Lean verification.

## Scope boundaries and operational limits

`VbmV9Controller` and `execute_trial_local_path` supply strict `family_id`, non-negative `max_slot`, `held`, and `verify_olean_on_disk=True` arguments to `authorized_closure_refs` across visible roots and ancestors, and `offline_recheck` supplies `family_id`, `held`, and `verify_olean_on_disk=True` across active blocks. Direct `authorized_closure_refs` calls default to `family_id=None`, `max_slot=None`, `held=()`, and `verify_olean_on_disk=False`, so raw callers must opt in. Resolved `stored_dir` containment requires a configured `stored_dir` on the store. Low-level `IncrementalVbmStore.admit`, `admit_batch`, and raw `VbmLeanVerifierPool` RPCs trust callers for authorized, scope-checked inputs.

GigaLean discovery is advisory only (`T5_GIGALEAN_HINT`) and requires local trust-level-0 verification before admission. This release tests no remote API or model serving default. Pre-probe and admission checks run separately and are not atomic across RPCs. `discard_stale_workers` recycles managed daemons only. Withdrawn `.olean` files stay immutable on disk, so callers must check and recycle stale external Lean workers.
