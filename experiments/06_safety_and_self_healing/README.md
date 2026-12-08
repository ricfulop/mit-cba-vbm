# 06 — Adversarial Poisoning Defense & Online Dependency Repair

Snapshots of real Lean 4 + Python adversarial poisoning experiments (`LeanReviewBench`, 13-family `SkillPoison`) and online minimal-cut dependency retraction experiments over real 2,591-module Lean 4 and SymPy graphs (extracted from pinned commits `cfc7b20`, `5f80449`, `1d145c1`, and `e16cc18`).

## Contents
- `leanreview_defense.py` — Real Lean v4.36 semantic-misalignment evaluation across 16 tasks (`1d145c1`).
- `skillpoison_defense.py` — 13-family Python `SkillPoison` evaluation including branch-free obfuscated variants that bypass 128-seed coverage fuzzing (`e16cc18`), backed by `lib/skillpoison.py`, `lib/skillpoison_live_quorum.py`, `lib/smt_equiv.py`.
- `online_mincut_retraction.py` & `frontier_bounded_retries.py` — Online minimal-cut repair, lazy `PENDING_REPAIR`, bounded retries (`r=1..5`), and 24-module live Lean 4 `.olean` rebuilds (`cfc7b20`, `5f80449`), backed by `lib/real_topology.py` and `data/real_dags.json.gz`.

## Verified Headline Results
- **Stopping subtle poisoning (`255c9afc`, `6a92c972`):**
  - Local checks (`T0_only` / `T2_only`) leak **100%** of poisons; 128-seed coverage fuzzing leaks **23.1%** average (`100%` on 3 obfuscated families).
  - Open-contract Lean equivalence (`16/16`) + Z3 SMT (`13/13`) + quarantine `W_inc` + `k=12` two-family quorum lowers leakage to **0.000% (Lean)** and **0.015% (Python)** (`96.7%–96.9%` benign acceptance), and fails closed at **0.016% (Lean)** / **0.052% (Python)** even when one entire model family is `100%` compromised.
- **Online minimal-cut dependency repair (`53664518`, `cc9d4d94`):**
  - On the `2,591`-module Lean 4 core graph (`100` held-out trials), online min-cut + `r=5` bounded retries cuts mean blast **775×** from **65.05%** (`96.37%` worst) to **0.084%** (`0.224%` worst) even at `10%` step repair failure (`+2.17` extra attempts/break).
  - Cuts real Lean 4 `.olean` rebuilds on a 24-module DAG by **60%** (`10 -> 4` modules). Where bottlenecks are permanently unsolvable (`p_unsolv=5%`), blast rebounds to `32.4%` and requires human escalation.
