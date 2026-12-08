# 04 — Slow-Loop Weight Consolidation (3B to 14B, 12 to 24 Stages)

Snapshots of all pretrained dual-anchor LoRA consolidation experiments across 1D coding, 24-stage horizons, 2D math (`Z_32^2`), and open-ended Python + Lean 4 (extracted from pinned commits `4441b60`, `0af563c`, and `f184ee9`).

## Contents
- `coder_lora_12_and_24_stage.py` — 1D coding DSL across 12 and 24 sequential stages, testing `dual` vs. `SPECTRUM` and `fp32` bank (`cap192` / `cap768`) vs. periodic `bfloat16` folding (`fold6`) (`4441b60`).
- `math_suite_v2_3b.py` — 2D `Z_32^2` Instruct slow-loop suite with replay controls (`0af563c`).
- `lane3_mixed_curriculum.py`, `lane3_lean_*.py` — Mixed WASI Python + Lean 4 consolidation from 3B to 14B plus 7B fixed practice curriculum (`f184ee9`).
- `lib/` — `lane_b_subcall_filter.py`, `lane3_python_tasks.py`, `lane3_python_scoring.py`, `lane3_python_v2_practice.py`.

## Verified Headline Results
- **1D Coding (3B `n=3` `3515ee54`; 7B `n=2` `5eb15a04`):** Dual-anchor held-out transfer hits **75.7%** (3B, `BWT +3.6 pp`, `G_ret 95.2%`) and **80.6%** (7B, `BWT +4.1 pp`, `G_ret 98.5%`), vs. sequential fine-tuning at `31.8% / -38.4 pp` and `37.7% / -43.1 pp`. `SPECTRUM` shows no significant edge over `dual`.
- **24-Stage Horizon (`n=3`, `533a7abe`, `3f6d645e`, `3318c326`, `4ef5dd8f`):** Periodic `bf16` folding drops general retention by `-8.0` to `-10.4 pp`, while un-folded `dual/cap192` clears the `0.92` group bar (`94.2%`). Lossless `cap768` drops retention to `82.0%`.
- **2D Math (`bf58dd84`, `b433d4bf`, `10ff947c`):** 3-seed VBM achieves **86.5%** unseen transfer (`3-hop 75.0%`), `G_ret 96.9%` (clipped), and marginal `BWT = -2.84 pp`; increasing replay `4 -> 8` (`10ff947c`) did not improve BWT (`-4.92 pp`).
- **Mixed Python + Lean 4 (3B→7B→14B `ae99dca9`, `d9a17b14`, `d0a227a4`; 7B practice `d3bf9417`):** Scales monotonically (`S_seen 33.3% → 50.0% → 58.3%`, `S_held 0% → 8.3% → 16.7%`, `BWT -18.2 → -9.1 → 0.0 pp`). At 14B, general drift vanishes (`99.6% vs. 99.7%`), yet sequential fine-tuning still suffers `-36.4 pp` skill forgetting. On 7B practice curriculum, VBM reaches **33.3% (`4/12`)** including our first kernel-accepted held-out Lean 4 proof (`lean/natural_target_sign_cases`).
