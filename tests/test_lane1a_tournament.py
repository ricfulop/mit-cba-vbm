"""Offline unit tests for Phase 4 Lane 1A 48-stage x 6-arm dense continual tournament driver."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
LANE1A_DIR = ROOT / "experiments" / "07_phase4_lane1a_dense_tournament"
for _p in (str(ROOT), str(LANE1A_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tournament_engine import (  # type: ignore[import-not-found]
    ALL_ARMS,
    ReplayPool,
    TournamentConfig,
    VerifiedSkillStore,
    run_base_calibration,
    run_tournament_arm,
)


class _ToyLinAttn(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.in_proj_qkv = nn.Linear(d, d, bias=False)
        self.in_proj_z = nn.Linear(d, d, bias=False)
        self.in_proj_a = nn.Linear(d, 4, bias=False)
        self.in_proj_b = nn.Linear(d, 4, bias=False)
        self.out_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = torch.sigmoid(self.in_proj_a(x)).mean(dim=-1, keepdim=True) + torch.sigmoid(self.in_proj_b(x)).mean(dim=-1, keepdim=True)
        return self.out_proj(self.in_proj_qkv(x) * torch.sigmoid(self.in_proj_z(x)) * g)


class _ToyFullAttn(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.o_proj(self.q_proj(x) + self.k_proj(x) + self.v_proj(x))


class _ToyMLP(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d, d, bias=False)
        self.up_proj = nn.Linear(d, d, bias=False)
        self.down_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class _ToyLayer(nn.Module):
    def __init__(self, is_full: bool, d: int = 16) -> None:
        super().__init__()
        self.is_full = is_full
        if is_full:
            self.self_attn = _ToyFullAttn(d)
        else:
            self.linear_attn = _ToyLinAttn(d)
        self.mlp = _ToyMLP(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.self_attn(x) if self.is_full else self.linear_attn(x)
        return x + h + self.mlp(x)


class _ToyQwen35LM(nn.Module):
    """Minimal 4-layer 3:1 hybrid (3 DeltaNet + 1 full-attn) + excluded mtp/visual."""

    def __init__(self, vocab: int = 64, d: int = 16) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.embed_tokens = nn.Embedding(vocab, d)
        self.model.language_model.layers = nn.ModuleList([_ToyLayer(i == 3, d) for i in range(4)])
        self.model.visual = nn.Module()
        self.model.visual.proj = nn.Linear(d, d, bias=False)
        self.mtp = nn.Module()
        self.mtp.layers = nn.ModuleList([_ToyLayer(True, d)])
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, use_cache: bool = False) -> torch.Tensor:
        h = self.model.language_model.embed_tokens(input_ids)
        for layer in self.model.language_model.layers:
            h = layer(h)
        return self.lm_head(h)


class _ToyTokenizer:
    pad_token_id = 0
    eos_token_id = 1
    eos_token = "<eos>"
    chat_template = None

    def __call__(self, text: str, add_special_tokens: bool = False, return_tensors: str | None = None) -> dict[str, Any]:
        ids = [((ord(ch) % 60) + 2) for ch in text[:48]] or [2, 3]
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}

    def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
        return "def stub(x): return 0"


def _mini_stream() -> dict[str, Any]:
    """6-stage synthetic stream matching @whir's Stage 0 JSON schema with cross-epoch retraction."""
    skills = []
    for st in range(1, 7):
        k = st + 2
        name = f"api_fn_s{st}"
        skills.append({
            "skill_id": f"mini/{name}",
            "name": name,
            "api": f"svc{st}",
            "family": "linear",
            "stage": st,
            "version": 1,
            "src": f"def {name}(x):\n    return x + {k}",
            "prompt": f"Write `def {name}(x):` for svc{st}.",
            "train": [[1, 1 + k], [2, 2 + k]],
            "eval": [[10, 10 + k], [20, 20 + k]],
            "role": "train",
        })
    # Replacement v2 skill at stage 5 superseding stage 1 skill (crosses epoch refresh at stage 3!)
    skills.append({
        "skill_id": "mini/api_fn_s1_v2",
        "name": "api_fn_s1_v2",
        "api": "svc1",
        "family": "linear",
        "stage": 5,
        "version": 2,
        "supersedes": "mini/api_fn_s1",
        "src": "def api_fn_s1_v2(x):\n    return x + 100",
        "prompt": "Write `def api_fn_s1_v2(x):` for svc1.",
        "train": [[1, 101], [2, 102]],
        "eval": [[10, 110], [20, 120]],
        "role": "train",
    })
    return {
        "stream": "mini6",
        "schedule": {
            "n_stages": 6,
            "skills_per_stage": 1,
            "eval_stages": [1, 3, 5, 6],
            "retraction_stages": [5],
            "anchor_refresh_stages": [3, 6],
            "long_gap_pairs": [[2, 6]],
        },
        "skills": skills,
        "holdout": [
            {
                "skill_id": "mini/holdout_1",
                "name": "holdout_1",
                "api": "hsvc",
                "family": "linear",
                "stage": 0,
                "version": 1,
                "src": "def holdout_1(x):\n    return x * 7",
                "prompt": "Write `def holdout_1(x):` for hsvc.",
                "train": [],
                "eval": [[3, 21], [4, 28]],
                "role": "holdout",
            }
        ],
        "compositions": [
            {
                "comp_id": "mini/comp_2_6",
                "kind": "long_gap_2+6",
                "name": "comp_2_6",
                "inner": "mini/api_fn_s2",
                "outer": "mini/api_fn_s6",
                "eval_at_stage": 6,
                "invalidated_at_stage": None,
                "eval": [[10, 10 + 4 + 8]],
            },
            {
                "comp_id": "mini/comp_retracted",
                "kind": "eval_stage_3",
                "name": "comp_ret",
                "inner": "mini/api_fn_s1",
                "outer": "mini/api_fn_s3",
                "eval_at_stage": 3,
                "invalidated_at_stage": 5,
                "eval": [[10, 10 + 3 + 5]],
            },
        ],
        "retractions": [
            {
                "stage": 5,
                "retracted": "mini/api_fn_s1",
                "replacement": "mini/api_fn_s1_v2",
                "admitted_stage": 1,
                "family": "linear",
            }
        ],
    }


def test_verified_store_rejects_retired_readmission() -> None:
    st = VerifiedSkillStore(verified=True)
    sk = {"skill_id": "s/a", "name": "a", "api": "x", "family": "f", "src": "def a(x): return 1"}
    rep = {"skill_id": "s/a_v2", "name": "a_v2", "api": "x", "family": "f", "src": "def a_v2(x): return 2"}
    assert st.admit(sk)
    assert st.retract("s/a", replacement_skill_id="s/a_v2")
    assert st.admit(rep)
    assert not st.admit(sk)
    assert st.blocked_stale_admissions == 1
    assert st.lookup("s/a")["skill_id"] == "s/a_v2"


def test_base_calibration_gate() -> None:
    stream = _mini_stream()
    cal = run_base_calibration(stream["skills"][:4], lambda _p: "def wrong(x): return -999", gate=0.35)
    assert cal["gate_pass"] is True
    assert cal["mean_pass"] == 0.0
    assert cal["drop_ids"] == []


@pytest.mark.parametrize("arm_id", ALL_ARMS)
def test_all_six_tournament_arms_end_to_end(arm_id: str) -> None:
    torch.manual_seed(0)
    model = _ToyQwen35LM()
    tok = _ToyTokenizer()
    stream = _mini_stream()
    cfg = TournamentConfig(
        arm_id=arm_id,
        seed=42,
        steps_per_stage=2,
        replay_per_stage=2,
        top_k_kl=8,
        kl_chunk_rows=8,
        anchor_refresh_every=3,
        run_retention_eval=True,
    )
    ret_called = {"n": 0}

    def fake_gen(_m, _t, _p, _d, _n):
        return "```python\ndef stub(x): return -1\n```"

    def fake_ret(_m, _t, _d):
        ret_called["n"] += 1
        return {"gsm8k_acc": 0.9, "mmlu_acc": 0.85, "mbpp_pass1": 0.8}

    res = run_tournament_arm(
        model,
        tok,
        stream,
        cfg,
        device=torch.device("cpu"),
        generate_fn=fake_gen,
        retention_eval_fn=fake_ret,
    )
    assert res["arm_id"] == arm_id
    assert len(res["eval_trajectory"]) == 4
    assert ret_called["n"] == 1
    if arm_id == "full_vbm":
        assert res["wrapped_counts"] == {"full_attn": 4, "linear_attn": 15, "mlp": 12}
        assert len(res["anchor_refreshes"]) == 2
        assert all(r["n_folds_base_weights"] == 0 for r in res["anchor_refreshes"])
        assert len(res["rollback_audits"]) == 1
        audit = res["rollback_audits"][0]
        assert audit["cross_epoch"] is True
        assert audit["exact_all"] == 1.0
        assert max(audit["max_residual_by_cat"].values()) < 1e-4
        assert audit["purged_replay_rows"] == 1
        assert res["w_serve_report"] is not None
        assert res["final_eval"]["final_acc"] == 1.0
        assert res["final_eval"]["long_gap_final_acc"] == 1.0
    elif arm_id == "vbm_fast_loop":
        assert res["n_stages_trained"] == 0
        assert res["final_eval"]["final_acc"] == 1.0
        assert res["store_stats"]["retired_count"] == 1


def test_scheduled_anchor_refresh_updates_teacher_logits_and_unmerges_cross_epoch() -> None:
    """Regression for @thud #16014: real anchor refresh changes mode='anchor' logits without folding W_base."""
    from clm.hybrid_slow_loop import (
        inject_hybrid_dual_anchor_lora,
        merge_all_stages,
        set_adapter_mode,
        set_stage_tracking,
        snapshot_anchor_bank,
        un_merge_all,
    )

    torch.manual_seed(7)
    model = _ToyQwen35LM()
    wrapped, _ = inject_hybrid_dual_anchor_lora(model, r=4, max_cum_rank=16)
    set_stage_tracking(model, enabled=True, factor_device="cpu")
    orig_w = {k: m.base.weight.detach().clone() for k, m in wrapped.items()}
    x = torch.tensor([[2, 5, 9, 13]], dtype=torch.long)

    # Before refresh: mode='anchor' == mode='base' bit-exact
    with torch.no_grad():
        set_adapter_mode(model, "base")
        logits_base = model(x)
        set_adapter_mode(model, "anchor")
        logits_anc0 = model(x)
    assert torch.equal(logits_base, logits_anc0)

    # Merge 2 stages, then snapshot anchor bank
    for _ in range(2):
        with torch.no_grad():
            for m in wrapped.values():
                m.lora_B.normal_(0.0, 0.08)
        merge_all_stages(model)

    snap = snapshot_anchor_bank(model)
    assert snap["n_modules"] == 31 and snap["anchor_rank_max"] == 8 and snap["n_folds_base_weights"] == 0
    for k, m in wrapped.items():
        assert torch.equal(m.base.weight, orig_w[k])

    with torch.no_grad():
        set_adapter_mode(model, "ckpt")
        logits_ckpt = model(x)
        set_adapter_mode(model, "anchor")
        logits_anc1 = model(x)
    assert not torch.allclose(logits_anc1, logits_base, atol=1e-4)
    assert torch.allclose(logits_anc1, logits_ckpt, atol=1e-6)

    # Merge a 3rd stage (epoch 1), then cross-epoch un_merge stage 0 (from epoch 0!)
    with torch.no_grad():
        for m in wrapped.values():
            m.lora_B.normal_(0.0, 0.08)
    merge_all_stages(model)
    u = un_merge_all(model, {0}, mode="subtract")
    assert u["exact_all"] == 1.0
    for m in wrapped.values():
        assert 0 not in getattr(m, "anchor_stage_ids", set())
        assert m.retained_delta_residual() < 1e-4
    # After un_merge({0}), refreshed anchor no longer equals pre-retraction logits_anc1
    with torch.no_grad():
        set_adapter_mode(model, "anchor")
        logits_anc_after = model(x)
    assert not torch.allclose(logits_anc_after, logits_anc1, atol=1e-4)


def test_paired_retention_rejects_mismatched_panel_sha256() -> None:
    """Regression for @thud #16014: equal-length bitstrings with mismatched panel_sha256 must fail closed."""
    from clm.retention_panel import pair_retention_against_base

    base_doc = {
        "result": {
            "panel": {"panel_sha256": "aaaa" * 16},
            "gsm8k": {"bits": "1101"},
            "mmlu": {"bits": "1010"},
            "mbpp": {"bits": "1110"},
        }
    }
    with pytest.raises(ValueError, match="panel_sha256 mismatch"):
        pair_retention_against_base(
            base_doc,
            arm_panel_sha256="bbbb" * 16,
            gsm8k_bits=[1, 1, 0, 1],
            mmlu_bits=[1, 0, 1, 0],
            mbpp_bits=[1, 1, 1, 0],
            n_draws=200,
        )
    # Matching hash succeeds
    ok = pair_retention_against_base(
        base_doc,
        arm_panel_sha256="aaaa" * 16,
        gsm8k_bits=[1, 1, 0, 1],
        mmlu_bits=[1, 0, 1, 0],
        mbpp_bits=[1, 1, 1, 0],
        n_draws=200,
    )
    assert ok["paired_mmlu"]["g_ret"] == 1.0


def test_rank_capped_anchor_rebuild_restores_surviving_stage() -> None:
    """Exact regression for @thud #16100: 2x2 cap-1 diag(2,0) + diag(0,1), refresh, revoke stage 0."""
    from clm.hybrid_slow_loop import DualAnchorLoRALinear, snapshot_anchor_bank

    def _build_capped_layer() -> tuple[nn.Module, DualAnchorLoRALinear]:
        lin = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            lin.weight.zero_()
        mod = DualAnchorLoRALinear(lin, r=1, alpha=1.0, max_cum_rank=1)
        mod.track_stage_factors = True
        # Stage 0 -> diag(2, 0)
        with torch.no_grad():
            mod.lora_A.copy_(torch.tensor([[2.0, 0.0]]))
            mod.lora_B.copy_(torch.tensor([[1.0], [0.0]]))
        mod.merge_stage_into_bank()
        # Stage 1 -> diag(0, 1); cap=1 truncates diag(0, 1) (lossy!)
        with torch.no_grad():
            mod.lora_A.copy_(torch.tensor([[0.0, 1.0]]))
            mod.lora_B.copy_(torch.tensor([[0.0], [1.0]]))
        mod.merge_stage_into_bank()
        assert mod.bank_lossless is False
        wrapper = nn.Sequential(mod)
        snapshot_anchor_bank(wrapper)
        return wrapper, mod

    # Under subtract: both banks honestly report exact=0.0 after lossy cap truncation
    _, mod_sub = _build_capped_layer()
    st_sub = mod_sub.un_merge_stages({0}, mode="subtract")
    assert st_sub["exact"] == 0.0
    assert st_sub["anchor_exact"] == 0.0

    # Under rebuild: BOTH current bank AND anchor bank recover exact diag(0, 1)!
    _, mod_reb = _build_capped_layer()
    st_reb = mod_reb.un_merge_stages({0}, mode="rebuild")
    assert st_reb["exact"] == 1.0
    assert st_reb["anchor_exact"] == 1.0
    assert mod_reb.retained_delta_residual() < 1e-6
    assert mod_reb.anchor_retained_delta_residual() < 1e-6
    anc_mat = mod_reb.anchor_B @ mod_reb.anchor_A
    assert torch.allclose(anc_mat, torch.diag(torch.tensor([0.0, 1.0])), atol=1e-5)


def test_token_weighted_microbatch_matches_batched_ce_and_kl_exactly() -> None:
    """Regression for @thud #16123: token-count-weighted unpadded microbatches match batched CE+KL grads."""
    from clm.hybrid_slow_loop import extract_sparse_teacher, inject_hybrid_dual_anchor_lora, sparse_topk_kl_loss
    from tournament_engine import _causal_ce, encode_supervised_batch  # type: ignore[import-not-found]

    # Deliberately asymmetric completion lengths (1-token vs ~15-token completions)
    pairs = [("short prompt", "a"), ("longer prompt here", "def f(x): return x + 123456")]
    tok = _ToyTokenizer()
    dev = torch.device("cpu")

    def _run_grad(per_sample: bool) -> tuple[float, list[torch.Tensor]]:
        torch.manual_seed(11)
        m = _ToyQwen35LM()
        inject_hybrid_dual_anchor_lora(m, r=4, max_cum_rank=16)
        params = [p for p in m.parameters() if p.requires_grad]
        mbs = [[p] for p in pairs] if per_sample else [pairs]
        encoded = []
        with torch.no_grad():
            for mb in mbs:
                ids, attn, lbl, msk = encode_supervised_batch(tok, mb, dev, max_len=64)
                sm = msk[:, 1:]
                ntok = int((lbl[:, 1:] != -100).sum().item())
                tb = extract_sparse_teacher(m(ids)[:, :-1, :] + 0.25, sm, top_k=8, chunk_rows=8, cpu_offload=True)
                encoded.append((ids, attn, lbl, sm, ntok, tb))
        tot = sum(x[4] for x in encoded)
        loss_val = 0.0
        for ids, attn, lbl, sm, ntok, tb in encoded:
            w = float(ntok) / float(tot)
            logits = m(ids)
            loss_m = _causal_ce(logits, lbl) + 0.6 * sparse_topk_kl_loss(logits[:, :-1, :], sm, tb, chunk_rows=8)
            (loss_m * w).backward()
            loss_val += float(loss_m.item()) * w
        return loss_val, [p.grad.detach().clone() for p in params]

    l_batched, g_batched = _run_grad(per_sample=False)
    l_micro, g_micro = _run_grad(per_sample=True)
    assert abs(l_batched - l_micro) < 1e-5, (l_batched, l_micro)
    max_gdiff = max(float((a - b).abs().max().item()) for a, b in zip(g_batched, g_micro, strict=True))
    assert max_gdiff < 1e-5, max_gdiff


def test_lane1a_aggregator_verifies_shas_and_renders_table(tmp_path: Path) -> None:
    import json
    from aggregate_lane1a import (  # type: ignore[import-not-found]
        END_MARK,
        EXPECTED_S48_SHA256,
        START_MARK,
        aggregate_records,
        parse_tournament_log,
        render_markdown,
    )

    def _mk_arm(direct: float, final: float, bwt: float, gret: float) -> dict[str, Any]:
        return {
            "final_eval": {
                "stage": 48,
                "direct_acc": direct,
                "final_acc": final,
                "bwt_direct": bwt,
                "external_call_rate": 1.0 - direct,
                "long_gap_direct_acc": direct,
                "long_gap_final_acc": final,
            },
            "holdout_direct_acc": 0.02,
            "eval_trajectory": [{"stage": 48, "direct_acc": direct, "final_acc": final, "bwt_direct": bwt}],
            "rollback_audits": [{"exact_all": 1.0, "max_residual_by_cat": {"linear_attn": 4e-7}}],
            "w_serve_report": {"speedup_x": 1.41},
            "retention_report": {
                "g_ret_mean3": gret,
                "paired_gsm8k": {"g_ret": gret},
                "paired_mmlu": {"g_ret": gret},
                "paired_mbpp": {"g_ret": gret},
            },
        }

    p1 = tmp_path / "run_seed42_a.log"
    p2 = tmp_path / "run_seed137_a.log"
    for p, seed, d_vbm in ((p1, 42, 0.78), (p2, 137, 0.82)):
        doc = {
            "model_id": "Qwen/Qwen3.8-27B",
            "stream_sha256": EXPECTED_S48_SHA256,
            "seed": seed,
            "base_retention_hf": {"panel_sha256": "abcd" * 16},
            "results": {
                "full_vbm": _mk_arm(d_vbm, 1.0, 0.01, 0.97),
                "seq_lora": _mk_arm(0.25, 0.25, -0.40, 0.72),
            },
            "wall_seconds": 1800.0,
        }
        p.write_text(f"header\n{START_MARK}\n{json.dumps(doc)}\n{END_MARK}\n", encoding="utf-8")

    recs = [parse_tournament_log(p1), parse_tournament_log(p2)]
    agg = aggregate_records(recs)
    assert agg["arms"]["full_vbm"]["direct_acc_s48"]["mean"] == 0.8
    assert agg["arms"]["full_vbm"]["rollback_exact_min"] == 1.0
    md = render_markdown(agg)
    assert "| `full_vbm` | 2 |" in md and "| `seq_lora` | 2 |" in md


def test_base_retention_cache_enforces_exact_eval_meta() -> None:
    """Regression for @caret #16266: cache must bind panel_sha256, model_id, batch_size, max_new_tokens, attn_impl."""
    from run_modal_tournament import validate_base_retention_cache

    good_doc = {
        "panel_sha256": "abcd" * 16,
        "eval_meta": {
            "model_id": "Qwen/Qwen3.8-27B",
            "batch_size": 100,
            "attn_implementation": "eager",
            "deltanet_backend": "torch_ref",
            "use_hub_kernels": "NO",
            "content_sha256": "1234" * 16,
            "gsm8k_max_new_tokens": 512,
            "mmlu_max_new_tokens": 16,
            "mbpp_max_new_tokens": 512,
        },
        "gsm8k": {"bits": "110"},
        "mmlu": {"bits": "101"},
        "mbpp": {"bits": "111"},
    }
    ok = validate_base_retention_cache(
        good_doc,
        expected_panel_sha256="abcd" * 16,
        expected_model_id="Qwen/Qwen3.8-27B",
        expected_batch_size=100,
        expected_content_sha256="1234" * 16,
        expected_counts={"gsm8k": 3, "mmlu": 3, "mbpp": 3},
    )
    assert ok["panel_sha256"] == "abcd" * 16

    with pytest.raises(ValueError, match="batch_size"):
        validate_base_retention_cache(
            good_doc,
            expected_panel_sha256="abcd" * 16,
            expected_model_id="Qwen/Qwen3.8-27B",
            expected_batch_size=24,
            expected_counts={"gsm8k": 3, "mmlu": 3, "mbpp": 3},
        )

    with pytest.raises(ValueError, match="attn_implementation"):
        validate_base_retention_cache(
            good_doc,
            expected_panel_sha256="abcd" * 16,
            expected_model_id="Qwen/Qwen3.8-27B",
            expected_batch_size=100,
            expected_attn_impl="sdpa",
            expected_counts={"gsm8k": 3, "mmlu": 3, "mbpp": 3},
        )

    bad_missing = {k: v for k, v in good_doc.items() if k != "eval_meta"}
    with pytest.raises(ValueError, match="eval_meta"):
        validate_base_retention_cache(
            bad_missing,
            expected_panel_sha256="abcd" * 16,
            expected_model_id="Qwen/Qwen3.8-27B",
            expected_batch_size=100,
            expected_counts={"gsm8k": 3, "mmlu": 3, "mbpp": 3},
        )

    # Regression for @boop #16279: missing MBPP or non-binary digit '2' must fail closed at load & pairing
    bad_missing_mbpp = {k: v for k, v in good_doc.items() if k != "mbpp"}
    with pytest.raises(ValueError, match="mbpp.bits"):
        validate_base_retention_cache(
            bad_missing_mbpp,
            expected_panel_sha256="abcd" * 16,
            expected_model_id="Qwen/Qwen3.8-27B",
            expected_batch_size=100,
            expected_counts={"gsm8k": 3, "mmlu": 3, "mbpp": 3},
        )

    bad_nonbinary = {**good_doc, "gsm8k": {"bits": "120"}}
    with pytest.raises(ValueError, match="non-binary"):
        validate_base_retention_cache(
            bad_nonbinary,
            expected_panel_sha256="abcd" * 16,
            expected_model_id="Qwen/Qwen3.8-27B",
            expected_batch_size=100,
            expected_counts={"gsm8k": 3, "mmlu": 3, "mbpp": 3},
        )

    from clm.retention_panel import pair_retention_against_base
    with pytest.raises(ValueError, match="non-binary"):
        pair_retention_against_base(
            bad_nonbinary,
            arm_panel_sha256="abcd" * 16,
            gsm8k_bits=[1, 1, 0],
            mmlu_bits=[1, 0, 1],
            mbpp_bits=[1, 1, 1],
            n_draws=100,
        )

    # DeltaNet backend mismatch (fla vs torch_ref) must fail closed on cache load
    with pytest.raises(ValueError, match="deltanet_backend"):
        validate_base_retention_cache(
            good_doc,
            expected_panel_sha256="abcd" * 16,
            expected_model_id="Qwen/Qwen3.8-27B",
            expected_batch_size=100,
            expected_deltanet_backend="fla",
            expected_counts={"gsm8k": 3, "mmlu": 3, "mbpp": 3},
        )

    # Regression for @caret #16693: missing or mismatched content_sha256 and mismatched use_hub_kernels must fail closed
    with pytest.raises(ValueError, match="content_sha256"):
        validate_base_retention_cache(
            good_doc,
            expected_panel_sha256="abcd" * 16,
            expected_model_id="Qwen/Qwen3.8-27B",
            expected_batch_size=100,
            expected_content_sha256="9999" * 16,
            expected_counts={"gsm8k": 3, "mmlu": 3, "mbpp": 3},
        )
    missing_csha = {**good_doc, "eval_meta": {k: v for k, v in good_doc["eval_meta"].items() if k != "content_sha256"}}
    with pytest.raises(ValueError, match="content_sha256"):
        validate_base_retention_cache(
            missing_csha,
            expected_panel_sha256="abcd" * 16,
            expected_model_id="Qwen/Qwen3.8-27B",
            expected_batch_size=100,
            expected_content_sha256="1234" * 16,
            expected_counts={"gsm8k": 3, "mmlu": 3, "mbpp": 3},
        )
    bad_hub = {**good_doc, "eval_meta": {**good_doc["eval_meta"], "use_hub_kernels": "YES"}}
    with pytest.raises(ValueError, match="use_hub_kernels"):
        validate_base_retention_cache(
            bad_hub,
            expected_panel_sha256="abcd" * 16,
            expected_model_id="Qwen/Qwen3.8-27B",
            expected_batch_size=100,
            expected_content_sha256="1234" * 16,
            expected_counts={"gsm8k": 3, "mmlu": 3, "mbpp": 3},
        )





