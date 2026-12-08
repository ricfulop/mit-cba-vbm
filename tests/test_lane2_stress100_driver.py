"""Offline tests for Lane 2 100-stage asymptotic stress-curve driver (8.33x rank turnover, s100, rebuild rollback)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
DRIVER_DIR = ROOT / "experiments" / "08_phase4_lane2_stress100"
if str(DRIVER_DIR) not in sys.path:
    sys.path.insert(0, str(DRIVER_DIR))

from stress100_driver import (  # noqa: E402
    AnchorRefreshLoRALinear,
    Stress100Config,
    is_qwen4_selective_shared_moe_target,
    load_s100_stream,
    ols_retention_slope,
    run_stress100_arm,
)

STAGE0_ARTIFACT_DIR = Path("/Users/ricfulop/.local/share/openresearch/files/scratch-d9c7b0d2/stage0_python_suite")


class _ToyQwen4HybridMoE(nn.Module):
    def __init__(self, d: int = 24, vocab: int = 64) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList()
        # Layer 0: Gated DeltaNet + shared_expert + frozen router & routed_experts
        l0 = nn.Module()
        l0.linear_attn = nn.Module()
        l0.linear_attn.in_proj_qkv = nn.Linear(d, d, bias=False)
        l0.linear_attn.out_proj = nn.Linear(d, d, bias=False)
        l0.shared_expert = nn.Module()
        l0.shared_expert.gate_proj = nn.Linear(d, d, bias=False)
        l0.shared_expert.down_proj = nn.Linear(d, d, bias=False)
        l0.mlp = nn.Module()
        l0.mlp.gate = nn.Linear(d, 4, bias=False)
        # Fused 3D routed expert parameters + PLE shard matching real Qwen4-35B-A3B layout
        l0.mlp.experts = nn.Module()
        l0.mlp.experts.gate_up_proj = nn.Parameter(torch.randn(8, 2 * d, d) * 0.05)
        l0.mlp.experts.down_proj = nn.Parameter(torch.randn(8, d, d) * 0.05)
        l0.ple = nn.Module()
        l0.ple.ple_embedding = nn.Module()
        l0.ple.ple_embedding.ngram_embedding = nn.Module()
        l0.ple.ple_embedding.ngram_embedding.shard_0 = nn.Embedding(64, d)
        self.layers.append(l0)
        # Layer 1: Full attention + shared_expert + mtp (must be excluded!)
        l1 = nn.Module()
        l1.self_attn = nn.Module()
        l1.self_attn.q_proj = nn.Linear(d, d, bias=False)
        l1.self_attn.o_proj = nn.Linear(d, d, bias=False)
        l1.shared_expert = nn.Module()
        l1.shared_expert.up_proj = nn.Linear(d, d, bias=False)
        l1.shared_expert.down_proj = nn.Linear(d, d, bias=False)
        self.layers.append(l1)
        self.mtp = nn.Module()
        self.mtp.q_proj = nn.Linear(d, d, bias=False)
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.embed(ids)
        l0, l1 = self.layers[0], self.layers[1]
        h = h + l0.linear_attn.out_proj(l0.linear_attn.in_proj_qkv(h))
        h = h + l0.shared_expert.down_proj(torch.relu(l0.shared_expert.gate_proj(h)))
        gate_w = torch.softmax(l0.mlp.gate(h), dim=-1).mean(dim=-1, keepdim=True)
        gu = torch.matmul(h, l0.mlp.experts.gate_up_proj[0].t())
        g, u = gu.chunk(2, dim=-1)
        exp_out = torch.matmul(torch.relu(g) * u, l0.mlp.experts.down_proj[0].t())
        h = h + 0.05 * gate_w * exp_out
        h = h + l1.self_attn.o_proj(l1.self_attn.q_proj(h))
        h = h + l1.shared_expert.down_proj(torch.relu(l1.shared_expert.up_proj(h)))
        return self.lm_head(h)


def test_qwen4_target_filter_and_thud_rank_cap_rebuild_regression() -> None:
    assert is_qwen4_selective_shared_moe_target("model.layers.0.linear_attn.in_proj_qkv")
    assert is_qwen4_selective_shared_moe_target("model.layers.3.self_attn.q_proj")
    assert is_qwen4_selective_shared_moe_target("model.layers.1.shared_expert.down_proj")
    assert not is_qwen4_selective_shared_moe_target("model.layers.0.mlp.gate")
    assert not is_qwen4_selective_shared_moe_target("model.layers.0.mlp.experts.0.gate_proj")
    assert not is_qwen4_selective_shared_moe_target("mtp.layers.0.self_attn.q_proj")
    assert not is_qwen4_selective_shared_moe_target("model.visual.blocks.0.q_proj")
    assert not is_qwen4_selective_shared_moe_target("model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_0")
    assert not is_qwen4_selective_shared_moe_target("model.language_model.embed_tokens")
    assert not is_qwen4_selective_shared_moe_target("lm_head")

    # @thud #16100 counterexample: 2x2 layer, cap=1, stage 0 = diag(2,0), stage 1 = diag(0,1).
    # Refresh at stage 1 keeps only stage 0 due to cap=1. Revoking stage 0 with mode='rebuild'
    # MUST restore diag(0,1) in BOTH cum and anchor banks (residual < 1e-6).
    lin = nn.Linear(2, 2, bias=False)
    lin.weight.data.zero_()
    mod = AnchorRefreshLoRALinear(lin, r=1, max_cum_rank=1)
    mod.lora_B.data.copy_(torch.tensor([[2.0], [0.0]]))
    mod.lora_A.data.copy_(torch.tensor([[1.0, 0.0]]))
    mod.commit_stage(0)
    mod.lora_B.data.copy_(torch.tensor([[0.0], [1.0]]))
    mod.lora_A.data.copy_(torch.tensor([[0.0, 1.0]]))
    mod.commit_stage(1)
    mod.snapshot_anchor_bank()

    st = mod.un_merge_stages({0}, mode="rebuild")
    expected = torch.diag(torch.tensor([0.0, 1.0]))
    assert float(((mod.cum_B @ mod.cum_A) - expected).abs().max().item()) < 1e-6
    assert float(((mod.anchor_B @ mod.anchor_A) - expected).abs().max().item()) < 1e-6
    assert st["exact"] == 1.0 and st["anchor_exact"] == 1.0


def test_full_100_stage_stress_curve_on_real_s100_manifest() -> None:
    if (STAGE0_ARTIFACT_DIR / "s100" / "schedule.json").exists():
        s100 = load_s100_stream(STAGE0_ARTIFACT_DIR)
        assert s100["counts"]["n_stages"] == 100
        assert s100["counts"]["total_skills_rows"] >= 300
        assert s100["schedule"]["anchor_refresh_stages"] == [16, 32, 48, 64, 80, 96]
        assert s100["schedule"]["retraction_stages"] == [12, 30, 60, 85]
        assert s100["schedule"]["long_gap_pairs"] == [[5, 45], [5, 90]]
    else:
        s100 = {
            "stream_sha256": "synthetic",
            "schedule": {
                "n_stages": 100,
                "anchor_refresh_stages": [16, 32, 48, 64, 80, 96],
                "retraction_stages": [12, 30, 60, 85],
                "eval_stages": [1, 5, 6, 12, 24, 36, 45, 48, 60, 72, 85, 90, 100],
                "long_gap_pairs": [[5, 45], [5, 90]],
            },
            "skills_by_stage": {s: [{"skill_id": f"s{s}_a"}] for s in range(1, 101)},
            "retractions_by_stage": {
                12: [{"admitted_stage": 4, "retracted": "s4_a"}],
                30: [{"admitted_stage": 10, "retracted": "s10_a"}],
                60: [{"admitted_stage": 25, "retracted": "s25_a"}],
                85: [{"admitted_stage": 50, "retracted": "s50_a"}],
            },
            "compositions_by_stage": {},
            "holdout": [],
        }

    def batch_fn(stage_idx: int, skills: list[dict], seed: int):
        g = torch.Generator().manual_seed(seed * 1000 + stage_idx)
        x = torch.randint(0, 64, (2, 6), generator=g)
        y = torch.randint(0, 64, (2, 6), generator=g)
        m = torch.ones((2, 6), dtype=torch.bool)
        return x, y, m

    def eval_fn(model: nn.Module, stage_1based: int, stream: dict, retracted: set[str]) -> dict[str, float]:
        x = torch.arange(6).unsqueeze(0)
        logits = model(x)
        assert torch.isfinite(logits).all()
        out = {"current_acc": 0.45, "early_retention": 0.90, "overall_acc": 0.85}
        if stage_1based == 45:
            out["comp_5_45"] = 0.80
        if stage_1based == 90:
            out["comp_5_90"] = 0.78
        return out

    # Use r=2, max_cum_rank=24 -> exact 100 * 2 / 24 = 8.333x rank-bank turnover!
    m_seq = _ToyQwen4HybridMoE(d=24, vocab=64)
    res_seq = run_stress100_arm(
        model=m_seq,
        s100=s100,
        batch_for_stage=batch_fn,
        eval_fn=eval_fn,
        cfg=Stress100Config(arm="arm_seq_lora", seed=42, lora_r=2, max_cum_rank=24, steps_per_stage=1, lr=1e-3, top_k=16, chunk_rows=6),
    )

    m_vbm = _ToyQwen4HybridMoE(d=24, vocab=64)
    res_vbm = run_stress100_arm(
        model=m_vbm,
        s100=s100,
        batch_for_stage=batch_fn,
        eval_fn=eval_fn,
        cfg=Stress100Config(arm="arm_full_vbm_anchor_refresh", seed=42, lora_r=2, max_cum_rank=24, steps_per_stage=1, lr=1e-3, replay_k=2, top_k=16, chunk_rows=6),
    )

    assert res_seq["final_rank_bank_turnover"] == 8.333
    assert res_vbm["final_rank_bank_turnover"] == 8.333
    assert res_vbm["n_wrapped_bf16"] == 8  # 2 DeltaNet + 2 full_attn + 4 shared_expert; 0 router/experts/mtp/ple/lm_head
    # Full complement audit covers EVERY frozen param (embed + router + 2 fused 3D experts + PLE + mtp + lm_head = 7) with 0 unaudited!
    assert res_vbm["frozen_moe_tensors_checked"] == 7 and res_vbm["frozen_moe_tensors_mutated"] == 0
    assert res_vbm["frozen_audit_unaudited_params"] == 0
    assert res_vbm["frozen_audit_coverage"]["unaudited_params"] == 0
    # Verify on-device fingerprint catches a 1-element tamper on fused 3D expert weights
    from stress100_driver import checksum_frozen_moe_params
    fp_before = checksum_frozen_moe_params(m_vbm)
    with torch.no_grad():
        m_vbm.layers[0].mlp.experts.gate_up_proj[3, 5, 7] += 0.125
    fp_after = checksum_frozen_moe_params(m_vbm)
    assert fp_before["layers.0.mlp.experts.gate_up_proj"] != fp_after["layers.0.mlp.experts.gate_up_proj"]
    assert res_vbm["anchor_refreshes_done"] == [16, 32, 48, 64, 80, 96]
    assert len(res_vbm["retraction_events"]) == 4
    # Verify collateral re-admission recovers every surviving innocent sibling while NEVER resurrecting
    # any previously retracted v1 skill (e.g. when two skills from the same stage retract at stages 12 & 30).
    if s100["stream_sha256"] != "synthetic":
        cum_retracted: set[str] = set()
        for ev in res_vbm["retraction_events"]:
            cum_retracted.update(ev["retracted_skill_ids"])
            assert len(ev["collateral_readmitted_ids"]) >= 2
            assert set(ev["collateral_readmitted_ids"]).isdisjoint(cum_retracted)
    assert len(res_vbm["eval_trajectory"]) == 13
    assert res_vbm["midrun_frozen_audits"] == [{"stage": 48, "checked": 7, "mutated": 0}]
    assert res_vbm["stage5_plus_45_comp"] == 0.80 and res_vbm["stage5_plus_90_comp"] == 0.78
    assert ols_retention_slope([(10, 0.9), (50, 0.9), (100, 0.9)]) == 0.0
    # Verify exact 10-skill never-retracted survivor cohort size in vendored s100 (@boop #16590)
    s100_vendored = load_s100_stream(DRIVER_DIR / "data")
    ever_ret = {str(ev["retracted"]) for rows in s100_vendored["retractions_by_stage"].values() for ev in rows}
    drop_ids = set(s100_vendored["scoring_filter"]["excluded_skill_ids"])
    early_all = [str(sk["skill_id"]) for st in range(1, 6) for sk in s100_vendored["skills_by_stage"][st]]
    early_survivors = [sid for sid in early_all if sid not in ever_ret and sid not in drop_ids]
    assert len(early_all) == 15 and len(early_survivors) == 10


def test_unequal_1tok_3tok_microbatch_exact_gradient_parity() -> None:
    """Reproduces @thud #16123 1-token/3-token control: bsz=1 token-weighted == batched token-mean (<1e-6)."""
    import copy
    import torch.nn.functional as F
    from stress100_driver import (
        exact_sparse_topk_kl_loss,
        extract_exact_sparse_teacher,
        token_weighted_microbatch_backward,
    )

    torch.manual_seed(123)
    m_batched = _ToyQwen4HybridMoE(d=16, vocab=32)
    m_micro = copy.deepcopy(m_batched)

    x = torch.randint(0, 32, (2, 4))
    y = torch.randint(0, 32, (2, 4))
    # Row 0 has 1 active token; Row 1 has 3 active tokens (exact @thud #16123 unequal-weight test)
    mask = torch.tensor([[True, False, False, False], [True, True, True, False]])
    with torch.no_grad():
        t_logits = torch.randn(2, 4, 32)
        t_anc = extract_exact_sparse_teacher(t_logits, mask, top_k=8, chunk_rows=4, cpu_offload=False)
        t_ckpt = extract_exact_sparse_teacher(t_logits * 0.5, mask, top_k=8, chunk_rows=4, cpu_offload=False)

    # Batched reference
    m_batched.zero_grad(set_to_none=True)
    lb = m_batched(x)
    loss_b = (
        F.cross_entropy(lb[mask].float(), y[mask])
        + 0.5 * exact_sparse_topk_kl_loss(lb, mask, t_anc, chunk_rows=4)
        + 0.25 * exact_sparse_topk_kl_loss(lb, mask, t_ckpt, chunk_rows=4)
    )
    loss_b.backward()

    # Unpadded bsz=1 exact token-weighted path
    m_micro.zero_grad(set_to_none=True)
    loss_m = token_weighted_microbatch_backward(
        model=m_micro,
        x_in=x,
        y_tgt=y,
        r_mask=mask,
        t_anchor=t_anc,
        t_ckpt=t_ckpt,
        lam_anchor=0.5,
        lam_ckpt=0.25,
        chunk_rows=4,
    )
    assert abs(loss_m - float(loss_b.item())) < 1e-5
    max_gdiff = max(
        float((p1.grad - p2.grad).abs().max().item())
        for p1, p2 in zip(m_batched.parameters(), m_micro.parameters())
        if p1.grad is not None and p2.grad is not None
    )
    assert max_gdiff < 1e-5


def test_parse_and_derive_qwen4_targets_from_whir_hf_leaf_modules() -> None:
    """Validates exact parsing of @whir d62b3ea5 chunked `hf_leaf_modules` including Qwen Sparse Attention."""
    from stress100_driver import derive_qwen4_targets_from_hf_leaf_modules, parse_hf_leaf_modules_log

    fake_log = "\n".join(
        [
            '{"event":"hf_leaf_modules","data":{"part":1,"rows":['
            '["model.language_model.layers.{i}.self_attn.q_proj",["Linear",10]],'
            '["model.language_model.layers.{i}.self_attn.k_proj",["Linear",10]],'
            '["model.language_model.layers.{i}.self_attn.v_proj",["Linear",10]],'
            '["model.language_model.layers.{i}.self_attn.o_proj",["Linear",10]],'
            '["model.language_model.layers.{i}.self_attn.indexer.index_qk_proj",["Linear",10]],'
            '["model.language_model.layers.{i}.self_attn.q_norm",["Qwen4RMSNorm",10]],'
            '["model.language_model.layers.{i}.linear_attn.in_proj_qkv",["Linear",30]],'
            '["model.language_model.layers.{i}.linear_attn.in_proj_z",["Linear",30]],'
            '["model.language_model.layers.{i}.linear_attn.in_proj_a",["Linear",30]],'
            '["model.language_model.layers.{i}.linear_attn.in_proj_b",["Linear",30]],'
            '["model.language_model.layers.{i}.linear_attn.out_proj",["Linear",30]],'
            '["model.language_model.layers.{i}.linear_attn.conv1d",["Conv1d",30]],'
            '["model.language_model.layers.{i}.mlp.shared_expert.gate_proj",["Linear",40]],'
            '["model.language_model.layers.{i}.mlp.shared_expert.up_proj",["Linear",40]],'
            '["model.language_model.layers.{i}.mlp.shared_expert.down_proj",["Linear",40]]'
            ']}}',
            '{"event":"hf_leaf_modules","data":{"part":2,"rows":['
            '["model.language_model.layers.{i}.mlp.gate",["Linear",40]],'
            '["model.language_model.layers.{i}.mlp.shared_expert_gate",["Linear",40]],'
            '["model.language_model.layers.{i}.mlp.experts.0.gate_proj",["Linear",40]],'
            '["model.language_model.layers.{i}.ple.ple_embedding.proj",["Linear",40]],'
            '["model.visual.blocks.{i}.attn.qkv",["Linear",24]],'
            '["vision_tower.layers.{i}.self_attn.q_proj",["Linear",12]],'
            '["multi_modal_projector.linear_1",["Linear",1]],'
            '["mtp.layers.{i}.self_attn.q_proj",["Linear",1]],'
            '["lm_head",["Linear",1]],'
            '["model.language_model.embed_tokens",["Embedding",1]]'
            ']}}',
        ]
    )
    rows = parse_hf_leaf_modules_log(fake_log)
    assert len(rows) == 25
    derived = derive_qwen4_targets_from_hf_leaf_modules(rows)
    assert ".self_attn.indexer.index_qk_proj" not in derived["target_tokens"]
    assert ".linear_attn.in_proj_qkv" in derived["target_tokens"]
    assert ".shared_expert.down_proj" in derived["target_tokens"]
    assert len(derived["target_tokens"]) == 12
    assert derived["counts_by_family"] == {"self_attn": 40, "linear_attn": 150, "shared_expert": 120}
    assert derived["total_expected_wrapped"] == 310
    # All 10 frozen Linear patterns (QSA indexer, router, shared_expert_gate, expert, ple, visual, vision_tower, mm_proj, mtp, lm_head) rejected!
    rejected_pats = {r["pattern"] for r in derived["rejected_linears"]}
    assert "model.language_model.layers.{i}.self_attn.indexer.index_qk_proj" in rejected_pats
    assert "model.language_model.layers.{i}.ple.ple_embedding.proj" in rejected_pats
    assert "mtp.layers.{i}.self_attn.q_proj" in rejected_pats
    assert "model.visual.blocks.{i}.attn.qkv" in rejected_pats
    assert "vision_tower.layers.{i}.self_attn.q_proj" in rejected_pats
    assert "multi_modal_projector.linear_1" in rejected_pats
    assert "model.language_model.layers.{i}.mlp.gate" in rejected_pats
    assert "model.language_model.layers.{i}.mlp.shared_expert_gate" in rejected_pats
    assert len(rejected_pats) == 10


def test_complement_audit_and_lora_only_trainable_guard_close_whir_16253_16277() -> None:
    """Closes @whir #16253 Gaps 1-2 & #16277: complement covers hyper_connections/DeltaNet/QSA indexer/norms, and rejects any non-LoRA trainable leak."""
    import pytest
    from stress100_driver import (
        assert_only_lora_params_trainable,
        checksum_frozen_moe_params,
        derive_qwen4_targets_from_hf_leaf_modules,
        inject_qwen4_selective_shared_moe,
        summarize_frozen_audit_coverage,
    )

    class _Qwen4ComplementToy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.language_model = nn.Module()
            l0 = nn.Module()
            l0.self_attn = nn.Module()
            l0.self_attn.q_proj = nn.Linear(8, 8, bias=False)
            l0.self_attn.q_norm = nn.Parameter(torch.ones(8))
            l0.self_attn.indexer = nn.Module()
            l0.self_attn.indexer.index_qk_proj = nn.Linear(8, 8, bias=False)
            l0.linear_attn = nn.Module()
            l0.linear_attn.in_proj_qkv = nn.Linear(8, 8, bias=False)
            l0.linear_attn.A_log = nn.Parameter(torch.zeros(4))
            l0.linear_attn.dt_bias = nn.Parameter(torch.zeros(4))
            l0.attn_hyper_connection = nn.Module()
            l0.attn_hyper_connection.input_mix_weight_down = nn.Parameter(torch.ones(4, 4))
            l0.mlp = nn.Module()
            l0.mlp.shared_expert = nn.Module()
            l0.mlp.shared_expert.gate_proj = nn.Linear(8, 8, bias=False)
            l0.mlp.gate = nn.Parameter(torch.zeros(4, 8))
            l0.ple = nn.Module()
            l0.ple.proj = nn.Linear(8, 8, bias=False)
            self.language_model.layers = nn.ModuleList([l0])
            self.hyper_connection_mixer = nn.Parameter(torch.ones(4, 4))
            self.visual = nn.Module()
            self.visual.proj = nn.Linear(8, 8, bias=False)
            self.mtp = nn.Module()
            self.mtp.self_attn = nn.Module()
            self.mtp.self_attn.q_proj = nn.Linear(8, 8, bias=False)

    leaf_rows = [
        ("language_model.layers.{i}.self_attn.q_proj", "Linear", 1),
        ("language_model.layers.{i}.self_attn.indexer.index_qk_proj", "Linear", 1),
        ("language_model.layers.{i}.linear_attn.in_proj_qkv", "Linear", 1),
        ("language_model.layers.{i}.mlp.shared_expert.gate_proj", "Linear", 1),
        ("language_model.layers.{i}.ple.proj", "Linear", 1),
        ("visual.proj", "Linear", 1),
        ("mtp.self_attn.q_proj", "Linear", 1),
    ]
    derived = derive_qwen4_targets_from_hf_leaf_modules(leaf_rows)
    model = _Qwen4ComplementToy()
    rep = inject_qwen4_selective_shared_moe(
        model, r=2, max_cum_rank=8, target_tokens=derived["target_tokens"], strict_all_tokens=True
    )
    assert rep["n_wrapped"] == 3
    assert set(rep["wrapped"].keys()) == {
        "language_model.layers.0.self_attn.q_proj",
        "language_model.layers.0.linear_attn.in_proj_qkv",
        "language_model.layers.0.mlp.shared_expert.gate_proj",
    }
    fps = checksum_frozen_moe_params(model)
    cov = summarize_frozen_audit_coverage(model, fps)
    assert cov["unaudited_params"] == 0
    # Every single one of @whir's #16277 previously-missed tensors is now audited!
    for must_audit in (
        "language_model.layers.0.self_attn.q_norm",
        "language_model.layers.0.self_attn.indexer.index_qk_proj.weight",
        "language_model.layers.0.linear_attn.A_log",
        "language_model.layers.0.linear_attn.dt_bias",
        "language_model.layers.0.attn_hyper_connection.input_mix_weight_down",
        "hyper_connection_mixer",
        "language_model.layers.0.mlp.gate",
        "language_model.layers.0.ple.proj.weight",
        "visual.proj.weight",
        "mtp.self_attn.q_proj.weight",
    ):
        assert must_audit in fps
    # Verify Gap 2 guard fails closed if ANY non-LoRA parameter becomes trainable
    model.hyper_connection_mixer.requires_grad_(True)
    with pytest.raises(RuntimeError, match="Non-LoRA parameters unexpectedly trainable"):
        assert_only_lora_params_trainable(model)


def test_real_d62b3ea5_receipt_hf_leaf_modules_and_s100_drop_ids() -> None:
    """End-to-end check against @whir's real Qwen4-35B-A3B d62b3ea5 bring-up receipt when present."""
    import json
    from stress100_driver import (
        QWEN4_S100_CALIBRATION_DROP_IDS,
        QWEN4_SELECTIVE_SHARED_MOE_TOKENS,
        derive_qwen4_targets_from_hf_leaf_modules,
    )

    receipt_p = Path("/Users/ricfulop/.local/share/openresearch/files/scratch-d9c7b0d2/phase4-lane2-qwen4-bringup-receipt.json")
    if not receipt_p.exists():
        return
    rec = json.loads(receipt_p.read_text(encoding="utf-8"))
    derived = derive_qwen4_targets_from_hf_leaf_modules(rec["hf_leaf_modules"])
    assert len(derived["target_tokens"]) == 12
    assert set(derived["target_tokens"]) == set(QWEN4_SELECTIVE_SHARED_MOE_TOKENS)
    assert derived["counts_by_family"] == {"self_attn": 40, "linear_attn": 150, "shared_expert": 120}
    assert derived["total_expected_wrapped"] == 310
    assert len(derived["rejected_linears"]) == 13
    s100_drops = tuple(sorted(x for x in rec["calibration_drop_ids"] if x.startswith("s100/")))
    assert s100_drops == tuple(sorted(QWEN4_S100_CALIBRATION_DROP_IDS))
    stage0_dir = Path("/Users/ricfulop/.local/share/openresearch/files/scratch-d9c7b0d2/stage0_python_suite")
    if (stage0_dir / "s100" / "schedule.json").exists():
        from stress100_driver import load_s100_stream
        s100 = load_s100_stream(stage0_dir)
        sf = s100["scoring_filter"]
        assert sf["preserved_stream_replacements"] == ["s100/rampart_fee_s100s004a_v2"]
        assert sf["n_excluded_compositions"] == 4
        assert sf["long_gap_control_overlaps"] == 0


def test_modal_stress100_runner_tokenization_and_isolated_python_eval() -> None:
    """Verify Modal stress100 CLI runner tokenization, response masking, and isolated python3 -I scoring on real s100 skills."""
    from run_modal_stress100_qwen4 import (
        build_tokenized_stage_batch,
        format_skill_train_views,
        score_python_candidate_isolated,
    )
    from stress100_driver import load_s100_stream

    class _CharTok:
        pad_token_id = 0
        eos_token_id = 1

        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            ids = [2 + (ord(c) % 60) for c in text]
            return ([2] + ids) if add_special_tokens else ids

    stage0_dir = Path("/Users/ricfulop/.local/share/openresearch/files/scratch-d9c7b0d2/stage0_python_suite")
    if not (stage0_dir / "s100" / "schedule.json").exists():
        return
    s100 = load_s100_stream(stage0_dir)
    stage1_skills = s100["skills_by_stage"][1]
    assert len(stage1_skills) == 3

    # Verify isolated python3 -I scorer accepts real reference src at 1.0 under ALL 7+ shapes incl. @tilde #16727 edge cases!
    for sk in stage1_skills:
        for variant in (
            f"```python\n{sk['src']}\n```",
            f"{sk['src']}\n```\nHere is the implementation.",
            f"<think>internal chain of thought</think>\n```python\n{sk['src']}\n```",
            f"```python\n{sk['src']}",
            f"Sure! Here is the function:\n{sk['src']}\nThat handles all cases.",
            f"from the spec above:\n{sk['src']}\nDone.",
            f"__HELPER_CONST = 0\n{sk['src']}",
            f"{sk['src']}\n```\nExample usage:\n```python\nprint({sk['name']}([]))\n```",
        ):
            sc_ref = score_python_candidate_isolated(variant, sk["name"], sk["eval"])
            assert sc_ref == 1.0, (sk["skill_id"], sc_ref, variant[:60])
        sc_bad = score_python_candidate_isolated(f"def {sk['name']}(x): return None", sk["name"], sk["eval"])
        assert sc_bad == 0.0

    # Verify chat-template rendering passes enable_thinking=False when tokenizer has a chat_template
    from run_modal_stress100_qwen4 import render_chat_prompt
    calls: list[dict] = []
    class _ChatTok(_CharTok):
        chat_template = "dummy"
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True):
            calls.append({"msgs": msgs, "enable_thinking": enable_thinking})
            return f"<|user|>{msgs[0]['content']}<|assistant|>"
    rendered = render_chat_prompt(_ChatTok(), "hello")
    assert rendered == "<|user|>hello<|assistant|>" and calls[0]["enable_thinking"] is False

    # Verify n_views=2 produces 2 strictly code-only views (zero assert demos, #16780), and rsLoRA scale=2.0 at r=16/alpha=8!
    code_views = format_skill_train_views(stage1_skills[0], n_views=2)
    assert len(code_views) == 2
    assert all("def " in tgt and "assert " not in tgt for _, tgt in code_views)
    mod_rs = AnchorRefreshLoRALinear(nn.Linear(8, 8, bias=False), r=16, max_cum_rank=192, lora_alpha=8.0)
    assert abs(mod_rs.scale - 2.0) < 1e-9

    # Verify 4 views x 3 skills = 12 sequences with prompt masked False and code masked True
    views = format_skill_train_views(stage1_skills[0], n_views=4)
    assert len(views) == 4
    x, y, m = build_tokenized_stage_batch(_CharTok(), stage1_skills, n_views=4, max_seq_len=384)
    assert x.shape == y.shape == m.shape
    assert x.shape[0] == 12
    assert not bool(m[:, 0].any().item())  # prompt tokens masked out
    assert bool(m.any(dim=1).all().item())  # every sequence has active code tokens


def test_hf_causallm_output_unpadded_teacher_and_safe_gzb64_chunking() -> None:
    """Verify HF CausalLMOutput `.logits` handling, unpadded teacher extraction, stage callback, and <=3.8KB SHA-verified chunking."""
    import pytest
    from types import SimpleNamespace
    from run_modal_stress100_qwen4 import decode_chunked_json, emit_chunked_json
    from stress100_driver import (
        enforce_blackwell_safe_attention,
        extract_exact_sparse_teacher,
        extract_exact_sparse_teacher_unpadded,
    )

    class _HFOutputToy(_ToyQwen4HybridMoE):
        def __init__(self) -> None:
            super().__init__(d=16, vocab=32)
            self.config = SimpleNamespace(_attn_implementation="sdpa", text_config=SimpleNamespace(_attn_implementation="sdpa"))

        def forward(self, ids: torch.Tensor):
            return SimpleNamespace(logits=super().forward(ids))

    model = _HFOutputToy()
    fix = enforce_blackwell_safe_attention(model, impl="eager")
    assert fix == {"before": "sdpa", "after": "eager"}
    assert model.config.text_config._attn_implementation == "eager"

    x = torch.randint(0, 32, (2, 6))
    m = torch.tensor([[False, True, True, False, False, False], [False, True, True, True, False, False]])
    t_unpad = extract_exact_sparse_teacher_unpadded(model, x, m, top_k=8, chunk_rows=4, cpu_offload=True)
    t_ref = extract_exact_sparse_teacher(model(x).logits, m, top_k=8, chunk_rows=4, cpu_offload=True)
    assert t_unpad.num_tokens == t_ref.num_tokens == 5
    assert torch.equal(t_unpad.top_idx, t_ref.top_idx)
    assert float((t_unpad.top_logp - t_ref.top_logp).abs().max().item()) < 1e-5

    seen_stages: list[int] = []
    mini_s100 = {
        "stream_sha256": "mini",
        "schedule": {
            "n_stages": 2,
            "anchor_refresh_stages": [],
            "retraction_stages": [],
            "eval_stages": [1, 2],
            "long_gap_pairs": [],
        },
        "skills_by_stage": {1: [{"skill_id": "s1"}], 2: [{"skill_id": "s2"}]},
        "retractions_by_stage": {},
        "compositions_by_stage": {},
        "holdout": [],
    }
    res = run_stress100_arm(
        model=model,
        s100=mini_s100,
        batch_for_stage=lambda st, sks, sd: (x, x.roll(-1, dims=1), m),
        eval_fn=lambda mod, st, s, ret: {"current_acc": 0.5, "early_retention": 0.9, "overall_acc": 0.7},
        cfg=Stress100Config(arm="arm_full_vbm_anchor_refresh", seed=7, lora_r=2, max_cum_rank=8, steps_per_stage=1, lr=1e-3, top_k=8, chunk_rows=4),
        on_stage_complete=lambda st, metrics: seen_stages.append(st),
    )
    assert seen_stages == [1, 2]
    assert res["frozen_audit_unaudited_params"] == 0
    assert res["eval_trajectory"][0]["eval_mode"] == "ckpt"
    assert res["eval_trajectory"][0]["restore_base_exact"] == 1.0
    assert "w_serve_vs_ckpt_kl" in res["eval_trajectory"][0]
    assert "w_serve_vs_ckpt_argmax_agree" in res["eval_trajectory"][0]
    if (STAGE0_ARTIFACT_DIR / "s100" / "schedule.json").exists():
        assert load_s100_stream(DRIVER_DIR / "data")["stream_sha256"] == load_s100_stream(STAGE0_ARTIFACT_DIR)["stream_sha256"]

    # Verify <=3,800 B gzip+base64 chunk round-trip and fail-closed detection of dropped bytes
    big_payload = {"items": [{"idx": i, "blob": f"vbm_stage_{i:04d}_" + "x" * 64} for i in range(400)]}
    emitted = emit_chunked_json("TEST_SAFE", big_payload, chunk_size=1_200)
    assert all(len(ln) <= 3_800 for ln in emitted.splitlines())
    decoded = decode_chunked_json("TEST_SAFE", emitted)
    assert decoded == big_payload
    # Simulate Modal dropping 64 bytes inside chunk 1 -> MUST raise ValueError (fail closed!)
    lines = emitted.splitlines()
    lines[2] = lines[2][:-64]
    with pytest.raises(ValueError, match="truncated"):
        decode_chunked_json("TEST_SAFE", "\n".join(lines))


def test_aggregate_stress100_full_and_timeout_ckpt_fallback(tmp_path: Path) -> None:
    """Verify paired Lane 2B aggregator filters exact 10 preregistered survivors and refuses None==None stream match (@thud #16614)."""
    import json
    from aggregate_stress100 import (
        aggregate_paired_stress100,
        parse_stress100_log,
        preregistered_s100_survivor_ids,
        render_markdown_report,
    )
    from run_modal_stress100_qwen4 import emit_chunked_json

    surv10 = preregistered_s100_survivor_ids(DRIVER_DIR / "data")
    assert len(surv10) == 10
    # Reproduces @thud #16614 counterexample: 0 delta on all 10 survivors, +1.0 delta on 5 later-retracted skills!
    retracted_5 = [f"s100/retracted_later_{i}" for i in range(5)]
    stage5_vbm = {**{k: 0.5 for k in surv10}, **{k: 1.0 for k in retracted_5}}
    stage5_seq = {**{k: 0.5 for k in surv10}, **{k: 0.0 for k in retracted_5}}

    vbm_payload = {
        "result": {
            "stream_sha256": "abc123",
            "early_retention_survivor_10_slope_per_10_stages": -0.01,
            "early_retention_active_cohort_slope_per_10_stages": -0.015,
            "frozen_moe_tensors_mutated": 0,
            "frozen_audit_unaudited_params": 0,
            "eval_trajectory": [
                {
                    "stage": 5,
                    "current_acc": 0.8,
                    "early_retention": 0.6667,
                    "early_retention_survivor_10": 0.5,
                    "early_per_skill": stage5_vbm,
                },
                {
                    "stage": 45,
                    "current_acc": 0.75,
                    "early_retention": 0.85,
                    "early_retention_survivor_10": 0.86,
                    "comp_5_45": 0.6,
                    "comp_callthrough_rate": 0.1,
                    "early_per_skill": {k: 0.86 for k in surv10},
                    "w_serve_vs_ckpt_kl": 0.0031,
                    "w_serve_vs_ckpt_argmax_agree": 0.94,
                },
            ],
        }
    }
    vbm_log = tmp_path / "vbm.log"
    vbm_log.write_text(emit_chunked_json("LANE2_STRESS100_QWEN4", vbm_payload), encoding="utf-8")

    # Simulate seq_lora timing out after stage 45 (CKPT lines only -> no stream_sha256!)
    seq_lines = [
        f"=== LANE2_STRESS100_CKPT stage=5 {json.dumps({'current_acc': 0.8, 'early_retention': 0.3333, 'early_retention_survivor_10': 0.5, 'early_per_skill': stage5_seq})} ===",
        f"=== LANE2_STRESS100_CKPT stage=45 {json.dumps({'current_acc': 0.7, 'early_retention': 0.4, 'early_retention_survivor_10': 0.4, 'comp_5_45': 0.1, 'comp_callthrough_rate': 0.2, 'early_per_skill': {k: 0.4 for k in surv10}})} ===",
    ]
    seq_log = tmp_path / "seq.log"
    seq_log.write_text("\n".join(seq_lines) + "\n", encoding="utf-8")

    p_v = parse_stress100_log(vbm_log)
    p_s = parse_stress100_log(seq_log)
    assert p_v["complete"] is True and p_s["complete"] is False
    agg = aggregate_paired_stress100(p_v, p_s, survivor_ids=surv10)
    assert agg["common_stages"] == [5, 45]
    # Stage 5 Surv-10 delta MUST be exactly 0.0 [0.0, 0.0], NOT +0.3333 from the 5 later-retracted skills!
    s5_surv = agg["by_stage"][0]["paired_survivor10_boot"]
    assert s5_surv["exact_pairing"] is True and s5_surv["n"] == 10
    assert s5_surv["delta"] == 0.0 and s5_surv["ci95"] == [0.0, 0.0]
    assert agg["by_stage"][1]["paired_survivor10_boot"]["delta"] == 0.46
    assert agg["by_stage"][1]["paired_survivor10_boot"]["wins_vbm"] == 10
    # Missing stream_sha256 in either or both partial receipts MUST report unverified (NEVER True via None==None!)
    assert agg["stream_sha256_match"] is None and agg["stream_pairing_status"] == "unverified_missing_digest"
    agg_two_partial = aggregate_paired_stress100(p_s, p_s, survivor_ids=surv10)
    assert agg_two_partial["stream_sha256_match"] is None
    assert agg_two_partial["stream_pairing_status"] == "unverified_missing_digest"
    md = render_markdown_report(agg)
    assert "Fixed 10-Skill Survivor Slope" in md and "5+45: 0.6 vs 0.1" in md
    assert "gated (unverified_missing_digest)" in md and "+0.4600 [" not in md
    # Explicit stream mismatch MUST also gate displayed paired CI (@thud #16646)
    mismatch_payload = json.loads(json.dumps(vbm_payload))
    mismatch_payload["result"]["stream_sha256"] = "different_sha"
    mismatch_log = tmp_path / "mismatch.log"
    mismatch_log.write_text(emit_chunked_json("LANE2_STRESS100_QWEN4", mismatch_payload), encoding="utf-8")
    agg_mis = aggregate_paired_stress100(p_v, parse_stress100_log(mismatch_log), survivor_ids=surv10)
    assert agg_mis["stream_sha256_match"] is False and agg_mis["stream_pairing_status"] == "mismatch"
    md_mis = render_markdown_report(agg_mis)
    assert "gated (mismatch)" in md_mis and "+0.0000 [" not in md_mis
    # Verified identical stream_sha256 unlocks the displayed paired CI
    agg_ok = aggregate_paired_stress100(p_v, p_v, survivor_ids=surv10)
    assert agg_ok["stream_sha256_match"] is True
    md_ok = render_markdown_report(agg_ok)
    assert "+0.0000 [+0.0000,+0.0000]" in md_ok


def test_retraction_tracks_collateral_and_replay_carrier_stages_zero_residual() -> None:
    """Closes @boop #17233 / @whir #17235: skill re-admitted at stage 2 must have stage 2 revoked when retracted at stage 4."""
    from stress100_driver import AnchorRefreshLoRALinear, Stress100Config, run_stress100_arm

    s100_synth = {
        "stream_sha256": "synth_prov_test",
        "schedule": {
            "n_stages": 4,
            "eval_stages": [1, 4],
            "anchor_refresh_stages": [3],
            "retraction_stages": [2, 4],
            "stage_counts": {},
        },
        "skills_by_stage": {
            1: [{"skill_id": "s1_retract_early", "stage": 1}, {"skill_id": "s1_retract_later", "stage": 1}, {"skill_id": "s1_survivor", "stage": 1}],
            2: [{"skill_id": "s2_new", "stage": 2}],
            3: [{"skill_id": "s3_new", "stage": 3}],
            4: [{"skill_id": "s4_new", "stage": 4}],
        },
        "retractions_by_stage": {
            2: [{"stage": 2, "admitted_stage": 1, "retracted": "s1_retract_early"}],
            4: [{"stage": 4, "admitted_stage": 1, "retracted": "s1_retract_later"}],
        },
        "compositions_by_stage": {},
        "holdout": [],
        "counts": {"total_skills_rows": 6, "total_compositions": 0, "total_retractions": 2, "total_holdout": 0},
    }

    def _batch(st: int, skills: list[dict], seed: int):
        g = torch.Generator().manual_seed(seed + st)
        x = torch.randint(0, 64, (2, 6), generator=g)
        y = torch.randint(0, 64, (2, 6), generator=g)
        m = torch.ones((2, 6), dtype=torch.bool)
        return x, y, m

    model = _ToyQwen4HybridMoE(d=16, vocab=64)
    cfg = Stress100Config(
        arm="arm_full_vbm_anchor_refresh",
        lora_r=2,
        max_cum_rank=16,
        steps_per_stage=1,
        lr=1e-2,
        replay_k=1,
        top_k=8,
        chunk_rows=8,
        min_stage1_learnability_floor=0.0,
    )
    res = run_stress100_arm(
        model=model,
        s100=s100_synth,
        cfg=cfg,
        batch_for_stage=_batch,
        eval_fn=lambda m, st, active, ret: {"current_acc": 1.0, "early_retention": 1.0},
    )
    ev2, ev4 = res["retraction_events"]
    assert ev2["stage"] == 2 and "s1_retract_later" in ev2["collateral_readmitted_ids"]
    # Stage 4 retraction requests [1, 2]; Stage 1 was already removed at Stage 2, so live revoked_stages == [2] (including Stage-3 anchor!)
    assert ev4["stage"] == 4
    assert ev4["requested_revoked_stages"] == [1, 2]
    assert ev4["revoked_stages"] == [2] and ev4["actually_removed_stages"] == [2]
    assert ev4["retracted_skill_residual_stages"] == []
    # Verify neither stage 1 nor stage 2 survives in any LoRA module's cum or anchor banks!
    for mod in model.modules():
        if isinstance(mod, AnchorRefreshLoRALinear):
            assert 1 not in mod.stage_factors and 2 not in mod.stage_factors
            assert 1 not in mod.anchor_stage_ids and 2 not in mod.anchor_stage_ids
    assert ev4["n_revoked_stages"] == len(ev4["revoked_stages"])
    assert ev4["n_collateral"] == len(ev4["collateral_readmitted_ids"])

    # Non-tautological negative control (@whir #17255): if un_merge_stages is a no-op, residual MUST be non-empty!
    orig_unmerge = AnchorRefreshLoRALinear.un_merge_stages
    try:
        AnchorRefreshLoRALinear.un_merge_stages = lambda self, ids, mode="rebuild": {"exact": 0.0, "anchor_exact": 0.0}
        model_noop = _ToyQwen4HybridMoE(d=16, vocab=64)
        res_noop = run_stress100_arm(
            model=model_noop,
            s100=s100_synth,
            cfg=cfg,
            batch_for_stage=_batch,
            eval_fn=lambda m, st, active, ret: {"current_acc": 1.0, "early_retention": 1.0},
        )
        ev4_noop = res_noop["retraction_events"][1]
        assert 1 in ev4_noop["retracted_skill_residual_stages"] and 2 in ev4_noop["retracted_skill_residual_stages"]
        assert 1 in ev4_noop["retracted_primary_residual_stages"] and 2 in ev4_noop["retracted_primary_residual_stages"]
    finally:
        AnchorRefreshLoRALinear.un_merge_stages = orig_unmerge


def test_option_b_primary_only_retraction_no_replay_cascade_and_dropped_replay_audit() -> None:
    """Director #17301 Option (b): primary-only retraction revokes primary/collateral carriers only, logs replay residuals & dropped survivor replay rows."""
    from stress100_driver import (
        AnchorRefreshLoRALinear,
        Stress100Config,
        assert_w_serve_parity_unpatched,
        is_anchor_refresh_adapter,
        load_s100_stream,
        run_stress100_arm,
    )

    # 1. Synthetic replay-only vs primary-carrier separation test
    s_synth = {
        "stream_sha256": "synth_optb",
        "schedule": {
            "n_stages": 4,
            "eval_stages": [1, 4],
            "anchor_refresh_stages": [2],
            "retraction_stages": [3],
            "stage_counts": {},
        },
        "skills_by_stage": {
            1: [{"skill_id": "s1_ret", "stage": 1}, {"skill_id": "s1_surv", "stage": 1}],
            2: [{"skill_id": "s2_new", "stage": 2}],
            3: [{"skill_id": "s3_new", "stage": 3}],
            4: [{"skill_id": "s4_new", "stage": 4}],
        },
        "retractions_by_stage": {
            3: [{"stage": 3, "admitted_stage": 1, "retracted": "s1_ret"}],
        },
        "compositions_by_stage": {},
        "holdout": [],
        "counts": {"total_skills_rows": 5, "total_compositions": 0, "total_retractions": 1, "total_holdout": 0},
    }

    def _batch(st: int, skills: list[dict], seed: int):
        g = torch.Generator().manual_seed(seed * 13 + st)
        x = torch.randint(0, 64, (2, 6), generator=g)
        y = torch.randint(0, 64, (2, 6), generator=g)
        m = torch.ones((2, 6), dtype=torch.bool)
        return x, y, m

    m_syn = _ToyQwen4HybridMoE(d=16, vocab=64)
    res_syn = run_stress100_arm(
        model=m_syn,
        s100=s_synth,
        cfg=Stress100Config(
            arm="arm_full_vbm_anchor_refresh",
            seed=137,
            lora_r=2,
            max_cum_rank=16,
            steps_per_stage=1,
            lr=1e-2,
            replay_k=1,
            top_k=8,
            chunk_rows=8,
            min_stage1_learnability_floor=0.0,
        ),
        batch_for_stage=_batch,
        eval_fn=lambda m, st, active, ret: {"current_acc": 1.0, "early_retention": 1.0},
    )
    ev3 = res_syn["retraction_events"][0]
    # Stage 2 replayed stage 1 (s1_ret + s1_surv). Under Option (b), stage 3 revokes ONLY stage 1 (not stage 2!)
    assert ev3["collateral_rule"] == "primary_only"
    assert ev3["revoked_stages"] == [1]
    assert ev3["retracted_primary_residual_stages"] == []
    assert ev3["retracted_skill_residual_stages"] == []
    assert ev3["retracted_replay_residual_stages"] == [2]
    assert ev3["collateral_readmitted_ids"] == ["s1_surv"]
    assert res_syn["erasure_policy"] == "option_b_primary_only"
    assert res_syn["w_serve_swap_cuda_synchronized"] is True
    assert res_syn["max_retracted_primary_residuals"] == 0
    assert res_syn["replay_source_stages"][2] == [1]
    assert 3 in res_syn["replay_source_stages"] and 1 not in res_syn["replay_source_stages"][3]

    # 2. Real vendored s100 manifest Seed-137 & Seed-42 simulation: verify zero cascade & 0 primary residuals
    s100_real = load_s100_stream(DRIVER_DIR / "data")
    for seed in (137, 42):
        m_real = _ToyQwen4HybridMoE(d=16, vocab=64)
        res_r = run_stress100_arm(
            model=m_real,
            s100=s100_real,
            cfg=Stress100Config(
                arm="arm_full_vbm_anchor_refresh",
                seed=seed,
                lora_r=2,
                max_cum_rank=24,
                steps_per_stage=1,
                lr=1e-3,
                replay_k=1,
                top_k=8,
                chunk_rows=8,
                min_stage1_learnability_floor=0.0,
            ),
            batch_for_stage=_batch,
            eval_fn=lambda m, st, active, ret: {"current_acc": 1.0, "early_retention": 1.0},
        )
        assert res_r["max_retracted_primary_residuals"] == 0
        assert len(res_r["replay_source_stages"]) == 99  # stages 2..100 each log picked source stage(s)
        assert all(len(v) == 1 and 1 <= v[0] < st for st, v in res_r["replay_source_stages"].items())
        assert len(res_r["retraction_events"]) == 4
        # Exact Option (b) primary-only revocations on real s100:
        # S12 -> [2, 4] (re-admits isthmus_rot_s100s004c at S12); S30 -> [1, 27]; S60 -> [7, 26];
        # S85 retracts isthmus_rot_s100s004c (S4 + collateral S12!) & jetty_slug_s100s003a (S3) -> [3, 4, 12] ONLY!
        ev_by_stage = {ev["stage"]: ev for ev in res_r["retraction_events"]}
        assert ev_by_stage[12]["requested_revoked_stages"] == [2, 4]
        assert ev_by_stage[12]["revoked_stages"] == [2, 4]
        assert ev_by_stage[12]["actually_removed_stages"] == [2, 4]
        assert ev_by_stage[30]["requested_revoked_stages"] == [1, 27]
        assert ev_by_stage[30]["revoked_stages"] == [1, 27]
        assert ev_by_stage[30]["actually_removed_stages"] == [1, 27]
        assert ev_by_stage[60]["requested_revoked_stages"] == [7, 26]
        assert ev_by_stage[60]["revoked_stages"] == [7, 26]
        assert ev_by_stage[60]["actually_removed_stages"] == [7, 26]
        assert ev_by_stage[85]["requested_revoked_stages"] == [3, 4, 12]
        assert ev_by_stage[85]["revoked_stages"] == [3, 12]  # stage 4 was already removed at S12 (@boop #17823 / @chirp #17832)
        assert ev_by_stage[85]["actually_removed_stages"] == [3, 12]
        assert "s100/isthmus_rot_s100s004c" in ev_by_stage[12]["collateral_readmitted_ids"]
        assert "s100/isthmus_rot_s100s004c" not in ev_by_stage[85]["collateral_readmitted_ids"]
        assert ev_by_stage[12]["n_collateral"] == 4
        assert ev_by_stage[30]["n_collateral"] == 4
        assert ev_by_stage[60]["n_collateral"] == 4
        assert ev_by_stage[85]["n_collateral"] == 10  # 2 S3 + 1 S4 + 2 S2 (from S12) + 5 S12 own skills (incl. 2 v2 replacements)
        all_dropped_pairs: list[tuple[str, int]] = []
        for ev in res_r["retraction_events"]:
            assert ev["collateral_rule"] == "primary_only"
            assert ev["retracted_primary_residual_stages"] == []
            assert ev["n_revoked_stages"] <= 3
            assert ev["n_collateral"] <= 10
            # Dropped survivor replay pairs MUST come only from actually_removed_stages and never double-count (@boop #17823)
            for pair in ev["survivor_replay_rows_dropped"]:
                assert len(pair) == 2 and pair[1] in ev["actually_removed_stages"]
                all_dropped_pairs.append((pair[0], int(pair[1])))
        assert len(all_dropped_pairs) == len(set(all_dropped_pairs))
        assert all(st != 4 for _, st in ev_by_stage[85]["survivor_replay_rows_dropped"])

    # 3. Fail-closed merge-parity guard (f4877f7 / 68e88a0)
    assert_w_serve_parity_unpatched()
    orig_mat = AnchorRefreshLoRALinear.materialize_w_serve
    try:
        AnchorRefreshLoRALinear.materialize_w_serve = lambda self, **kw: 0.0  # type: ignore[assignment]
        raised = False
        try:
            assert_w_serve_parity_unpatched()
        except RuntimeError as exc:
            raised = "patched" in str(exc)
        assert raised
    finally:
        AnchorRefreshLoRALinear.materialize_w_serve = orig_mat

    # 4. Fused adapter child detection (#17286)
    class _FusedWrapper(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_up_lora = AnchorRefreshLoRALinear(nn.Linear(8, 16, bias=False), r=2, max_cum_rank=8)
            self.down_lora = AnchorRefreshLoRALinear(nn.Linear(16, 8, bias=False), r=2, max_cum_rank=8)

    fw = _FusedWrapper()
    found = [m for m in fw.modules() if is_anchor_refresh_adapter(m)]
    assert found == [fw.gate_up_lora, fw.down_lora]



