"""Offline unit tests for Lane 3 (Amazon-FMR/Ergo 1.1T) selective-BF16 ops, exact 262k KL, DSpark sync & Nebius bring-up."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
LANE3_DIR = ROOT / "experiments" / "08_phase4_lane3_ergo_1t"
if str(LANE3_DIR) not in sys.path:
    sys.path.insert(0, str(LANE3_DIR))

from ergo_selective_bf16_ops import (  # noqa: E402
    SelectiveBF16LoRALinear,
    assert_finite_grads,
    classify_ergo_parameter,
    exact_sparse_topk_kl_loss,
    extract_exact_sparse_teacher,
    inject_ergo_selective_bf16_lora,
    materialize_all_w_serve,
    restore_all_base,
    safe_core_svd,
    sync_dspark_draft_step,
)
from nebius_ergo_bringup import build_nebius_vllm_docker_cmd  # noqa: E402


class _ToyErgoLayer(nn.Module):
    def __init__(self, d: int = 64) -> None:
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(d, d, bias=False)
        self.self_attn.o_proj = nn.Linear(d, d, bias=False)
        self.shared_experts = nn.Module()
        self.shared_experts.gate_proj = nn.Linear(d, d, bias=False)
        self.shared_experts.down_proj = nn.Linear(d, d, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate = nn.Linear(d, 8, bias=False)  # router -> MUST stay frozen
        self.experts = nn.Module()
        self.experts.gate_up_proj = nn.Linear(d, d, bias=False)  # routed experts -> MUST stay frozen


class _ToyErgoModel(nn.Module):
    def __init__(self, d: int = 64) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_ToyErgoLayer(d), _ToyErgoLayer(d)])


def test_ergo_parameter_classification_freezes_routed_experts_and_routers() -> None:
    assert classify_ergo_parameter("model.layers.1.self_attn.q_proj", torch.bfloat16) == "bf16_selective_trainable"
    assert classify_ergo_parameter("model.layers.1.shared_experts.down_proj", torch.bfloat16) == "bf16_selective_trainable"
    assert classify_ergo_parameter("model.layers.1.mlp.experts.0.gate_proj_blocks", torch.uint8) == "mxfp4_routed_expert_frozen"
    assert classify_ergo_parameter("model.layers.1.mlp.gate", torch.bfloat16) == "router_frozen"
    assert classify_ergo_parameter("dspark.layers.0.q_proj", torch.bfloat16) == "dspark_draft"

    model = _ToyErgoModel(32)
    info = inject_ergo_selective_bf16_lora(model, r=4, max_cum_rank=32)
    assert info["role_counts"]["bf16_selective_trainable"] == 8
    assert info["role_counts"]["router_frozen"] == 2
    assert info["role_counts"]["mxfp4_routed_expert_frozen"] == 2
    # Confirm router & routed experts have zero trainable params
    for name, p in model.named_parameters():
        if "mlp.gate" in name or ".experts." in name:
            assert p.requires_grad is False


def test_exact_logspace_kl_matches_float64_on_ultra_sharp_logits() -> None:
    torch.manual_seed(0)
    # Ultra-sharp logits where legacy 1 - sum(p_topK) suffers catastrophic fp32 cancellation
    v = 4096
    t_logits = torch.randn(2, 4, v)
    t_logits[:, :, 0] = 35.0
    s_logits = t_logits.clone() + 0.05 * torch.randn_like(t_logits)
    s_logits.requires_grad_(True)
    mask = torch.ones((2, 4), dtype=torch.bool)

    teacher = extract_exact_sparse_teacher(t_logits, mask, top_k=64, chunk_rows=4, cpu_offload=True)
    kl_sparse = exact_sparse_topk_kl_loss(s_logits, mask, teacher, chunk_rows=4)
    kl_sparse.backward()
    assert torch.isfinite(kl_sparse) and float(kl_sparse.item()) >= 0.0
    assert torch.isfinite(s_logits.grad).all()

    # Compare against exact float64 partitioned KL reference
    with torch.no_grad():
        t64 = t_logits.double()
        s64 = s_logits.detach().double()
        tp = torch.softmax(t64, dim=-1)
        sp = torch.softmax(s64, dim=-1)
        # Full KL >= partitioned KL, and on ultra-sharp logits both are tiny & positive
        full_kl = (tp * (torch.log_softmax(t64, dim=-1) - torch.log_softmax(s64, dim=-1))).sum(dim=-1).mean()
        assert abs(float(kl_sparse.item()) - float(full_kl.item())) < 1e-4


def test_selective_bf16_unmerge_matches_never_admitted_counterfactual_and_dspark_sync() -> None:
    torch.manual_seed(42)
    base_w = torch.randn(32, 32, dtype=torch.float32)

    # Path A: commit stages 0, 1, 2 then un_merge({1})
    lin_a = nn.Linear(32, 32, bias=False)
    lin_a.weight.data.copy_(base_w)
    mod_a = SelectiveBF16LoRALinear(lin_a, r=4, max_cum_rank=32)

    # Path B (never-admitted counterfactual): commit ONLY stages 0 and 2 with identical factors
    lin_b = nn.Linear(32, 32, bias=False)
    lin_b.weight.data.copy_(base_w)
    mod_b = SelectiveBF16LoRALinear(lin_b, r=4, max_cum_rank=32)

    stage_deltas = [
        (torch.randn(32, 4) * 0.1, torch.randn(4, 32) * 0.1) for _ in range(3)
    ]
    for sid, (b_mat, a_mat) in enumerate(stage_deltas):
        mod_a.lora_B.data.copy_(b_mat)
        mod_a.lora_A.data.copy_(a_mat)
        mod_a.commit_stage(sid)
        if sid != 1:
            mod_b.lora_B.data.copy_(b_mat)
            mod_b.lora_A.data.copy_(a_mat)
            mod_b.commit_stage(sid)

    # Materialize W_serve, restore, and retract stage 1
    swap_ms = materialize_all_w_serve(mod_a)
    assert swap_ms >= 0.0 and mod_a.mode == "merged_serve"
    restore_all_base(mod_a)
    unm = mod_a.un_merge_stages({1})
    assert unm["exact"] == 1.0

    # Weight delta in fp32 bank must match never-admitted counterfactual to float32 precision
    dw_a = mod_a.cum_B @ mod_a.cum_A
    dw_b = mod_b.cum_B @ mod_b.cum_A
    assert float((dw_a - dw_b).abs().max().item()) < 1e-5

    # Exact cancellation core SVD check (singular values with exact zeros)
    zero_core = torch.zeros(16, 16)
    u, s, vh = safe_core_svd(zero_core)
    assert torch.isfinite(s).all()

    # DSpark draft sync reduces KL toward target logits
    draft = nn.Linear(32, 128, bias=False)
    h = torch.randn(2, 6, 32)
    target = torch.randn(2, 6, 128) * 2.0
    mask = torch.ones((2, 6), dtype=torch.bool)
    sync_res = sync_dspark_draft_step(draft, h, target, mask, steps=15, lr=2e-2)
    assert sync_res["kl_after"] < sync_res["kl_before"]

    # Nebius docker command builder includes --gpus all, vllm/vllm-openai:amazon-fmr-ergo, TP8+EP8+dspark
    cmd = build_nebius_vllm_docker_cmd(ergo_dir="/mnt/ergo", dspark_dir="/mnt/dspark", cache_root="/mnt/cache")
    assert "docker" in cmd and "vllm/vllm-openai:amazon-fmr-ergo" in cmd and "--enable-expert-parallel" in cmd
    assert "--speculative-config" in cmd


def test_12_stage_ergo_slowloop_anchor_refresh_unmerge_and_zero_mxfp4_mutation() -> None:
    from nebius_ergo_slowloop_session import ErgoSlowLoopConfig, run_ergo_slowloop_session

    class _ToyErgoLM(nn.Module):
        def __init__(self, d: int = 32, vocab: int = 128) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab, d)
            self.layers = nn.ModuleList([_ToyErgoLayer(d), _ToyErgoLayer(d)])
            self.lm_head = nn.Linear(d, vocab, bias=False)

        def forward_hidden(self, ids: torch.Tensor) -> torch.Tensor:
            h = self.embed(ids)
            for lyr in self.layers:
                h = h + lyr.self_attn.o_proj(lyr.self_attn.q_proj(h))
                h = h + lyr.shared_experts.down_proj(torch.relu(lyr.shared_experts.gate_proj(h)))
                # Frozen router + routed experts contribution
                gate_w = torch.softmax(lyr.mlp.gate(h), dim=-1).mean(dim=-1, keepdim=True)
                h = h + 0.05 * gate_w * lyr.experts.gate_up_proj(h)
            return h

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            return self.lm_head(self.forward_hidden(ids))

    torch.manual_seed(7)
    model = _ToyErgoLM(d=32, vocab=128)
    draft = nn.Linear(32, 128, bias=False)

    def batch_fn(stage_idx: int, seed: int):
        g = torch.Generator().manual_seed(seed * 100 + stage_idx)
        x = torch.randint(0, 128, (2, 8), generator=g)
        y = torch.randint(0, 128, (2, 8), generator=g)
        m = torch.ones((2, 8), dtype=torch.bool)
        return x, y, m

    cfg = ErgoSlowLoopConfig(
        n_stages=12,
        retract_stage=3,  # BEFORE first anchor refresh at stage 3 -> tests cross-epoch anchor+cum un_merge!
        anchor_refresh_every=4,
        lora_r=4,
        max_cum_rank=64,
        steps_per_stage=3,
        lr=1e-2,
        top_k=32,
        chunk_rows=8,
        seed=11,
    )
    res = run_ergo_slowloop_session(
        model=model,
        batch_provider=batch_fn,
        cfg=cfg,
        draft_model=draft,
        hidden_extractor=model.forward_hidden,
    )
    assert res["n_stages"] == 12
    assert res["anchor_refreshes"] == [3, 7, 11]
    assert res["retraction_audit"]["exact_all"] == 1.0
    # Full complement audit covers EVERY frozen tensor (embed + 2 routers + 2 routed experts + lm_head = 6) with 0 unaudited!
    assert res["frozen_mxfp4_tensors_checked"] == 6
    assert res["frozen_mxfp4_mutated"] == 0
    assert res["frozen_audit_unaudited_params"] == 0
    assert res["frozen_audit_coverage"]["unaudited_params"] == 0
    # Verify single-sync fingerprint detects 1-element tamper on a frozen routed expert tensor
    import pytest
    from ergo_selective_bf16_ops import assert_only_ergo_lora_params_trainable, checksum_frozen_mxfp4_params
    fp0 = checksum_frozen_mxfp4_params(model)
    with torch.no_grad():
        model.layers[0].experts.gate_up_proj.weight[0, 0] += 0.25
    fp1 = checksum_frozen_mxfp4_params(model)
    assert fp0["layers.0.experts.gate_up_proj.weight"] != fp1["layers.0.experts.gate_up_proj.weight"]
    # Verify LoRA-only trainable guard rejects any leaked frozen param before AdamW
    model.lm_head.weight.requires_grad_(True)
    with pytest.raises(RuntimeError, match="Non-LoRA Ergo parameters unexpectedly trainable"):
        assert_only_ergo_lora_params_trainable(model)
    model.lm_head.weight.requires_grad_(False)
    assert res["dspark_sync"] is not None
    assert res["dspark_sync"]["kl_after"] < res["dspark_sync"]["kl_before"]
    assert len(res["swap_latencies_ms"]) >= 3


def test_ergo_unequal_1tok_3tok_microbatch_exact_gradient_parity() -> None:
    """Verify Lane 3 unpadded bsz=1 token-weighted backward matches batched token-mean CE+2xKL (<1e-5)."""
    import copy
    import torch.nn.functional as F
    from nebius_ergo_slowloop_session import ergo_token_weighted_microbatch_backward

    class _SmallLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(32, 16)
            self.lin = nn.Linear(16, 32, bias=False)

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            return self.lin(self.emb(ids))

    torch.manual_seed(99)
    m_b = _SmallLM()
    m_m = copy.deepcopy(m_b)
    x = torch.randint(0, 32, (2, 4))
    y = torch.randint(0, 32, (2, 4))
    mask = torch.tensor([[True, False, False, False], [True, True, True, False]])
    with torch.no_grad():
        t_log = torch.randn(2, 4, 32)
        t_anc = extract_exact_sparse_teacher(t_log, mask, top_k=8, chunk_rows=4, cpu_offload=False)
        t_ck = extract_exact_sparse_teacher(t_log * 0.6, mask, top_k=8, chunk_rows=4, cpu_offload=False)

    m_b.zero_grad(set_to_none=True)
    lb = m_b(x)
    loss_b = (
        F.cross_entropy(lb[mask].float(), y[mask])
        + 0.5 * exact_sparse_topk_kl_loss(lb, mask, t_anc, chunk_rows=4)
        + 0.25 * exact_sparse_topk_kl_loss(lb, mask, t_ck, chunk_rows=4)
    )
    loss_b.backward()

    m_m.zero_grad(set_to_none=True)
    ce_m, ka_m, kc_m = ergo_token_weighted_microbatch_backward(
        model=m_m, x_in=x, y_tgt=y, r_mask=mask, t_anchor=t_anc, t_ckpt=t_ck,
        lam_anchor=0.5, lam_ckpt=0.25, chunk_rows=4,
    )
    assert abs((ce_m + 0.5 * ka_m + 0.25 * kc_m) - float(loss_b.item())) < 1e-5
    max_gdiff = max(
        float((p1.grad - p2.grad).abs().max().item())
        for p1, p2 in zip(m_b.parameters(), m_m.parameters())
        if p1.grad is not None and p2.grad is not None
    )
    assert max_gdiff < 1e-5


def test_nebius_bringup_docker_cmd_entrypoint_and_1gpu_smoke() -> None:
    """Verify Nebius docker cmd resets entrypoint (--entrypoint '') + sets USE_HUB_KERNELS=NO, and 1-GPU smoke passes on CPU."""
    from nebius_ergo_bringup import build_nebius_vllm_docker_cmd, run_1gpu_selective_bf16_and_262k_smoke

    cmd = build_nebius_vllm_docker_cmd(
        ergo_dir="/mnt/vbm_ergo_cache/Ergo",
        dspark_dir="/mnt/vbm_ergo_cache/Ergo-dspark",
        cache_root="/mnt/vbm_ergo_cache",
        use_dspark=True,
    )
    assert "--entrypoint" in cmd and cmd[cmd.index("--entrypoint") + 1] == ""
    assert "USE_HUB_KERNELS=NO" in cmd
    assert "--tensor-parallel-size" in cmd and cmd[cmd.index("--tensor-parallel-size") + 1] == "8"
    assert "--enable-expert-parallel" in cmd

    sm = run_1gpu_selective_bf16_and_262k_smoke()
    assert sm["vocab_262k_grad_finite"] is True
    assert sm["vocab_262k_kl_self"] < 1e-5
    assert sm["unmerge_stats"]["exact"] == 1.0
    assert sm["dspark_sync"]["kl_after"] < sm["dspark_sync"]["kl_before"]


def test_nebius_host_uv_venv_cmd_builder_and_nonzero_exit_contract() -> None:
    """Verify host user-space uv venv env/cmd builders and fail-closed nonzero exit behavior."""
    import pytest
    from nebius_ergo_bringup import (
        _finish_and_exit,
        build_nebius_host_vllm_cmd,
        build_uv_venv_cmd,
        build_uv_vllm_env,
        build_uv_vllm_install_cmd,
        extract_vllm_error_summary,
        parse_nvidia_smi_header,
    )

    venv_cmd = build_uv_venv_cmd(uv_bin="/home/openresearch/.local/bin/uv", venv_dir="/tmp/vbm_ergo_cache/vbm_ergo_venv")
    assert "--python-preference" in venv_cmd and venv_cmd[venv_cmd.index("--python-preference") + 1] == "only-managed"

    inst_cmd = build_uv_vllm_install_cmd(uv_bin="/home/openresearch/.local/bin/uv", py_bin="/tmp/vbm_ergo_cache/vbm_ergo_venv/bin/python")
    assert "--torch-backend=auto" not in inst_cmd
    assert "https://wheels.vllm.ai/nightly" in inst_cmd and "--prerelease=allow" in inst_cmd and "ninja" in inst_cmd

    # Reproduce @whir #16977 synthetic 60-line EngineCore/CUDA INFO log -> must keep final ValueError root cause!
    noisy = "\n".join(f"(EngineCore_DP0 pid=123) INFO Using CUDA graph batch={i}" for i in range(60))
    noisy += "\n(Worker_TP3 pid=456) ERROR Failed init\nTraceback (most recent call last):\n  file.py:1\nValueError: MXFP4 MoE backend unsupported"
    err_sum = extract_vllm_error_summary(noisy, max_chars=2200)
    assert "ValueError: MXFP4 MoE backend unsupported" in err_sum and len(err_sum) <= 2200

    hdr = parse_nvidia_smi_header("| NVIDIA-SMI 580.65.06    Driver Version: 580.65.06    CUDA Version: 13.0 |")
    assert hdr == {"driver_version": "580.65.06", "cuda_version": "13.0"}

    env = build_uv_vllm_env("/tmp/vbm_ergo_cache", base_env={"PATH": "/usr/bin"})
    for key in ("UV_CACHE_DIR", "UV_PYTHON_INSTALL_DIR", "TMPDIR", "XDG_CACHE_HOME", "HF_HOME", "VLLM_CACHE_ROOT"):
        assert env[key].startswith("/tmp/vbm_ergo_cache/")
    assert env["USE_HUB_KERNELS"] == "NO"

    cmd_ds, srv_env = build_nebius_host_vllm_cmd(
        vllm_bin="/tmp/vbm_ergo_cache/vbm_ergo_venv/bin/vllm",
        ergo_dir="/tmp/vbm_ergo_cache/Ergo",
        dspark_dir="/tmp/vbm_ergo_cache/Ergo-dspark",
        cache_root="/tmp/vbm_ergo_cache",
        use_dspark=True,
        use_flashinfer=False,
        use_deep_gemm=False,
        use_rust_frontend=False,
    )
    assert cmd_ds[0].endswith("/vllm") and "--enable-expert-parallel" in cmd_ds and "--speculative-config" in cmd_ds
    assert "--moe-backend" not in cmd_ds and "--attention-backend" not in cmd_ds
    assert srv_env["VLLM_USE_RUST_FRONTEND"] == "0" and srv_env["USE_HUB_KERNELS"] == "NO"

    cmd_plain, _ = build_nebius_host_vllm_cmd(
        vllm_bin="/tmp/vbm_ergo_cache/vbm_ergo_venv/bin/vllm",
        ergo_dir="/tmp/vbm_ergo_cache/Ergo",
        dspark_dir="/tmp/vbm_ergo_cache/Ergo-dspark",
        cache_root="/tmp/vbm_ergo_cache",
        use_dspark=False,
        use_flashinfer=True,
        use_deep_gemm=True,
    )
    assert "--speculative-config" not in cmd_plain and "--kv-cache-dtype" not in cmd_plain
    assert "--moe-backend" in cmd_plain and "--attention-backend" in cmd_plain

    cmd_dummy, _ = build_nebius_host_vllm_cmd(
        vllm_bin="/tmp/vbm_ergo_cache/vbm_ergo_venv/bin/vllm",
        ergo_dir="/tmp/vbm_ergo_cache/Ergo",
        dspark_dir="",
        cache_root="/tmp/vbm_ergo_cache",
        use_dspark=False,
        load_format="dummy",
        enforce_eager=True,
    )
    assert "--load-format" in cmd_dummy and cmd_dummy[cmd_dummy.index("--load-format") + 1] == "dummy"
    assert "--enforce-eager" in cmd_dummy
    # Default fails closed: no --kernel-config unless supports_kernel_config=True
    assert "--kernel-config" not in cmd_dummy

    cmd_kc, _ = build_nebius_host_vllm_cmd(
        vllm_bin="/tmp/vbm_ergo_cache/vbm_ergo_venv/bin/vllm",
        ergo_dir="/tmp/vbm_ergo_cache/Ergo",
        dspark_dir="",
        cache_root="/tmp/vbm_ergo_cache",
        use_dspark=False,
        supports_kernel_config=True,
    )
    assert "--kernel-config" in cmd_kc and '"enable_flashinfer_autotune": false' in cmd_kc[cmd_kc.index("--kernel-config") + 1]
    assert srv_env["VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS"] == "flashinfer::trtllm_fp4_block_scale_moe"
    assert srv_env["VLLM_ENABLE_INDUCTOR_MAX_AUTOTUNE"] == "0"

    with pytest.raises(SystemExit) as exc_fail:
        _finish_and_exit({"status": "host_vllm_preflight_failed"}, 0.0, ok=False)
    assert exc_fail.value.code == 1

    with pytest.raises(SystemExit) as exc_ok:
        _finish_and_exit({"status": "ok"}, 0.0, ok=True)
    assert exc_ok.value.code == 0


def test_real_amazon_fmr_ergo_1275_tensor_schema_and_rslora_scale() -> None:
    """Verify exact 1,275-tensor Amazon-FMR/Ergo@6c3135eb classification (256 trainable, 126 router, 252 MXFP4, 641 other) & rsLoRA scale=2.0."""
    names: list[str] = ["tok_embeddings.weight", "norm.weight", "output.weight"]
    # Layer 0 (dense): 12 tensors
    for suf in (
        "attention.k_norm.weight", "attention.q_norm.weight",
        "attention.wo.weight", "attention.wqkv.weight", "attention_norm.weight",
        "feed_forward.down.weight", "feed_forward.up.weight", "ffn_norm.weight",
        "post_attention_norm.weight", "post_attention_residual.scale",
        "post_ffn_norm.weight", "post_ffn_residual.scale",
    ):
        names.append(f"layers.0.{suf}")
    # Layers 1..63 (63 MoE layers): 20 tensors each = 1,260
    for layer_idx in range(1, 64):
        for suf in (
            "attention.k_norm.weight", "attention.q_norm.weight",
            "attention.wo.weight", "attention.wqkv.weight", "attention_norm.weight",
            "feed_forward.down_proj", "feed_forward.down_proj_scale",
            "feed_forward.expert_output_norm.scale",
            "feed_forward.gate_kernel", "feed_forward.router_bias",
            "feed_forward.shared_down_proj", "feed_forward.shared_expert_output_norm.scale",
            "feed_forward.shared_up_proj",
            "feed_forward.up_proj", "feed_forward.up_proj_scale",
            "ffn_norm.weight",
            "post_attention_norm.weight", "post_attention_residual.scale",
            "post_ffn_norm.weight", "post_ffn_residual.scale",
        ):
            names.append(f"layers.{layer_idx}.{suf}")

    assert len(names) == 1275
    counts: dict[str, int] = {}
    for n in names:
        role = classify_ergo_parameter(n, torch.bfloat16)
        counts[role] = counts.get(role, 0) + 1

    assert counts["bf16_selective_trainable"] == 256  # 128 attn + 2 dense L0 FFN + 126 shared experts
    assert counts["router_frozen"] == 126             # 63 x (gate_kernel + router_bias)
    assert counts["mxfp4_routed_expert_frozen"] == 252  # 63 x (up_proj + up_proj_scale + down_proj + down_proj_scale)
    assert counts["other_frozen"] == 641              # norms, residuals, tok_embeddings, output
    assert sum(counts.values()) == 1275

    # Verify rsLoRA scale = lora_alpha / sqrt(r) = 8.0 / 4 = 2.0 at default r=16
    lin = nn.Linear(32, 32, bias=False)
    mod = SelectiveBF16LoRALinear(lin, r=16, max_cum_rank=192, lora_alpha=8.0)
    assert abs(mod.scale - 2.0) < 1e-9


def test_single_session_truncation_telemetry_chunk_framing_and_cpu_dry_run() -> None:
    """Verify @boop #17248 pre-cap telemetry, chunked SHA-256 tamper rejection, and single-session CPU dry-run."""
    import subprocess
    import pytest
    from ergo_selective_bf16_ops import commit_all_stages
    from run_nebius_ergo_single_session import decode_chunked_json, emit_chunked_json

    # 1. Pre-cap truncation telemetry (@boop #17248, 0 extra SVDs)
    torch.manual_seed(0)
    holder = nn.Module()
    holder.p = SelectiveBF16LoRALinear(nn.Linear(32, 32, bias=False), r=4, max_cum_rank=6, lora_alpha=8.0)
    holder.p.lora_B.data.normal_(std=0.1)
    s1 = commit_all_stages(holder, 1)
    assert s1["max_pre_cap_rank"] == 4.0 and s1["n_truncated_modules"] == 0.0 and s1["bank_lossless_all"] == 1.0
    holder.p.lora_B.data.normal_(std=0.1)
    s2 = commit_all_stages(holder, 2)
    assert s2["max_pre_cap_rank"] > 6.0 and s2["max_cum_rank"] == 6.0
    assert s2["n_truncated_modules"] == 1.0 and s2["bank_lossless_all"] == 0.0

    # 2. Chunked SHA-256 framing + tamper rejection
    payload = {"status": "ok", "vals": list(range(200))}
    framed = emit_chunked_json("LANE3_TEST", payload, chunk_size=120)
    assert decode_chunked_json("LANE3_TEST", framed) == payload
    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        decode_chunked_json("LANE3_TEST", framed.replace('"gzip_base64":"', '"gzip_base64":"A', 1))

    # 3. Full single-session --dry-run-cpu end-to-end check (scoped schema_proxy + saturation + 0fc60f4 strip + 42eac82 denylist + chunk receipt)
    proc = subprocess.run(
        [sys.executable, str(LANE3_DIR / "run_nebius_ergo_single_session.py"), "--dry-run-cpu"],
        capture_output=True, text=True, timeout=90, check=True,
    )
    decoded = decode_chunked_json("LANE3_ERGO_SINGLE_SESSION", proc.stdout)
    assert decoded["status"] == "ok_dry_run"
    sl = decoded["schema_proxy_slowloop"]
    assert sl["scope"] == "2_layer_d64_vocab256_schema_proxy_not_1t_weights"
    assert sl["all_ok"] is True
    s0 = sl["seeds"][0]
    assert s0["retraction_exact_all"] == 1.0
    assert s0["retract_max_frob_rel_err"] <= 1e-4
    assert s0["repeat_retract_noop_all"] is True and s0["repeat_retract_exact_all"] is None
    assert s0["anchor_refresh_cadence_match"] is True
    assert s0["post_skip_lora_a_match"] is True
    assert s0["retracted_skill_residual_stages"] == []
    assert isinstance(s0["cf_proxy_logit_kl"], float)
    assert sl["saturation_exercise"]["truncation_observed_and_lossy_detected"] is True
    fl = decoded["dry_run_fastloop_check"]
    assert fl["strip_report"]["residual_refs"] == 0
    assert fl["holdout_overlap"] == 0
    assert fl["denied_fetch_blocked"] is True
    assert fl["denied_fetch_blocked_owner_qualified"] is True
    assert fl["denied_unpinned_repo_blocked"] is True
    assert fl["cache_admits"] >= 1 and fl["cache_hits"] >= 1
    assert fl["cache_evicted_on_retract"] >= 1
    assert fl["post_retract_cache_hits_delta"] == 0
    assert fl["post_retract_blocked_lookups_delta"] >= 1
    assert fl["vbm_wrong_reuse"] == 0
    assert fl["live_prompt_mode"] == "retrieval_in_prompt_liveness"
    assert fl["sandboxed_rlm_repl_exercised"] is False


def test_non_tautological_unmerge_noop_lossy_and_vacuous_swap_gate_controls(tmp_path: Path) -> None:
    """Prove fixes for #17299 (lossy exact=0 & repeat noop), #17310 (vacuous swap gate), #17311 (receipt split), #17318 (deconfounded CF)."""
    import json
    import pytest
    from safetensors.torch import save_file
    from run_nebius_ergo_single_session import (
        REAL_LAYER1_BF16_KEYS,
        REAL_LAYER1_FROZEN_KEYS,
        SCHEMA_PROXY_SCOPE,
        benchmark_real_ergo_layer1_bf16_swap,
        validate_lane3_receipt_separation,
    )

    # 1. Repeat un_merge returns noop_already_retracted=True, exact=None; lossy rebuild returns exact=0.0 & frob_rel_err > 1e-4 (#17299)
    torch.manual_seed(123)
    lin = nn.Linear(32, 32, bias=False)
    mod = SelectiveBF16LoRALinear(lin, r=4, max_cum_rank=6, lora_alpha=8.0)
    for sid in range(3):
        mod.lora_B.data.normal_(std=0.2)
        mod.commit_stage(sid)
    res_lossy = mod.un_merge_stages({1})  # 2 surviving stages x r=4 = 8 > max_cum_rank=6 -> lossy!
    assert res_lossy["noop_already_retracted"] is False
    assert res_lossy["cum_lossless"] is False
    assert res_lossy["exact"] == 0.0
    assert res_lossy["frob_rel_err"] > 1e-4 and res_lossy["frob_abs_err"] > 0.0

    # @boop #17345: anchor_lossless preserves cap-loss state from snapshot_anchor_bank even when untouched!
    mod.snapshot_anchor_bank()
    assert mod.anchor_bank_lossless is False
    mod.lora_B.data.normal_(std=0.2)
    mod.commit_stage(99)
    res_untouched_anc = mod.un_merge_stages({99})
    assert res_untouched_anc["anchor_lossless"] is False

    res_noop = mod.un_merge_stages({1})  # already retracted -> explicit no-op, NOT fake exact=1.0
    assert res_noop["noop_already_retracted"] is True
    assert res_noop["exact"] is None

    # 2. Reproduce @thud #17310 vacuous empty weight map -> gate MUST reject (gate_ok=False)
    empty_dir = tmp_path / "empty_ergo"
    empty_dir.mkdir()
    (empty_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {}}), encoding="utf-8")
    empty_res = benchmark_real_ergo_layer1_bf16_swap(empty_dir)
    assert empty_res["gate_ok"] is False

    # 3. Positive control: valid rectangular Layer-1 safetensors fixture with REAL tok_embeddings + AdamW 12-stage training + rollback!
    valid_dir = tmp_path / "valid_ergo"
    valid_dir.mkdir()
    tensors: dict[str, torch.Tensor] = {}
    wm: dict[str, str] = {}
    shard = "model-00001-of-00001.safetensors"
    rect_shapes = {
        REAL_LAYER1_BF16_KEYS[0]: (320, 256),  # wqkv (256 prefix + 64 tail, exact 4:1 ratio as Ergo 10240x8192!)
        REAL_LAYER1_BF16_KEYS[1]: (256, 256),  # wo
        REAL_LAYER1_BF16_KEYS[2]: (512, 256),  # gated shared_up_proj (2 * in_down)
        REAL_LAYER1_BF16_KEYS[3]: (256, 256),  # shared_down_proj
    }
    for k, shp in rect_shapes.items():
        tensors[k] = torch.randn(*shp, dtype=torch.bfloat16) * 0.02
        wm[k] = shard
    for k in REAL_LAYER1_FROZEN_KEYS:
        tensors[k] = torch.randint(0, 255, (64, 64), dtype=torch.uint8)
        wm[k] = shard
    save_file(tensors, str(valid_dir / shard))
    (valid_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}), encoding="utf-8")

    # Negative control (#17422): missing tok_embeddings.weight MUST fail closed when require_real_tok_embeddings=True!
    missing_emb_res = benchmark_real_ergo_layer1_bf16_swap(valid_dir, require_real_tok_embeddings=True)
    assert missing_emb_res["gate_ok"] is False and missing_emb_res["used_real_tok_embeddings"] is False

    # Now add tok_embeddings.weight (600 x 256) and verify full positive control including 64/64 QKV tail-row grad coverage!
    tensors["tok_embeddings.weight"] = torch.randn(600, 256, dtype=torch.bfloat16) * 0.25
    wm["tok_embeddings.weight"] = shard
    save_file(tensors, str(valid_dir / shard))
    (valid_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}), encoding="utf-8")

    valid_res = benchmark_real_ergo_layer1_bf16_swap(valid_dir, require_real_tok_embeddings=True)
    assert valid_res["gate_ok"] is True
    assert valid_res["used_real_tok_embeddings"] is True
    assert valid_res["n_real_bf16_wrapped"] == 4
    assert valid_res["n_real_frozen_mxfp4_router_audited"] == 6
    assert valid_res["n_real_frozen_mutated"] == 0
    assert valid_res["n_real_stages_trained"] == 12
    assert valid_res["n_real_adamw_steps"] == 48
    assert valid_res["all_4_proj_connected_every_stage"] is True
    assert valid_res["wqkv_prefix_pos_grad_rows_min"] == 256
    assert valid_res["wqkv_tail_rows_total"] == 64 and valid_res["wqkv_tail_pos_grad_rows_min"] == 64
    assert valid_res["all_stages_loss_decreased"] is True
    assert valid_res["stage2_loss_reversed"] is True
    assert valid_res["stage2_retraction_specific"] is True
    assert valid_res["stage2_reversal_ratio"] >= 0.5
    assert valid_res["rollback_regime"] == "lossless_regime"
    assert valid_res["scope"] == "synthetic_1layer_composition_of_real_layer1_projections"
    assert valid_res["max_abs_base_restore_diff"] == 0.0
    assert valid_res["rank_measured_full"] == 192
    assert valid_res["real_layer1_n_cum_carriers_before"] == 4
    assert valid_res["real_layer1_n_anchor_carriers_before"] == 4
    assert valid_res["real_layer1_unmerge"]["n_non_noop_modules"] == 4.0
    assert valid_res["real_layer1_unmerge"]["exact_all"] == 1.0
    assert valid_res["real_layer1_unmerge"]["max_frob_rel_err"] <= 1e-4
    assert valid_res["real_layer1_residual_stages"] == []
    assert valid_res["real_layer1_repeat_unmerge_noop"]["noop_all"] is True
    assert valid_res["real_layer1_repeat_unmerge_noop"]["n_non_noop_modules"] == 0.0
    assert valid_res["real_layer1_repeat_unmerge_noop"]["exact_all"] is None

    # Negative controls for #17378/#17379/#17386: assert_finite_grads(require_all_connected=True) rejects empty/None/zero grads
    with pytest.raises(RuntimeError, match="empty parameter list"):
        assert_finite_grads([], require_all_connected=True)
    p_none = nn.Parameter(torch.randn(4, 4))
    with pytest.raises(RuntimeError, match="Disconnected parameter"):
        assert_finite_grads([p_none], require_all_connected=True)
    p_zero = nn.Parameter(torch.randn(4, 4))
    p_zero.grad = torch.zeros_like(p_zero)
    with pytest.raises(RuntimeError, match="All gradients were zero"):
        assert_finite_grads([p_zero], require_all_connected=True)

    # 4. Hard receipt separation guard (#17311): rejects proxy leakage and refuses stub backend in live mode
    with pytest.raises(RuntimeError, match="Receipt contamination"):
        validate_lane3_receipt_separation({
            "mode": "dry_run_cpu",
            "schema_proxy_slowloop": {"scope": SCHEMA_PROXY_SCOPE},
            "ergo_1t_fake": {"note": SCHEMA_PROXY_SCOPE},
        })
    with pytest.raises(RuntimeError, match="non-real GigaLean backend"):
        validate_lane3_receipt_separation({
            "mode": "nebius_8xb200_live",
            "schema_proxy_slowloop": {"scope": SCHEMA_PROXY_SCOPE},
            "ergo_1t_layer1_bf16_training_and_rollback": {
                "n_real_bf16_wrapped": 4,
                "n_real_frozen_mxfp4_router_audited": 6,
                "all_4_proj_connected_every_stage": True,
                "used_real_tok_embeddings": True,
            },
            "ergo_1t_live_gigalean_fastloop": {"env_backend": "synthetic_dry_run_stub"},
        })

    # 5. Regression for b9b0ef0f host-Python ModuleNotFoundError('torch') & #17598/#17603 pre-626GB import probe
    import os
    import subprocess
    from run_nebius_ergo_single_session import _run_in_venv_json, check_required_imports

    host_check = subprocess.run(
        [
            sys.executable,
            "-c",
            f"import sys; sys.modules['torch'] = None; sys.path.insert(0, {str(LANE3_DIR)!r}); "
            "import run_nebius_ergo_single_session as m; assert hasattr(m, '_run_in_venv_json')",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert host_check.returncode == 0, host_check.stderr
    imp_ok = check_required_imports(("torch", "safetensors", "ergo_selective_bf16_ops", "nebius_ergo_slowloop_session"))
    assert imp_ok["ok"] is True and len(imp_ok["modules"]) == 4
    with pytest.raises(ModuleNotFoundError):
        check_required_imports(("nonexistent_lane3_pkg_xyz",))
    rc, res_j, err_j = _run_in_venv_json(
        sys.executable,
        f"__import__('run_nebius_ergo_single_session').audit_ergo_checkpoint_roles(Path({str(valid_dir)!r}))",
        env=dict(os.environ),
        out_path=tmp_path / "venv_role_audit.json",
        timeout=30,
    )
    assert rc == 0 and res_j is not None and "role_counts" in res_j, err_j
