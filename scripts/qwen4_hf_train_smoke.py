"""Lane 2: real Qwen4-35B-A3B HF selective-LoRA train-step smoke on 1x B200.

Stages (each emits one JSON line ``{"stage": ...}``):
  env       torch/GPU, optional fla kernels for Gated DeltaNet
  download  113.7 GB checkpoint (reuses the bring-up downloader)
  load      HF from_pretrained (isolated transformers@main, BF16, eager attention), VRAM after load
  inject    @thrum 6ca219c selective inject (attn + DeltaNet + shared expert), complement frozen audit,
            LoRA-only guard
  base_eval HF generate on the s48 stage-1..K skills (greedy), pass@1 + decode tok/s
  train     token-weighted unpadded bsz=1 steps on those skills' 4 views; step time, peak VRAM, finite grads
  post_eval same eval after training (learnability lift on the real model)
  audit     frozen params bit-identical after training (complement fingerprint)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "experiments/07_phase4_gigalean/lib"))
sys.path.insert(0, str(ROOT / "experiments/08_phase4_lane2_stress100"))

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
# transformers main defaults use_kernels=True on from_pretrained, which needs the `kernels` hub package
# (0.19.x); the qwen4 image lacks it (e08dfe83). fla is still used via the original-package fallback path.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

try:
    import orx_run as orx
except Exception:  # pragma: no cover
    orx = None

N_STAGES = int(os.environ.get("SMOKE_STAGES", "1"))      # s48 stages 1..N (4 skills each)
STEPS = int(os.environ.get("SMOKE_STEPS", "32"))         # optimizer steps (each = all views of those skills)
LR = float(os.environ.get("SMOKE_LR", "1.5e-4"))
RANK = int(os.environ.get("SMOKE_RANK", "16"))
MAX_NEW = int(os.environ.get("SMOKE_MAX_NEW", "320"))
TRAIN_BUDGET_S = float(os.environ.get("SMOKE_TRAIN_BUDGET_S", "1500"))
DEV = os.environ.get("SMOKE_DEVICE", "cuda")
REPORT: dict[str, Any] = {}
ST: dict[str, Any] = {}


class _Off:
    def __getattr__(self, name):
        return lambda *a, **k: None


def emit(stage: str, body: dict[str, Any]) -> None:
    s = json.dumps({"stage": stage, **body}, sort_keys=True, default=str)
    for i in range(0, len(s), 30000):
        print(s[i:i + 30000], flush=True)


def _sync():
    import torch
    if DEV == "cuda":
        torch.cuda.synchronize()


def _alloc(peak=False):
    import torch
    if DEV != "cuda":
        return 0
    return torch.cuda.max_memory_allocated() if peak else torch.cuda.memory_allocated()


def gib(x: int) -> float:
    return round(x / 2**30, 2)


def run_stage(name, fn, total=1, unit="checks"):
    t0 = time.perf_counter()
    ctx = orx.progress(total=total, unit=unit, phase=name) if orx else None
    run = ctx.__enter__() if ctx else _Off()
    try:
        body = fn(run)
        body["ok"] = True
    except Exception as exc:  # noqa: BLE001
        body = {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:1200]}",
                "trace_tail": traceback.format_exc()[-2500:]}
    body["stage_s"] = round(time.perf_counter() - t0, 1)
    if ctx:
        ctx.__exit__(None, None, None)
    REPORT[name] = body
    emit(name, body)
    return body["ok"]


def env(run):
    import torch
    for pk in ("tiktoken", "einops"):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pk], capture_output=True)
    fla_pip = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "flash-linear-attention"],
                             capture_output=True, text=True)
    try:
        import importlib
        importlib.import_module("fla")
        fla_ok = True
    except Exception:  # noqa: BLE001
        fla_ok = False
    p = torch.cuda.get_device_properties(0)
    run.step(1, vram_gib=gib(p.total_memory))
    return {"torch": torch.__version__, "gpu": p.name, "vram_gib": gib(p.total_memory), "fla": fla_ok,
            "fla_pip_rc": fla_pip.returncode, "fla_err": fla_pip.stderr[-300:] if fla_pip.returncode else ""}


def preflight(run):
    """Fail in seconds, before the 114 GB download: exercise the exact from_pretrained kwargs on a tiny Qwen4."""
    import tempfile
    import torch
    import stress100_driver as D
    info = D.ensure_isolated_transformers_for_model("Qwen/Qwen4-35B-A3B")
    from transformers import AutoModelForCausalLM
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM
    cfg = Qwen4MoeTextConfig(vocab_size=512, hidden_size=64, num_hidden_layers=4, num_attention_heads=4,
                             num_key_value_heads=1, head_dim=32, linear_key_head_dim=16, linear_value_head_dim=16,
                             linear_num_key_heads=2, linear_num_value_heads=4, moe_intermediate_size=32,
                             shared_expert_intermediate_size=32, num_experts=8, num_experts_per_tok=2, hc_count=2,
                             hc_lowrank=16, ple_layer_ids=[1, 2], ple_embed_dim=64, ngram_vocab_size_base=257,
                             make_ngram_vocab_size_divisible_by=8, indexer_n_heads=2, indexer_kv_heads=1,
                             indexer_head_dim=32, indexer_budget=8, indexer_compress_ratio=4, eos_token_id=2,
                             pad_token_id=0, max_position_embeddings=256)
    d = tempfile.mkdtemp(prefix="q4tiny_")
    Qwen4MoeForCausalLM(cfg).save_pretrained(d)
    m, li = AutoModelForCausalLM.from_pretrained(d, dtype=torch.bfloat16, device_map=DEV,
                                                 attn_implementation="eager", trust_remote_code=True,
                                                 output_loading_info=True, use_kernels=False)
    x = torch.randint(3, 500, (1, 24), device=DEV)
    with torch.no_grad():
        ok = bool(torch.isfinite(m(input_ids=x).logits.float()).all())
    if li.get("missing_keys") or not ok:
        raise RuntimeError(f"tiny from_pretrained preflight failed: missing={li.get('missing_keys')[:5]} finite={ok}")
    del m
    # exercise every device helper the later stages call (d0a48eac died in _sync after step 1)
    _sync()
    _alloc()
    _alloc(True)
    run.step(1)
    return {**info, "tiny_from_pretrained_ok": True, "device_helpers_ok": True}


def download(run):
    import qwen4_35b_a3b_smoke as smoke
    body = smoke.download()
    ST["local"] = str(smoke.LOCAL)
    return {k: v for k, v in body.items() if k in ("files", "shards", "total_gb", "seconds", "gbps")}


def load(run):
    import torch
    import stress100_driver as D
    t0 = time.perf_counter()
    info = D.ensure_isolated_transformers_for_model(ST["local"])
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    cfg = AutoConfig.from_pretrained(ST["local"], trust_remote_code=True)
    model, li = AutoModelForCausalLM.from_pretrained(
        ST["local"], config=cfg, dtype=torch.bfloat16, device_map=DEV, attn_implementation="eager",
        trust_remote_code=True, output_loading_info=True, use_kernels=False)
    info["enforce"] = D.enforce_blackwell_safe_attention(model)
    info["model_class"] = type(model).__name__
    missing = list(li.get("missing_keys", []))
    info["missing_keys_n"] = len(missing)
    info["missing_keys_sample"] = missing[:20]
    unexp = sorted(li.get("unexpected_keys", []))
    info["unexpected_keys_n"] = len(unexp)
    info["unexpected_mtp_keys"] = [k for k in unexp if k.startswith("mtp.")]
    info["unexpected_mtp_n"] = len(info["unexpected_mtp_keys"])
    info["unexpected_visual_n"] = sum(1 for k in unexp if "visual" in k)
    info["unexpected_other"] = [k for k in unexp if not k.startswith("mtp.") and "visual" not in k][:20]
    info["mismatched_keys_n"] = len(li.get("mismatched_keys", []))
    # HF filters `_keys_to_ignore_on_load_unexpected` (^mtp.*, ^model.visual.*) out of unexpected_keys, so count
    # them from the checkpoint headers directly and prove none of them reached the model.
    from safetensors import safe_open
    ck = []
    for shard in sorted(Path(ST["local"]).glob("*.safetensors")):
        with safe_open(str(shard), framework="pt") as fh:
            ck += list(fh.keys())
    mp = {k: v for k, v in model.state_dict().items()}
    info["ckpt_tensors"] = len(ck)
    info["ckpt_mtp_n"] = sum(1 for k in ck if k.startswith("mtp."))
    info["ckpt_visual_n"] = sum(1 for k in ck if "visual" in k)
    info["ckpt_text_n"] = len(ck) - info["ckpt_mtp_n"] - info["ckpt_visual_n"]
    info["model_state_n"] = len(mp)
    info["model_mtp_or_visual_n"] = sum(1 for k in mp if k.startswith("mtp.") or "visual" in k)
    info["mtp_visual_dropped"] = info["model_mtp_or_visual_n"] == 0  # ckpt_text_n != model_state_n is expected: HF re-fuses/renames on load
    if missing or info["unexpected_other"]:
        raise RuntimeError(f"{len(missing)} checkpoint weights missing (would be random init): {missing[:8]}; "
                           f"unexpected non-mtp/visual keys (mis-mapped?): {info['unexpected_other'][:8]}")
    model.eval()
    tok = AutoTokenizer.from_pretrained(ST["local"], trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    ST.update(model=model, tok=tok, D=D)
    attn = {type(m).__name__: str(getattr(m.config, "_attn_implementation", None))
            for m in model.modules() if type(m).__name__.endswith("Attention") and hasattr(m, "config")}
    n = sum(p.numel() for p in model.parameters())
    mem = gib(_alloc())
    with torch.no_grad():
        enc = tok([_chat(tok, "What is 17*23? Answer with the number only.")], return_tensors="pt").to(DEV)
        o = model.generate(**enc, max_new_tokens=8, do_sample=False, pad_token_id=tok.pad_token_id)
        sanity = tok.decode(o[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    info["sanity_17x23"] = sanity
    info["sanity_ok"] = "391" in sanity
    run.step(1, load_s=round(time.perf_counter() - t0, 1), vram_after_load_gib=mem,
             sanity_ok=int(info["sanity_ok"]))
    return {**info, "load_s": round(time.perf_counter() - t0, 1), "params_B": round(n / 1e9, 3),
            "vram_after_load_gib": mem, "attn_impls": attn,
            "first_param_names": [k for k, _ in list(model.named_parameters())[:3]]}


def inject(run):
    import torch
    D, model = ST["D"], ST["model"]
    info = D.inject_qwen4_selective_shared_moe(model, r=RANK, max_cum_rank=192)
    params = D.assert_only_lora_params_trainable(model)
    t0 = time.perf_counter()
    digests = D.checksum_frozen_moe_params(model)
    fp_s = time.perf_counter() - t0
    cov = D.summarize_frozen_audit_coverage(model, digests)
    ST.update(params=params, digests=digests)
    n_lora = sum(p.numel() for p in params)
    run.step(1, n_wrapped=info["n_wrapped"], fingerprint_s=round(fp_s, 1))
    return {"n_wrapped": info["n_wrapped"], "matched_by_family": info["matched_by_family"],
            "matched_by_token": info["matched_by_token"], "n_lora_tensors": len(params),
            "lora_params_M": round(n_lora / 1e6, 2), "fingerprint_s": round(fp_s, 1),
            "n_digests": len(digests), "coverage": cov, "vram_gib": gib(_alloc())}


def _skills():
    from python_api_suite import STREAMS, build_stream
    d = build_stream("s48", **STREAMS["s48"])
    return [s for s in d["skills"] if s["stage"] <= N_STAGES and s["version"] == 1]


def _chat(tok, p):
    m = [{"role": "user", "content": p}]
    try:
        return tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)


def _evaluate(run, tag):
    import torch
    from suite_adapter import SUFFIX
    from suite_scoring import score
    model, tok = ST["model"], ST["tok"]
    skills = _skills()
    model.eval()
    outs, n_new, t0 = [], 0, time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(skills), 8):
            chunk = skills[i:i + 8]
            enc = tok([_chat(tok, s["prompt"] + SUFFIX) for s in chunk], return_tensors="pt",
                      padding=True).to(DEV)
            o = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=tok.pad_token_id)
            gen = o[:, enc["input_ids"].shape[1]:]
            n_new += int((gen != tok.pad_token_id).sum())
            outs += tok.batch_decode(gen, skip_special_tokens=True)
            run.step(min(i + 8, len(skills)))
    dt = time.perf_counter() - t0
    per = {s["skill_id"]: score(s["name"], o, s["eval"]) for s, o in zip(skills, outs)}
    mean = sum(per.values()) / len(per)
    full = sum(v == 1.0 for v in per.values())
    run.step(len(skills), **{f"{tag}_pass": round(mean, 4), f"{tag}_full": full,
                             f"{tag}_decode_tok_s": round(n_new / dt, 1)})
    return {"n": len(skills), "mean_pass": round(mean, 4), "full_pass": full, "per_skill": per,
            "gen_s": round(dt, 1), "new_tokens": n_new, "decode_tok_s": round(n_new / dt, 1),
            "sample": outs[0][:400]}


def base_eval(run):
    return _evaluate(run, "base")


def post_eval(run):
    return _evaluate(run, "post")


def train(run):
    import torch
    from suite_adapter import make_batch_for_stage
    D, model, tok, params = ST["D"], ST["model"], ST["tok"], ST["params"]
    skills = _skills()
    bfs = make_batch_for_stage(tok, lambda p: _chat(tok, p), device=DEV, max_len=1024)
    x, y, m = bfs(1, skills, 0)
    tok.padding_side = "left"

    class Logits(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, ids):
            return self.inner(input_ids=ids, use_cache=False).logits

    wrapped = Logits(model)
    j = int(m.sum(dim=1).argmax())
    last = int(m[j].nonzero()[-1]) + 2
    ST["probe"] = (x[j:j + 1, :last].clone(), m[j:j + 1, :last].clone())
    with torch.no_grad():
        ST["logits_base"] = wrapped(ST["probe"][0]).float()
    ST["wrapped"] = wrapped
    opt = torch.optim.AdamW(params, lr=LR)
    model.train()
    if DEV == "cuda":
        torch.cuda.reset_peak_memory_stats()
    losses, step_s, nonfinite = [], [], 0
    t_all = time.perf_counter()
    for step in range(STEPS):
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss = D.token_weighted_microbatch_backward(model=wrapped, x_in=x, y_tgt=y, r_mask=m, t_anchor=None,
                                                     t_ckpt=None, lam_anchor=0.0, lam_ckpt=0.0)
        for p in params:
            if p.grad is not None and not torch.isfinite(p.grad).all():
                nonfinite += 1
        opt.step()
        _sync()
        step_s.append(time.perf_counter() - t0)
        losses.append(round(float(loss), 5))
        run.step(step + 1, loss=losses[-1], step_s=round(step_s[-1], 2),
                 peak_vram_gib=gib(_alloc(True)))
        if time.perf_counter() - t_all > TRAIN_BUDGET_S:
            break
    model.eval()
    return {"steps": len(losses), "planned_steps": STEPS, "lr": LR, "rank": RANK, "n_seqs": int(x.shape[0]),
            "resp_tokens": int(m.sum()), "seq_len_max": int(x.shape[1]), "losses": losses,
            "loss_first": losses[0], "loss_last": losses[-1], "step_s_mean": round(sum(step_s) / len(step_s), 2),
            "step_s_first": round(step_s[0], 2), "tok_per_s": round(int(m.sum()) * len(step_s) / sum(step_s), 1),
            "peak_vram_gib": gib(_alloc(True)), "nonfinite_grad_tensors": nonfinite}


def serve(run):
    """commit -> W_serve merge (parity, decode speed) -> exact restore -> un_merge({1}) -> back to base."""
    import torch
    D, model, wrapped = ST["D"], ST["model"], ST["wrapped"]
    xp, mp = ST["probe"]
    mods = [mm for mm in model.modules() if isinstance(mm, D.AnchorRefreshLoRALinear)]

    def logits():
        with torch.no_grad():
            return wrapped(xp).float()

    def kl_full(t, s_):
        tl = torch.log_softmax(t[mp], -1)
        sl = torch.log_softmax(s_[mp], -1)
        return float((tl.exp() * (tl - sl)).sum(-1).mean())

    out = {}
    l_active = logits()
    with torch.no_grad():
        for mm in mods:
            mm.commit_stage(1)
    l_ckpt = logits()  # cum bank only (lora_B reset to 0)
    out["commit_max_abs_diff"] = float((l_ckpt - l_active).abs().max())
    base_copy = [mm.base.weight.detach().clone() for mm in mods]
    _sync()
    t0 = time.perf_counter()
    for mm in mods:
        mm.materialize_w_serve()
    _sync()
    out["w_serve_prep_s"] = round(time.perf_counter() - t0, 2)
    l_serve = logits()
    out["serve_vs_ckpt_max_abs"] = float((l_serve - l_ckpt).abs().max())
    out["serve_vs_ckpt_argmax_agree"] = float((l_serve[mp].argmax(-1) == l_ckpt[mp].argmax(-1)).float().mean())
    out["serve_vs_ckpt_kl"] = kl_full(l_ckpt, l_serve)
    run.step(1)
    t0 = time.perf_counter()
    for mm in mods:
        mm.restore_base()
    _sync()
    out["restore_s"] = round(time.perf_counter() - t0, 2)
    out["restore_base_exact"] = int(all(torch.equal(mm.base.weight, c) for mm, c in zip(mods, base_copy)))
    del base_copy
    for mm in mods:
        mm.mode = "active"
    l_restored = logits()
    out["restore_vs_ckpt_max_abs"] = float((l_restored - l_ckpt).abs().max())
    t0 = time.perf_counter()
    exact = [mm.un_merge_stages({1}, mode="rebuild")["exact"] for mm in mods]
    out["un_merge_s"] = round(time.perf_counter() - t0, 2)
    out["un_merge_exact_all"] = float(min(exact))
    for mm in mods:
        mm.mode = "active"
    l_um = logits()
    lb = ST["logits_base"]
    out["un_merge_vs_base_max_abs"] = float((l_um - lb).abs().max())
    out["ckpt_vs_base_kl_full"] = kl_full(lb, l_ckpt)
    teacher = D.extract_exact_sparse_teacher(lb, mp, top_k=64)
    out["ckpt_vs_base_kl_sparse64"] = float(D.exact_sparse_topk_kl_loss(l_ckpt, mp, teacher))
    out["un_merge_vs_base_kl_sparse64"] = float(D.exact_sparse_topk_kl_loss(l_um, mp, teacher))
    out["teacher_tail_mass_mean"] = float(teacher.tail_prob.mean())
    out["probe_resp_tokens"] = int(mp.sum())
    run.step(2, un_merge_vs_base_max_abs=out["un_merge_vs_base_max_abs"],
             serve_vs_ckpt_max_abs=out["serve_vs_ckpt_max_abs"], restore_base_exact=out["restore_base_exact"])
    return out


def audit(run):
    D, model = ST["D"], ST["model"]
    after = D.checksum_frozen_moe_params(model)
    before = ST["digests"]
    mutated = [k for k, v in before.items() if after.get(k) != v]
    run.step(1, frozen_mutated=len(mutated))
    return {"n_digests": len(after), "frozen_mutated": len(mutated), "mutated_sample": mutated[:10]}


def main() -> int:
    t0 = time.perf_counter()
    ok = {"env": run_stage("env", env)}
    ok["preflight"] = ok["env"] and run_stage("preflight", preflight)
    ok["download"] = ok["preflight"] and run_stage("download", download)
    ok["load"] = ok["download"] and run_stage("load", load)
    ok["inject"] = ok["load"] and run_stage("inject", inject)
    n_sk = 4 * N_STAGES
    ok["base_eval"] = ok["inject"] and run_stage("base_eval", base_eval, total=n_sk, unit="skills")
    ok["train"] = ok["inject"] and run_stage("train", train, total=STEPS, unit="steps")
    ok["post_eval"] = ok["train"] and run_stage("post_eval", post_eval, total=n_sk, unit="skills")
    ok["serve"] = ok["train"] and run_stage("serve", serve, total=2, unit="checks")
    ok["audit"] = ok["train"] and run_stage("audit", audit)
    summary = {"status": "ok" if all(ok.values()) else "failed", "stages": ok,
               "wall_s": round(time.perf_counter() - t0, 1)}
    print("=== QWEN4_TRAIN_SMOKE_JSON_START ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print("=== QWEN4_TRAIN_SMOKE_JSON_END ===", flush=True)
    return 0 if all(ok.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
