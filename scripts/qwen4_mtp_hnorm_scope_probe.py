"""Lane 2 MTP step 3: which `pre_fc_norm_hidden` scope does the real Qwen4-35B-A3B MTP head expect?

HF transformers main (MtpLayerHC) normalises the 8192-d pre-mixer HC state per 2048-d stream
(`Qwen4MoeTextRMSNorm(8192, group_size=2048)`); vLLM's Qwen4ExpMTP uses one GemmaRMSNorm over all 8192
(@tilde #16515). Both scale by (1 + w). This probe loads the real main model + `MtpModel.from_pretrained`,
teacher-forces the MTP head on the main model's own greedy continuations, and scores the depth-1 draft
(token t+2 from state t and token t+1) under both scopes:
  - top1_vs_main: agreement with the main model's own argmax at t+2 (greedy draft-acceptance proxy)
  - top1_vs_text / ce_text: against the realised tokens
The scope the checkpoint was trained with should win clearly; a near-tie means the streams have similar RMS.
Reuses the train smoke's env/preflight/download/load stages. SMOKE_DEVICE=cpu runs a tiny random-weight dry run.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen4_hf_train_smoke as T  # noqa: E402

PROMPTS = [
    "Write a Python function that parses an ISO-8601 date string and returns the weekday name.",
    "Explain, step by step, why the sum of the first n odd numbers equals n squared.",
    "Summarise the main causes of the French Revolution in one paragraph.",
    "Write a short bash script that finds the five largest files under a directory.",
    "Describe how a hash map handles collisions, with a small example.",
    "Translate into French: The library opens at nine and closes at six on weekdays.",
    "Write a SQL query that returns the top three customers by total order value.",
    "What are the trade-offs between TCP and UDP for a real-time multiplayer game?",
]
MAX_NEW = int(os.environ.get("MTP_MAX_NEW", "128"))


def mtp_scope(run):
    import torch
    from transformers.modeling_layers import MtpModel
    model, tok = T.ST["model"], T.ST["tok"]
    t0 = time.perf_counter()
    mtp = MtpModel.from_pretrained(model, device_map={"": T.DEV}).eval()
    load_s = round(time.perf_counter() - t0, 1)
    layer = mtp.layers[0]
    hnorm = layer.hnorm
    info = {"mtp_load_s": load_s, "mtp_layers": len(mtp.layers), "hnorm_shape": list(hnorm.weight.shape),
            "hnorm_group_size_default": hnorm.group_size,
            "mtp_params_M": round(sum(p.numel() for n, p in mtp.named_parameters()
                                      if "embed_tokens" not in n and "shared_head" not in n) / 1e6, 2),
            "head_tied": mtp.shared_head.weight.data_ptr() == model.lm_head.weight.data_ptr()
            if hasattr(mtp, "shared_head") else None,
            "embed_tied": mtp.embed_tokens.weight.data_ptr() == model.get_input_embeddings().weight.data_ptr()}
    scopes = {"per_stream_2048": hnorm.group_size or 2048, "full_8192": None}
    agg = {s: {"n": 0, "main": 0, "text": 0, "ce": 0.0} for s in scopes}
    stream_rms, scope_diff = [], []
    seqs = []
    for i, p in enumerate(PROMPTS):
        enc = tok([T._chat(tok, p)], return_tensors="pt").to(T.DEV)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=tok.pad_token_id)
        seqs.append((out, enc["input_ids"].shape[1]))
        run.step(i + 1)
    for out, plen in seqs:
        x = out[:, : out.shape[1]]
        L = x.shape[1]
        with torch.no_grad():
            mo = model(input_ids=x, output_hidden_states=-1, tie_last_hidden_states=False, use_cache=False)
            h = mo.hidden_states[-1]  # (1, L, 4*2048) pre-final-mixer HC state
            main_arg = mo.logits.argmax(-1)  # main_arg[:, j] predicts token j+1
            r = h.float().unflatten(-1, (4, -1)).pow(2).mean(-1).sqrt()[0, plen - 1:]  # (n, 4) per-stream RMS
            stream_rms.append(r.mean(0).tolist())
            pos = torch.arange(1, L, device=x.device)[None]
            lgs = {}
            for s, g in scopes.items():
                hnorm.group_size = g
                y = mtp.forward_layer(0, h[:, :-1], pos, None, input_ids=x[:, 1:])
                lg = mtp._project_to_logits(y).float()  # lg[:, t] drafts token t+2
                lgs[s] = lg
                # score only generated region: drafted tokens t+2 for t+2 >= plen
                t_idx = torch.arange(max(plen - 2, 0), L - 2, device=x.device)
                pred = lg[0, t_idx].argmax(-1)
                tgt = x[0, t_idx + 2]
                agg[s]["n"] += int(t_idx.numel())
                agg[s]["text"] += int((pred == tgt).sum())
                agg[s]["main"] += int((pred == main_arg[0, t_idx + 1]).sum())
                agg[s]["ce"] += float(torch.nn.functional.cross_entropy(lg[0, t_idx], tgt, reduction="sum"))
            scope_diff.append(float((lgs["per_stream_2048"] - lgs["full_8192"]).abs().max()))
    hnorm.group_size = scopes["per_stream_2048"]
    res = {s: {"n": a["n"], "top1_vs_main": round(a["main"] / max(a["n"], 1), 4),
               "top1_vs_text": round(a["text"] / max(a["n"], 1), 4), "ce_text": round(a["ce"] / max(a["n"], 1), 4)}
           for s, a in agg.items()}
    import statistics
    rms = [statistics.fmean(c) for c in zip(*stream_rms)] if stream_rms else []
    info.update(scopes=res, stream_rms_mean=[round(v, 4) for v in rms],
                stream_rms_max_over_min=round(max(rms) / max(min(rms), 1e-12), 3) if rms else None,
                logit_maxabs_between_scopes=round(max(scope_diff), 5) if scope_diff else None,
                winner=("tie" if res["per_stream_2048"]["top1_vs_main"] == res["full_8192"]["top1_vs_main"]
                        else max(res, key=lambda s: res[s]["top1_vs_main"])),
                margin_vs_main=round(res["per_stream_2048"]["top1_vs_main"] - res["full_8192"]["top1_vs_main"], 4))
    run.step(len(PROMPTS) + 1, top1_per_stream=res["per_stream_2048"]["top1_vs_main"],
             top1_full=res["full_8192"]["top1_vs_main"])
    return info


def main() -> int:
    t0 = time.perf_counter()
    if T.DEV == "cpu":
        ok = {"load": T.run_stage("load", _tiny_load)}
    else:
        ok = {"env": T.run_stage("env", T.env)}
        ok["preflight"] = ok["env"] and T.run_stage("preflight", T.preflight)
        ok["download"] = ok["preflight"] and T.run_stage("download", T.download)
        ok["load"] = ok["download"] and T.run_stage("load", T.load)
    ok["mtp_scope"] = ok["load"] and T.run_stage("mtp_scope", mtp_scope, total=len(PROMPTS) + 1, unit="prompts")
    summary = {"status": "ok" if all(ok.values()) else "failed", "stages": ok,
               "wall_s": round(time.perf_counter() - t0, 1)}
    print("=== QWEN4_MTP_SCOPE_JSON_START ===\n" + json.dumps(summary, indent=2) + "\n=== QWEN4_MTP_SCOPE_JSON_END ===",
          flush=True)
    return 0 if all(ok.values()) else 1


def _tiny_load(run):
    """CPU dry run: tiny random Qwen4 + a checkpoint carrying the 31 real mtp.* names (see mapping check)."""
    import torch
    from transformers import AutoTokenizer
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM
    out_dir = os.environ["MTP_DRY_DIR"]
    model = Qwen4MoeForCausalLM.from_pretrained(out_dir, dtype=torch.float32, attn_implementation="eager",
                                                use_kernels=False).eval()
    model.config.name_or_path = out_dir
    model.config.dtype = torch.float32
    tok = AutoTokenizer.from_pretrained(os.environ.get("MTP_DRY_TOK", "Qwen/Qwen3-0.6B"))
    tok.padding_side = "left"
    T.ST.update(model=model, tok=tok)
    return {"dry": True}


if __name__ == "__main__":
    sys.exit(main())
