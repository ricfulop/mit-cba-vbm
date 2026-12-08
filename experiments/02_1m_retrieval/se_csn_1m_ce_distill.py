"""Phase 3 Wave 3B Lane 2E (SE+CSN 1M): Zero-Displacement Union Pool + 278M BGE-Reranker-Base Teacher ->
Distilled Full-12L BGE-base MRL-384 + High-Capacity 4L/12L d=768 BERT TinyBertCrossEncoder (M=64/128 & Cascade).

Directly solves BOTH root-cause failures diagnosed by Lane 2C (901ce184, #14183) on canonical `14ec04c5...`:
1. Zero-displacement Union Pool (`build_union_pool_gpu`: dense top-K_d U positive BM25 top-K_b -> M=128):
   Eliminates the -5.0pp `zero_lex_overlap` crash caused by additive/hard-gated BM25 while preserving
   all lexical hits on `low_lex` and `mid_lex` (`pool@128 -> ~0.77+`).
2. High-capacity 278M `BAAI/bge-reranker-base` teacher (replacing capacity-limited 15-19M MS-MARCO MiniLM):
   - Evaluates zero-shot, Stage-A, and Stage-B calibrated `bge-reranker-base` (3-way `val_500` checkpoint
     guard) AND logs its `test_1000` `M=128` Recall@8 empirical ceiling.
   - Distills 278M teacher soft distributions BACK INTO full-12L `BAAI/bge-base-en-v1.5` MRL-384 (KL+MNR)
     to lift `pool@128` and `zero_lex_overlap`.
   - Distills 278M teacher into high-capacity `d=768` BERT Cross-Encoders initialized from `bge-base-en-v1.5`
     (`bge_ce_4l_768` layers {0,4,8,11} & `bge_ce_12l_768`), served through @boop's fused-QKV + CLS-only
     final-layer `TinyBertCrossEncoder` / `ShortlistCrossEncoder.capture()` (`df2013c` `pack_bert_pairs`)
     at `M=32`, `M=64`, `M=128`, and 2-stage cascade `M=128 -> 4L-768 -> top-24 -> 12L-768 -> top-8` <= 5.0ms E2E.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import orx_run as orx
except Exception:
    class _Off:
        def __getattr__(self, name):
            return self

        def __call__(self, *args, **kwargs):
            return self

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    sys.modules["orx_run"] = _Off()
    import orx_run as orx

from vbm.lane_a.se_csn_diagnostics import CandidateCutoffDiagnostics
from vbm.lane_a.tiny_cross_encoder import (
    ShortlistCrossEncoder,
    TinyBertCrossEncoder,
    pack_bert_pairs,
)
from scripts.lane_a_se_csn_1m_cg_cross_encoder import (
    CudaGraphMRL384Encoder,
    CudaGraphShortlistCE,
    _collect_unused_csn_negatives,
    _compute_lex_slice_ids,
    _encode_mrl384_batch,
    _get_git_sha,
    encode_token_cache,
)
from scripts.lane_a_se_csn_1m_hybrid import (
    FastGPUBM25,
    _build_component_disjoint_1m_se_csn,
    _ensure_dependencies,
    _eval_arm,
    _exact_mcnemar,
    _norm_text,
    _ordered_ints_sha256,
    _ordered_texts_sha256,
    _pack_hits,
    _preflight_cuda_graphs,
    _run_guardrail_suites,
    _slice_diagnostics,
    _top8_flip_rates,
)

CANONICAL_CORPUS_SHA = "14ec04c50e051fd474605fef7fdc86aaacb7c6e1741941227d73b19fc8894034"


def scale_union_split(best_dk: int, best_bk: int, pool_m: int, *, base_m: int = 128) -> tuple[int, int]:
    """Scale (dense_k, bm25_k) proportionally for smaller pools (M=32, M=64) so BM25 slots aren't zeroed out."""
    if pool_m >= base_m or best_bk <= 0:
        dk = min(int(best_dk), int(pool_m))
        return dk, max(0, int(pool_m) - dk) if best_bk > 0 else 0
    bk_m = max(1, min(int(pool_m) - 1, int(round(pool_m * (float(best_bk) / float(base_m))))))
    return int(pool_m) - bk_m, bk_m


def build_union_pool_gpu(dense_sc, bm25_sc, *, dense_k: int = 96, bm25_k: int = 32, pool_m: int = 128):
    """Build exact length-`pool_m` union pool (dense top-dense_k U positive BM25 top-bm25_k U dense tail).

    Guarantees ZERO displacement of top-`dense_k` dense candidates on `zero_lex_overlap` queries while
    injecting positive BM25 hits on `low_lex`/`mid_lex` queries, 100% on GPU.
    """
    import torch

    n_docs = int(dense_sc.shape[0])
    m = min(int(pool_m), n_docs)
    dk = min(int(dense_k), m)
    bk = min(int(bm25_k), n_docs)
    _, d_all = torch.topk(dense_sc, m)
    if bk <= 0 or dk >= m:
        return d_all
    d_head = d_all[:dk]
    d_tail = d_all[dk:]
    b_vals, b_idx = torch.topk(bm25_sc, bk)
    in_head = (b_idx.unsqueeze(1) == d_head.unsqueeze(0)).any(dim=1)
    b_new = b_idx[(b_vals > 0.0) & (~in_head)]
    if b_new.numel() == 0:
        return d_all
    in_bnew = (d_tail.unsqueeze(1) == b_new.unsqueeze(0)).any(dim=1)
    merged = torch.cat([d_head, b_new, d_tail[~in_bnew]], dim=0)
    return merged[:m]


def compute_ce_kl_mnr_loss(
    q_emb,
    d_emb,
    teacher_logits,
    comp_q,
    comp_d,
    *,
    n_cands: int,
    scale: float = 20.0,
    temp_teacher: float = 1.5,
    kl_weight: float = 0.55,
):
    """Joint CE-to-BiEncoder KL distillation (over n_cands group) + component-masked in-batch MNR."""
    import torch
    import torch.nn.functional as F

    bs = int(q_emb.shape[0])
    d_grouped = d_emb.view(bs, n_cands, -1)
    grp_scores = torch.einsum("bd,bkd->bk", q_emb, d_grouped) * scale
    p_teacher = F.softmax(teacher_logits.float() / float(temp_teacher), dim=-1)
    kl_loss = F.kl_div(F.log_softmax(grp_scores.float(), dim=-1), p_teacher, reduction="batchmean")

    all_scores = (q_emb @ d_emb.T) * scale
    pos_cols = torch.arange(bs, device=q_emb.device, dtype=torch.long) * n_cands
    same_comp = comp_q.unsqueeze(1) == comp_d.unsqueeze(0)
    pos_mask = torch.zeros_like(same_comp)
    pos_mask[torch.arange(bs, device=q_emb.device), pos_cols] = True
    fn_mask = same_comp & (~pos_mask)
    mnr_loss = F.cross_entropy(all_scores.masked_fill(fn_mask, -1e4), pos_cols)
    return kl_weight * kl_loss + (1.0 - kl_weight) * mnr_loss, kl_loss.detach(), mnr_loss.detach()


def slice_bert_classifier_layers(hf_model, keep_layers: tuple[int, ...]):
    """Slice a BertForSequenceClassification to `keep_layers` (e.g. (0, 4, 8, 11)) for TinyBertCrossEncoder."""
    from torch import nn

    layers = hf_model.bert.encoder.layer
    hf_model.bert.encoder.layer = nn.ModuleList([layers[i] for i in keep_layers])
    hf_model.config.num_hidden_layers = len(keep_layers)
    return hf_model


def _train_bienc_stage1_and_mine(
    bienc_pairs: list[tuple[str, str, int]],
    unused_csn_negs: list[str],
    *,
    model_name: str = "BAAI/bge-base-en-v1.5",
    mrl_dim: int = 384,
    max_length: int = 48,
    stage1_epochs: int = 2,
    stage1_bs: int = 256,
    stage1_lr: float = 3.5e-5,
    n_se_negs: int = 4,
    n_csn_negs: int = 1,
    seed: int = 42,
):
    """Stage-1 MNR BGE-base + hard-negative mining (4 SE + 1 unused CSN = 6-way groups, 0 eval overlap)."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModel.from_pretrained(model_name).to(device=device, dtype=torch.float32)

    def _fwd_mrl(texts_b: list[str]):
        enc = tokenizer(texts_b, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
        cls_v = model(**enc).last_hidden_state[:, 0].float()
        return F.normalize(cls_v[:, :mrl_dim], p=2, dim=1), F.normalize(cls_v, p=2, dim=1)

    n_pairs = len(bienc_pairs)
    steps_s1 = (n_pairs // stage1_bs) * stage1_epochs
    opt1 = torch.optim.AdamW(model.parameters(), lr=stage1_lr, weight_decay=0.01)
    scale = 20.0
    s1_losses: list[float] = []
    step = 0
    warmup1 = max(1, int(0.1 * steps_s1))

    print(f"[bienc:s1] Training {model_name} MRL-{mrl_dim} on {n_pairs:,} pairs ({stage1_epochs} ep)", flush=True)
    model.train()
    for ep in range(stage1_epochs):
        perm = rng.permutation(n_pairs)
        ep_l, ep_st = 0.0, 0
        for st in range(0, n_pairs - stage1_bs + 1, stage1_bs):
            b_idx = perm[st : st + stage1_bs]
            q_b, p_b, c_list = [], [], []
            for idx_p in b_idx:
                t1, t2, comp_v = bienc_pairs[int(idx_p)]
                if rng.random() < 0.5:
                    q_b.append(t1)
                    p_b.append(t2)
                else:
                    q_b.append(t2)
                    p_b.append(t1)
                c_list.append(comp_v)
            c_b = torch.tensor(c_list, device=device, dtype=torch.long)

            step += 1
            if step <= warmup1:
                lr_now = stage1_lr * (step / warmup1)
            else:
                prog = (step - warmup1) / max(1, steps_s1 - warmup1)
                lr_now = stage1_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for pg in opt1.param_groups:
                pg["lr"] = lr_now

            opt1.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                q384, q768 = _fwd_mrl(q_b)
                p384, p768 = _fwd_mrl(p_b)
                same_comp = c_b.unsqueeze(1) == c_b.unsqueeze(0)
                eye = torch.eye(stage1_bs, device=device, dtype=torch.bool)
                fn_mask = same_comp & (~eye)
                labels = torch.arange(stage1_bs, device=device, dtype=torch.long)
                l384 = ((q384 @ p384.T) * scale).masked_fill(fn_mask, -1e4)
                l768 = ((q768 @ p768.T) * scale).masked_fill(fn_mask, -1e4)
                loss = 0.70 * 0.5 * (F.cross_entropy(l384, labels) + F.cross_entropy(l384.T, labels)) + 0.30 * 0.5 * (
                    F.cross_entropy(l768, labels) + F.cross_entropy(l768.T, labels)
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt1.step()
            ep_l += float(loss.item())
            ep_st += 1
        s1_losses.append(round(ep_l / max(1, ep_st), 4))
        print(f"[bienc:s1] Epoch {ep + 1}/{stage1_epochs} avg_loss={s1_losses[-1]:.4f} elapsed={time.perf_counter() - t0:.1f}s", flush=True)

    s1_s = round(time.perf_counter() - t0, 2)

    # Mine 4 SE + 1 unused-CSN hard negs per query endpoint (both t1 and t2)
    t_mine = time.perf_counter()
    u_texts: list[str] = []
    u_comps: list[int] = []
    text_to_uid: dict[str, int] = {}
    for t1, t2, comp_v in bienc_pairs:
        for txt in (t1, t2):
            if txt not in text_to_uid:
                text_to_uid[txt] = len(u_texts)
                u_texts.append(txt)
                u_comps.append(comp_v)
    n_se_u = len(u_texts)
    for idx_c, c_txt in enumerate(unused_csn_negs):
        if c_txt not in text_to_uid:
            text_to_uid[c_txt] = len(u_texts)
            u_texts.append(c_txt)
            u_comps.append(-(idx_c + 1))

    model.eval()
    model_fp16 = model.to(dtype=torch.float16 if device.type == "cuda" else torch.float32)
    u_embs, _ = _encode_mrl384_batch(model_fp16, tokenizer, u_texts, mrl_dim=mrl_dim, batch_size=1024, max_length=max_length, device=device)
    model = model.to(dtype=torch.float32)

    se_gpu = torch.from_numpy(u_embs[:n_se_u]).to(device=device, dtype=torch.float16 if device.type == "cuda" else torch.float32)
    csn_gpu = torch.from_numpy(u_embs[n_se_u:]).to(device=device, dtype=se_gpu.dtype) if len(u_texts) > n_se_u else None
    u_comps_np = np.asarray(u_comps, dtype=np.int32)

    def _mine(q_uids_arr: np.ndarray) -> np.ndarray:
        out_negs = np.empty((len(q_uids_arr), n_se_negs + n_csn_negs), dtype=np.int32)
        with torch.no_grad():
            for st in range(0, len(q_uids_arr), 512):
                en = min(len(q_uids_arr), st + 512)
                qb = se_gpu[q_uids_arr[st:en]]
                top_se_np = torch.topk(qb @ se_gpu.T, 24, dim=1).indices.cpu().numpy()
                top_csn_np = torch.topk(qb @ csn_gpu.T, 4, dim=1).indices.cpu().numpy() if csn_gpu is not None else None
                for loc, pi in enumerate(range(st, en)):
                    own_c = bienc_pairs[pi][2]
                    picks: list[int] = []
                    for uid in top_se_np[loc]:
                        u_i = int(uid)
                        if int(u_comps_np[u_i]) != own_c:
                            picks.append(u_i)
                            if len(picks) >= n_se_negs:
                                break
                    while len(picks) < n_se_negs:
                        ru = int(rng.integers(0, n_se_u))
                        if int(u_comps_np[ru]) != own_c:
                            picks.append(ru)
                    if top_csn_np is not None:
                        for csn_loc in top_csn_np[loc][:n_csn_negs]:
                            picks.append(n_se_u + int(csn_loc))
                    out_negs[pi] = picks[: n_se_negs + n_csn_negs]
        return out_negs

    t1_uids = np.asarray([text_to_uid[p[0]] for p in bienc_pairs], dtype=np.int32)
    t2_uids = np.asarray([text_to_uid[p[1]] for p in bienc_pairs], dtype=np.int32)
    fwd_negs = _mine(t1_uids)
    rev_negs = _mine(t2_uids)
    del se_gpu, csn_gpu, u_embs
    if device.type == "cuda":
        torch.cuda.empty_cache()
    mine_s = round(time.perf_counter() - t_mine, 2)
    print(f"[bienc:mine] Mined {n_se_negs} SE + {n_csn_negs} CSN negs ({n_pairs:,} x 2 dirs) in {mine_s:.1f}s", flush=True)

    return (
        model,
        tokenizer,
        {
            "u_texts": u_texts,
            "u_comps": u_comps_np,
            "t1_uids": t1_uids,
            "t2_uids": t2_uids,
            "fwd_negs": fwd_negs,
            "rev_negs": rev_negs,
        },
        {"stage1_losses": s1_losses, "stage1_s": s1_s, "mine_s": mine_s},
    )


def _score_teacher_text_pairs(teacher_model, teacher_tok, q_list: list[str], d_list: list[str], *, max_length: int = 80, bs: int = 256, device) -> np.ndarray:
    import torch

    teacher_model.eval()
    n = len(q_list)
    out = np.empty(n, dtype=np.float32)
    with torch.no_grad():
        for st in range(0, n, bs):
            en = min(n, st + bs)
            enc = teacher_tok(q_list[st:en], d_list[st:en], padding=True, truncation=True, max_length=max_length, return_tensors="pt")
            enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                sc = teacher_model(**enc).logits.squeeze(-1).float().cpu().numpy()
            out[st:en] = sc
    return out


def _train_bge_reranker_teacher_stage_a(
    teacher_name: str,
    mine_data: dict[str, Any],
    *,
    max_length: int = 80,
    epochs: int = 1,
    bs: int = 32,
    lr: float = 2.0e-5,
    seed: int = 42,
):
    """Train 278M BAAI/bge-reranker-base teacher on 52.8k x 6 groups and score ALL fwd & rev teacher logits."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    teacher_tok = AutoTokenizer.from_pretrained(teacher_name, use_fast=True)
    teacher_model = AutoModelForSequenceClassification.from_pretrained(teacher_name, num_labels=1).to(device=device, dtype=torch.float32)
    zeroshot_state = {k: v.detach().cpu().clone() for k, v in teacher_model.state_dict().items()}

    u_texts = mine_data["u_texts"]
    t1_uids, t2_uids = mine_data["t1_uids"], mine_data["t2_uids"]
    fwd_negs, rev_negs = mine_data["fwd_negs"], mine_data["rev_negs"]
    n_pairs = len(t1_uids)
    n_cands = 1 + fwd_negs.shape[1]

    steps = (n_pairs // bs) * epochs
    opt = torch.optim.AdamW(teacher_model.parameters(), lr=lr, weight_decay=0.01)
    warmup = max(1, int(0.1 * steps))
    step = 0
    losses: list[float] = []

    print(f"[teacher:{teacher_name}:sA] Training 278M teacher on {n_pairs:,} x {n_cands}-way groups ({epochs} ep, bs={bs})", flush=True)
    teacher_model.train()
    for ep in range(epochs):
        perm = rng.permutation(n_pairs)
        ep_l, ep_st = 0.0, 0
        for st in range(0, n_pairs - bs + 1, bs):
            b_idx = perm[st : st + bs]
            q_flat, d_flat = [], []
            for pi in b_idx:
                pi_i = int(pi)
                if rng.random() < 0.5:
                    q_u, pos_u, neg_u = int(t1_uids[pi_i]), int(t2_uids[pi_i]), fwd_negs[pi_i]
                else:
                    q_u, pos_u, neg_u = int(t2_uids[pi_i]), int(t1_uids[pi_i]), rev_negs[pi_i]
                qt = u_texts[q_u]
                q_flat.extend([qt] * n_cands)
                d_flat.append(u_texts[pos_u])
                for nu in neg_u:
                    d_flat.append(u_texts[int(nu)])

            step += 1
            if step <= warmup:
                lr_now = lr * (step / warmup)
            else:
                prog = (step - warmup) / max(1, steps - warmup)
                lr_now = lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            enc = teacher_tok(q_flat, d_flat, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
            enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = teacher_model(**enc).logits.view(bs, n_cands)
                loss = F.cross_entropy(logits, torch.zeros(bs, device=device, dtype=torch.long))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(teacher_model.parameters(), 1.0)
            opt.step()
            ep_l += float(loss.item())
            ep_st += 1
        losses.append(round(ep_l / max(1, ep_st), 4))
        print(f"[teacher:{teacher_name}:sA] Epoch {ep + 1}/{epochs} avg_loss={losses[-1]:.4f} elapsed={time.perf_counter() - t0:.1f}s", flush=True)

    train_s = round(time.perf_counter() - t0, 2)

    # Score ALL 52.8k x 2 x 6 groups with trained 278M teacher for soft KL distillation
    t_sc = time.perf_counter()
    teacher_model.eval()

    def _score_dir(q_arr: np.ndarray, pos_arr: np.ndarray, neg_mat: np.ndarray) -> np.ndarray:
        out_l = np.empty((n_pairs, n_cands), dtype=np.float16)
        chunk_g = 256
        for st in range(0, n_pairs, chunk_g):
            en = min(n_pairs, st + chunk_g)
            bn = en - st
            qf, df = [], []
            for pi in range(st, en):
                qt = u_texts[int(q_arr[pi])]
                qf.extend([qt] * n_cands)
                df.append(u_texts[int(pos_arr[pi])])
                for nu in neg_mat[pi]:
                    df.append(u_texts[int(nu)])
            sc = _score_teacher_text_pairs(teacher_model, teacher_tok, qf, df, max_length=max_length, bs=512, device=device)
            out_l[st:en] = sc.reshape(bn, n_cands).astype(np.float16)
        return out_l

    teacher_fwd = _score_dir(t1_uids, t2_uids, fwd_negs)
    teacher_rev = _score_dir(t2_uids, t1_uids, rev_negs)
    score_s = round(time.perf_counter() - t_sc, 2)
    print(f"[teacher:{teacher_name}:score] Scored {n_pairs * 2:,} x {n_cands}-way groups in {score_s:.1f}s", flush=True)

    return (
        teacher_model,
        teacher_tok,
        zeroshot_state,
        teacher_fwd,
        teacher_rev,
        {"teacher_name": teacher_name, "stage_a_losses": losses, "stage_a_s": train_s, "score_groups_s": score_s},
    )


def _distill_bienc_from_teacher(
    model,
    tokenizer,
    mine_data: dict[str, Any],
    teacher_fwd: np.ndarray,
    teacher_rev: np.ndarray,
    *,
    mrl_dim: int = 384,
    max_length: int = 48,
    epochs: int = 2,
    bs: int = 64,
    lr: float = 2.0e-5,
    temp_teacher: float = 1.5,
    kl_weight: float = 0.55,
    seed: int = 42,
) -> dict[str, Any]:
    """Distill 278M BGE-reranker soft distributions into full-12L BGE-base MRL-384 (KL + masked MNR)."""
    import torch
    import torch.nn.functional as F

    t0 = time.perf_counter()
    torch.manual_seed(seed + 17)
    rng = np.random.default_rng(seed + 17)
    device = next(model.parameters()).device

    u_texts, u_comps = mine_data["u_texts"], mine_data["u_comps"]
    t1_uids, t2_uids = mine_data["t1_uids"], mine_data["t2_uids"]
    fwd_negs, rev_negs = mine_data["fwd_negs"], mine_data["rev_negs"]
    n_pairs = len(t1_uids)
    n_cands = 1 + fwd_negs.shape[1]

    def _fwd_mrl(texts_b: list[str]):
        enc = tokenizer(texts_b, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
        cls_v = model(**enc).last_hidden_state[:, 0].float()
        return F.normalize(cls_v[:, :mrl_dim], p=2, dim=1), F.normalize(cls_v, p=2, dim=1)

    steps = (n_pairs // bs) * epochs
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    warmup = max(1, int(0.1 * steps))
    step = 0
    tot_losses, kl_losses, mnr_losses = [], [], []

    print(f"[bienc:distill] Distilling 278M BGE-reranker -> BGE-base MRL-{mrl_dim} ({epochs} ep, bs={bs})", flush=True)
    model.train()
    for ep in range(epochs):
        perm = rng.permutation(n_pairs)
        ep_t, ep_kl, ep_m, ep_st = 0.0, 0.0, 0.0, 0
        for st in range(0, n_pairs - bs + 1, bs):
            b_idx = perm[st : st + bs]
            q_b, d_b, cq_list, cd_list = [], [], [], []
            t_logits = np.empty((bs, n_cands), dtype=np.float32)
            for loc, pi in enumerate(b_idx):
                pi_i = int(pi)
                if rng.random() < 0.5:
                    q_u, pos_u, neg_u = int(t1_uids[pi_i]), int(t2_uids[pi_i]), fwd_negs[pi_i]
                    t_logits[loc] = teacher_fwd[pi_i]
                else:
                    q_u, pos_u, neg_u = int(t2_uids[pi_i]), int(t1_uids[pi_i]), rev_negs[pi_i]
                    t_logits[loc] = teacher_rev[pi_i]
                q_b.append(u_texts[q_u])
                cq_list.append(int(u_comps[q_u]))
                d_b.append(u_texts[pos_u])
                cd_list.append(int(u_comps[pos_u]))
                for nu in neg_u:
                    d_b.append(u_texts[int(nu)])
                    cd_list.append(int(u_comps[int(nu)]))

            step += 1
            if step <= warmup:
                lr_now = lr * (step / warmup)
            else:
                prog = (step - warmup) / max(1, steps - warmup)
                lr_now = lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            cq_t = torch.tensor(cq_list, device=device, dtype=torch.long)
            cd_t = torch.tensor(cd_list, device=device, dtype=torch.long)
            tl_t = torch.from_numpy(t_logits).to(device=device, dtype=torch.float32)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                q384, q768 = _fwd_mrl(q_b)
                d384, d768 = _fwd_mrl(d_b)
                l384, kl384, mnr384 = compute_ce_kl_mnr_loss(
                    q384, d384, tl_t, cq_t, cd_t, n_cands=n_cands, scale=20.0, temp_teacher=temp_teacher, kl_weight=kl_weight
                )
                l768, _, _ = compute_ce_kl_mnr_loss(
                    q768, d768, tl_t, cq_t, cd_t, n_cands=n_cands, scale=20.0, temp_teacher=temp_teacher, kl_weight=kl_weight
                )
                loss = 0.70 * l384 + 0.30 * l768
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_t += float(loss.item())
            ep_kl += float(kl384.item())
            ep_m += float(mnr384.item())
            ep_st += 1
        tot_losses.append(round(ep_t / max(1, ep_st), 4))
        kl_losses.append(round(ep_kl / max(1, ep_st), 4))
        mnr_losses.append(round(ep_m / max(1, ep_st), 4))
        print(f"[bienc:distill] Ep {ep + 1}/{epochs} tot={tot_losses[-1]:.4f} kl384={kl_losses[-1]:.4f} mnr384={mnr_losses[-1]:.4f}", flush=True)

    model.eval()
    return {
        "distill_tot_losses": tot_losses,
        "distill_kl384_losses": kl_losses,
        "distill_mnr384_losses": mnr_losses,
        "distill_s": round(time.perf_counter() - t0, 2),
    }


def _eval_bert_ce_val(model, val_pools, *, cls_id: int, sep_id: int, pad_id: int, seq_len: int, device) -> tuple[float, list[np.ndarray]]:
    import torch

    model.eval()
    positions = torch.arange(seq_len, device=device, dtype=torch.long)[None, :]
    ce_scores_list: list[np.ndarray] = []
    hits8 = 0
    with torch.no_grad():
        for q_toks, d_pool, _base_sc, pos_loc in val_pools:
            q_t = torch.from_numpy(q_toks).to(device=device, dtype=torch.int32)[None, :]
            d_t = torch.from_numpy(d_pool).to(device=device, dtype=torch.int32)
            ids_t, type_t, vis_t = pack_bert_pairs(q_t, d_t, positions, cls_id=cls_id, sep_id=sep_id, pad_id=pad_id)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                sc = model(input_ids=ids_t.long(), attention_mask=vis_t.long(), token_type_ids=type_t).logits.squeeze(-1).float().cpu().numpy()
            ce_scores_list.append(sc)
            if pos_loc >= 0 and pos_loc in np.argpartition(sc, -8)[-8:]:
                hits8 += 1
    return hits8 / float(max(1, len(val_pools))), ce_scores_list


def _select_val_w_ce(val_ce_scores: list[np.ndarray], val_pools) -> tuple[float, float, dict[str, float]]:
    val_base_scores = [vp[2] for vp in val_pools]
    val_pos_list = [vp[3] for vp in val_pools]
    best_w_ce, best_val_r8 = 1.0, -1.0
    grid = {}
    for w_ce in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0):
        h8 = 0
        for ce_s, base_s, pos_loc in zip(val_ce_scores, val_base_scores, val_pos_list):
            if pos_loc < 0:
                continue
            z_ce = (ce_s - ce_s.mean()) / (ce_s.std() + 1e-6)
            z_base = (base_s - base_s.mean()) / (base_s.std() + 1e-6)
            comb = w_ce * z_ce + (1.0 - w_ce) * z_base
            if pos_loc in np.argpartition(comb, -8)[-8:]:
                h8 += 1
        r8 = h8 / float(max(1, len(val_pools)))
        grid[str(w_ce)] = round(r8, 4)
        if r8 > best_val_r8:
            best_val_r8 = r8
            best_w_ce = w_ce
    return float(best_w_ce), float(best_val_r8), grid


def _calibrate_teacher_and_score_ood(
    teacher_model,
    teacher_tok,
    zeroshot_state,
    nat_train_text_pools: list[tuple[str, list[str], int]],
    val_text_pools: list[tuple[str, list[str], int]],
    *,
    max_length: int = 80,
    nat_epochs: int = 1,
    nat_bs: int = 16,
    nat_lr: float = 1.0e-5,
    seed: int = 42,
):
    """3-way val_500 guard (zeroshot vs Stage-A vs Stage-B) on 278M teacher + score OOD pools for BERT student distillation."""
    import torch
    import torch.nn.functional as F

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed + 41)
    device = next(teacher_model.parameters()).device

    def _eval_teacher_val() -> float:
        hits8 = 0
        for qt, docs, pos_loc in val_text_pools:
            if pos_loc < 0:
                continue
            sc = _score_teacher_text_pairs(teacher_model, teacher_tok, [qt] * len(docs), docs, max_length=max_length, bs=128, device=device)
            if pos_loc in np.argpartition(sc, -8)[-8:]:
                hits8 += 1
        return hits8 / float(max(1, len(val_text_pools)))

    sa_state = {k: v.detach().cpu().clone() for k, v in teacher_model.state_dict().items()}
    val_r8_sa = _eval_teacher_val()
    teacher_model.load_state_dict({k: v.to(device=device) for k, v in zeroshot_state.items()})
    val_r8_zs = _eval_teacher_val()
    # Start Stage B from better of zeroshot vs Stage A
    if val_r8_sa >= val_r8_zs:
        teacher_model.load_state_dict({k: v.to(device=device) for k, v in sa_state.items()})

    n_nat = len(nat_train_text_pools)
    n_list = 16
    opt = torch.optim.AdamW(teacher_model.parameters(), lr=nat_lr, weight_decay=0.01)
    sb_losses: list[float] = []
    for ep in range(nat_epochs):
        teacher_model.train()
        perm = rng.permutation(n_nat)
        ep_l, ep_st = 0.0, 0
        for st in range(0, n_nat, nat_bs):
            b_idx = perm[st : st + nat_bs]
            bn = len(b_idx)
            qf, df = [], []
            for ni in b_idx:
                qt, docs, pos_loc = nat_train_text_pools[int(ni)]
                neg_locs = [j for j in range(len(docs)) if j != pos_loc][: n_list - 1]
                chosen = [pos_loc] + neg_locs
                qf.extend([qt] * n_list)
                df.extend([docs[c] for c in chosen])
            enc = teacher_tok(qf, df, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
            enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = teacher_model(**enc).logits.view(bn, n_list)
                loss = F.cross_entropy(logits, torch.zeros(bn, device=device, dtype=torch.long))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(teacher_model.parameters(), 1.0)
            opt.step()
            ep_l += float(loss.item())
            ep_st += 1
        sb_losses.append(round(ep_l / max(1, ep_st), 4))

    val_r8_sb = _eval_teacher_val()
    best_stage, best_val = max(
        [("zeroshot", val_r8_zs), ("stage_a", val_r8_sa), ("stage_b", val_r8_sb)],
        key=lambda kv: kv[1],
    )
    if best_stage == "zeroshot":
        teacher_model.load_state_dict({k: v.to(device=device) for k, v in zeroshot_state.items()})
    elif best_stage == "stage_a":
        teacher_model.load_state_dict({k: v.to(device=device) for k, v in sa_state.items()})
    del sa_state, zeroshot_state
    teacher_model.eval()

    # Score top-16 (pos + 15 hardest natural negs) of each OOD natural train pool for student distillation
    ood_teacher_logits = np.empty((n_nat, n_list), dtype=np.float16)
    ood_chosen_indices = np.empty((n_nat, n_list), dtype=np.int32)
    for ni in range(n_nat):
        qt, docs, pos_loc = nat_train_text_pools[ni]
        neg_locs = [j for j in range(len(docs)) if j != pos_loc][: n_list - 1]
        chosen = [pos_loc] + neg_locs
        ood_chosen_indices[ni] = chosen
        sc = _score_teacher_text_pairs(teacher_model, teacher_tok, [qt] * n_list, [docs[c] for c in chosen], max_length=max_length, bs=64, device=device)
        ood_teacher_logits[ni] = sc.astype(np.float16)

    stats = {
        "val_r8_zeroshot_m128": round(val_r8_zs, 5),
        "val_r8_after_stage_a_m128": round(val_r8_sa, 5),
        "val_r8_after_stage_b_m128": round(val_r8_sb, 5),
        "selected_stage": best_stage,
        "val_best_r8_m128": round(best_val, 5),
        "stage_b_losses": sb_losses,
        "calibrate_and_ood_score_s": round(time.perf_counter() - t0, 2),
    }
    print(f"[teacher:bge-reranker:sB] Done: {json.dumps(stats)}", flush=True)
    return teacher_model, ood_teacher_logits, ood_chosen_indices, stats


def _train_distilled_bge_bert_ce(
    base_model_name: str,
    keep_layers: tuple[int, ...] | None,
    ce_tok,
    mine_data: dict[str, Any],
    q_cache_u: np.ndarray,
    d_cache_u: np.ndarray,
    teacher_fwd: np.ndarray,
    teacher_rev: np.ndarray,
    nat_train_pools,
    ood_teacher_logits: np.ndarray,
    ood_chosen_indices: np.ndarray,
    val_pools,
    *,
    tag: str,
    seq_len: int = 64,
    query_width: int = 24,
    domain_epochs: int = 2,
    domain_bs: int = 64,
    domain_lr: float = 3.5e-5,
    nat_epochs: int = 2,
    nat_bs: int = 32,
    nat_lr: float = 1.5e-5,
    temp_teacher: float = 1.5,
    kl_weight: float = 0.65,
    seed: int = 42,
):
    """Train d=768 BERT Cross-Encoder (4L or 12L initialized from bge-base) distilled from 278M BGE-reranker."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForSequenceClassification

    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cls_id = int(ce_tok.cls_token_id if ce_tok.cls_token_id is not None else 101)
    sep_id = int(ce_tok.sep_token_id if ce_tok.sep_token_id is not None else 102)
    pad_id = int(ce_tok.pad_token_id if ce_tok.pad_token_id is not None else 0)
    doc_width = seq_len - 3
    positions = torch.arange(seq_len, device=device, dtype=torch.long)[None, :]

    model = AutoModelForSequenceClassification.from_pretrained(base_model_name, num_labels=1)
    if keep_layers is not None:
        model = slice_bert_classifier_layers(model, keep_layers)
    model = model.to(device=device, dtype=torch.float32)

    t1_uids, t2_uids = mine_data["t1_uids"], mine_data["t2_uids"]
    fwd_negs, rev_negs = mine_data["fwd_negs"], mine_data["rev_negs"]
    n_pairs = len(t1_uids)
    n_cands = 1 + fwd_negs.shape[1]

    steps_a = (n_pairs // domain_bs) * domain_epochs
    opt_a = torch.optim.AdamW(model.parameters(), lr=domain_lr, weight_decay=0.01)
    warmup_a = max(1, int(0.1 * steps_a))
    step_a = 0
    sa_losses: list[float] = []

    print(f"[{tag}:sA] Distilling 278M teacher -> {tag} ({model.config.num_hidden_layers}L d=768 BERT, {domain_epochs} ep)", flush=True)
    model.train()
    for ep in range(domain_epochs):
        perm = rng.permutation(n_pairs)
        ep_l, ep_st = 0.0, 0
        for st in range(0, n_pairs - domain_bs + 1, domain_bs):
            b_idx = perm[st : st + domain_bs]
            q_r = np.empty((domain_bs * n_cands, query_width), dtype=np.int32)
            d_r = np.empty((domain_bs * n_cands, doc_width), dtype=np.int32)
            t_log = np.empty((domain_bs, n_cands), dtype=np.float32)
            for loc, pi in enumerate(b_idx):
                pi_i = int(pi)
                if rng.random() < 0.5:
                    q_u, pos_u, neg_u = int(t1_uids[pi_i]), int(t2_uids[pi_i]), fwd_negs[pi_i]
                    t_log[loc] = teacher_fwd[pi_i]
                else:
                    q_u, pos_u, neg_u = int(t2_uids[pi_i]), int(t1_uids[pi_i]), rev_negs[pi_i]
                    t_log[loc] = teacher_rev[pi_i]
                lo, hi = loc * n_cands, (loc + 1) * n_cands
                q_r[lo:hi] = q_cache_u[q_u]
                d_r[lo] = d_cache_u[pos_u]
                d_r[lo + 1 : hi] = d_cache_u[neg_u]

            step_a += 1
            if step_a <= warmup_a:
                lr_now = domain_lr * (step_a / warmup_a)
            else:
                prog = (step_a - warmup_a) / max(1, steps_a - warmup_a)
                lr_now = domain_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for pg in opt_a.param_groups:
                pg["lr"] = lr_now

            q_t = torch.from_numpy(q_r).to(device=device, dtype=torch.int32)
            d_t = torch.from_numpy(d_r).to(device=device, dtype=torch.int32)
            tl_t = torch.from_numpy(t_log).to(device=device, dtype=torch.float32)
            ids_t, type_t, vis_t = pack_bert_pairs(q_t, d_t, positions, cls_id=cls_id, sep_id=sep_id, pad_id=pad_id)

            opt_a.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model(input_ids=ids_t.long(), attention_mask=vis_t.long(), token_type_ids=type_t).logits.view(domain_bs, n_cands)
                p_t = F.softmax(tl_t / temp_teacher, dim=-1)
                kl_l = F.kl_div(F.log_softmax(logits.float() / temp_teacher, dim=-1), p_t, reduction="batchmean") * (temp_teacher ** 2)
                ce_l = F.cross_entropy(logits, torch.zeros(domain_bs, device=device, dtype=torch.long))
                loss = kl_weight * kl_l + (1.0 - kl_weight) * ce_l
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_a.step()
            ep_l += float(loss.item())
            ep_st += 1
        sa_losses.append(round(ep_l / max(1, ep_st), 4))
        print(f"[{tag}:sA] Ep {ep + 1}/{domain_epochs} avg_loss={sa_losses[-1]:.4f} elapsed={time.perf_counter() - t0:.1f}s", flush=True)

    sa_s = round(time.perf_counter() - t0, 2)
    val_r8_sa, _ = _eval_bert_ce_val(model, val_pools, cls_id=cls_id, sep_id=sep_id, pad_id=pad_id, seq_len=seq_len, device=device)
    state_sa = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Stage B: OOD natural-pool KL+CE distillation
    t_b = time.perf_counter()
    n_nat = len(nat_train_pools)
    n_list = ood_teacher_logits.shape[1]
    opt_b = torch.optim.AdamW(model.parameters(), lr=nat_lr, weight_decay=0.01)
    sb_losses: list[float] = []
    for ep in range(nat_epochs):
        model.train()
        perm = rng.permutation(n_nat)
        ep_l, ep_st = 0.0, 0
        for st in range(0, n_nat, nat_bs):
            b_idx = perm[st : st + nat_bs]
            bn = len(b_idx)
            q_r = np.empty((bn * n_list, query_width), dtype=np.int32)
            d_r = np.empty((bn * n_list, doc_width), dtype=np.int32)
            t_log = np.empty((bn, n_list), dtype=np.float32)
            for loc, ni in enumerate(b_idx):
                ni_i = int(ni)
                qi_s, di_pool, _ = nat_train_pools[ni_i]
                chosen = ood_chosen_indices[ni_i]
                lo, hi = loc * n_list, (loc + 1) * n_list
                q_r[lo:hi] = qi_s
                d_r[lo:hi] = di_pool[chosen]
                t_log[loc] = ood_teacher_logits[ni_i]
            q_t = torch.from_numpy(q_r).to(device=device, dtype=torch.int32)
            d_t = torch.from_numpy(d_r).to(device=device, dtype=torch.int32)
            tl_t = torch.from_numpy(t_log).to(device=device, dtype=torch.float32)
            ids_t, type_t, vis_t = pack_bert_pairs(q_t, d_t, positions, cls_id=cls_id, sep_id=sep_id, pad_id=pad_id)
            opt_b.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model(input_ids=ids_t.long(), attention_mask=vis_t.long(), token_type_ids=type_t).logits.view(bn, n_list)
                p_t = F.softmax(tl_t / temp_teacher, dim=-1)
                kl_l = F.kl_div(F.log_softmax(logits.float() / temp_teacher, dim=-1), p_t, reduction="batchmean") * (temp_teacher ** 2)
                ce_l = F.cross_entropy(logits, torch.zeros(bn, device=device, dtype=torch.long))
                loss = kl_weight * kl_l + (1.0 - kl_weight) * ce_l
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_b.step()
            ep_l += float(loss.item())
            ep_st += 1
        sb_losses.append(round(ep_l / max(1, ep_st), 4))

    val_r8_sb, _ = _eval_bert_ce_val(model, val_pools, cls_id=cls_id, sep_id=sep_id, pad_id=pad_id, seq_len=seq_len, device=device)
    selected_stage = "stage_b"
    if val_r8_sa > val_r8_sb:
        model.load_state_dict({k: v.to(device=device) for k, v in state_sa.items()})
        selected_stage = "stage_a"
    del state_sa
    model.eval()
    model = model.to(dtype=torch.float16 if device.type == "cuda" else torch.float32)

    _, val_ce_scores = _eval_bert_ce_val(model, val_pools, cls_id=cls_id, sep_id=sep_id, pad_id=pad_id, seq_len=seq_len, device=device)
    w_ce, val_best_r8, val_w_grid = _select_val_w_ce(val_ce_scores, val_pools)

    stats = {
        "tag": tag,
        "layers": int(model.config.num_hidden_layers),
        "hidden_size": int(model.config.hidden_size),
        "val_r8_after_stage_a": round(val_r8_sa, 5),
        "val_r8_after_stage_b": round(val_r8_sb, 5),
        "selected_stage": selected_stage,
        "stage_a_losses": sa_losses,
        "stage_a_s": sa_s,
        "stage_b_losses": sb_losses,
        "stage_b_s": round(time.perf_counter() - t_b, 2),
        "val_w_ce_grid": val_w_grid,
        "selected_w_ce": w_ce,
        "val_best_r8": round(val_best_r8, 5),
        "total_train_s": round(time.perf_counter() - t0, 2),
    }
    print(f"[{tag}] Done: {json.dumps(stats)}", flush=True)
    return model, w_ce, stats


def run_benchmark() -> dict[str, Any]:
    t_total = time.perf_counter()
    versions = _ensure_dependencies()

    import torch
    from transformers import AutoModel, AutoTokenizer, BertConfig, BertForSequenceClassification

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    git_sha = _get_git_sha()
    hw = {
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "cpu_count": os.cpu_count(),
        "git_sha": git_sha,
        "versions": versions,
    }
    print(f"[hw] {json.dumps(hw)}", flush=True)

    orx.plan(
        [
            {"phase": "guardrails_and_12l_preflight", "of": 2, "unit": "suites"},
            {"phase": "corpus_bm25_and_ce_cache", "of": 3, "unit": "steps"},
            {"phase": "frozen_bge_base_control", "of": 1, "unit": "arm"},
            {"phase": "stage1_teacher278m_and_bienc_distill", "of": 4, "unit": "steps"},
            {"phase": "teacher_ceiling_and_bge_ce_distill", "of": 3, "unit": "models"},
            {"phase": "eval_1m_union_bge_ce_and_cascade", "of": 7, "unit": "arms"},
        ]
    )

    # Phase 1: 53/53 guards + fail-fast 12L d=768 TinyBertCrossEncoder CUDA-graph preflight
    run = orx.progress(total=2, unit="suites", phase="guardrails_and_12l_preflight", interval=0.0)
    guard_summary = _run_guardrail_suites(ROOT, run)
    preflight_info = _preflight_cuda_graphs(device, require_cuda=True)

    with torch.inference_mode(False), torch.no_grad():
        _pf_cfg = BertConfig(
            vocab_size=64, hidden_size=64, num_attention_heads=4, intermediate_size=128,
            num_hidden_layers=12, num_labels=1,
        )
        _pf_ref = BertForSequenceClassification(_pf_cfg).eval().to(device=device, dtype=torch.float16)
        _pf_tiny = TinyBertCrossEncoder(_pf_ref).eval().to(device=device, dtype=torch.float16)
        _pf_docs = torch.randint(3, 60, (256, 61), device=device, dtype=torch.int32)
        _pf_sl = ShortlistCrossEncoder(_pf_tiny, _pf_docs, cls_id=1, sep_id=2, pad_id=0, batch_size=128, seq_len=64, query_width=24, k=24)
        _pf_cap = _pf_sl.capture()
        _pf_q = torch.tensor([5, 6, 7] + [-1] * 21, device=device, dtype=torch.int32)
        _pf_c = torch.arange(128, device=device, dtype=torch.int64)
        _pf_g = _pf_cap(_pf_q, _pf_c)
        _pf_e = _pf_sl(_pf_q, _pf_c)
        _pf_diff = float((_pf_g.scores - _pf_e.scores).abs().max().item())
        assert _pf_diff < 1e-2, f"12L M=128 TinyBert CE preflight mismatch: {_pf_diff}"
        preflight_info["tiny_ce_12l_m128_cg_preflight_max_diff"] = round(_pf_diff, 6)
        del _pf_ref, _pf_tiny, _pf_docs, _pf_sl, _pf_cap, _pf_q, _pf_c, _pf_g, _pf_e
        torch.cuda.empty_cache()
    print(f"[preflight] {json.dumps(preflight_info)}", flush=True)

    # Phase 2: Canonical seed=42 1M corpus + unused CSN negs + GPU BM25 + 1M BGE token cache
    run.phase("corpus_bm25_and_ce_cache", total=3, unit="steps")
    n_seeds, q_per_seed = 5, 200
    corpus = _build_component_disjoint_1m_se_csn(
        target_n=1_000_000, n_seeds=n_seeds, q_per_seed=q_per_seed,
        n_val=500, n_rerank_train=2500, n_bienc_comps=35_000, max_bienc_pairs=65_000, seed=42,
    )
    corpus_texts = corpus["corpus_texts"]
    corpus_is_csn = corpus["corpus_is_csn"]
    test_q, test_targets = corpus["test_q_texts"], corpus["test_targets"]
    val_q, val_targets = corpus["val_q_texts"], corpus["val_targets"]
    rerank_q, rerank_targets = corpus["rerank_q_texts"], corpus["rerank_targets"]
    bienc_pairs = corpus["bienc_pairs"]

    corpus_norm_set = {_norm_text(x) for x in corpus_texts}
    bienc_norm_set = {_norm_text(t1) for t1, _, _ in bienc_pairs} | {_norm_text(t2) for _, t2, _ in bienc_pairs}
    query_norm_set = {_norm_text(x) for x in test_q + val_q + rerank_q}
    bienc_eval_overlap = len(bienc_norm_set & corpus_norm_set)
    query_eval_overlap = len(query_norm_set & corpus_norm_set)
    assert bienc_eval_overlap == 0 and query_eval_overlap == 0

    unused_csn_negs, zero_csn_overlap = _collect_unused_csn_negatives(
        corpus_texts, bienc_pairs, test_q, val_q, rerank_q, max_unused=50_000
    )
    corpus_hashes = {
        "ordered_corpus_sha256": _ordered_texts_sha256(corpus_texts),
        "ordered_test_q_sha256": _ordered_texts_sha256(test_q),
        "ordered_test_targets_sha256": _ordered_ints_sha256(test_targets),
    }
    assert corpus_hashes["ordered_corpus_sha256"] == CANONICAL_CORPUS_SHA, f"Corpus drift: {corpus_hashes}"
    lex_slice_ids = _compute_lex_slice_ids(test_q, corpus_texts, test_targets)
    print(f"[corpus_hashes] {json.dumps(corpus_hashes)}", flush=True)
    run.step(1, corpus_build_s=corpus["build_s"], unused_csn_negs=len(unused_csn_negs))

    bm25 = FastGPUBM25(k1=1.5, b=0.75).fit(corpus_texts, device=device)
    run.step(2, bm25_build_s=bm25.build_s, bm25_nnz=bm25.nnz)

    base_name = "BAAI/bge-base-en-v1.5"
    teacher_name = "BAAI/bge-reranker-base"
    ce_seq_len, ce_query_width, ce_doc_width = 64, 24, 61
    t_tok = time.perf_counter()
    ce_tok = AutoTokenizer.from_pretrained(base_name, use_fast=True)
    doc_cache_np = encode_token_cache(ce_tok, corpus_texts, width=ce_doc_width)
    doc_cache_gpu = torch.from_numpy(doc_cache_np).to(device=device, dtype=torch.int32)
    ce_pretok_s = round(time.perf_counter() - t_tok, 2)
    print(f"[ce_pretok] 1M corpus gapless BGE cache ({ce_doc_width} tok) in {ce_pretok_s:.1f}s ({doc_cache_gpu.nbytes / 1e6:.1f} MB)", flush=True)
    run.step(3, ce_pretok_1m_s=ce_pretok_s)

    # Phase 3: Paired Frozen BGE-base-en-v1.5 (384d) Control
    run.phase("frozen_bge_base_control", total=1, unit="arm")
    fr_mod = AutoModel.from_pretrained(base_name).eval().to(device=device, dtype=torch.float16)
    fr_c384, _ = _encode_mrl384_batch(fr_mod, ce_tok, corpus_texts, mrl_dim=384, batch_size=1024, max_length=48, device=device)
    fr_q384, _ = _encode_mrl384_batch(fr_mod, ce_tok, test_q, mrl_dim=384, batch_size=256, max_length=48, device=device)
    del fr_mod
    torch.cuda.empty_cache()

    fr_mat_gpu = torch.from_numpy(fr_c384).to(device=device, dtype=torch.float16)

    def _arm_ctrl(_qi: int, _qt: str, qv: np.ndarray) -> tuple[list[int], list[int]]:
        with torch.no_grad():
            qg = torch.from_numpy(qv).to(device=device, dtype=torch.float16)
            _, idx = torch.topk(fr_mat_gpu @ qg, 128)
            ids = idx.cpu().tolist()
            return ids[:8], ids

    res_ctrl = _eval_arm(_arm_ctrl, test_q, fr_q384, test_targets, n_seeds, q_per_seed, sync_cuda=True)
    del fr_mat_gpu, fr_c384, fr_q384
    torch.cuda.empty_cache()
    run.step(1, ctrl_bge_base_r8=res_ctrl["recall_at_8"]["mean"], ctrl_bge_base_pool128=res_ctrl["pool_recall"]["mean"])

    # Phase 4: Stage-1 BGE-base -> 278M BGE-reranker-base Stage-A + Scoring -> Bi-Encoder KL+MNR Distillation -> 1M Encode
    run.phase("stage1_teacher278m_and_bienc_distill", total=4, unit="steps")
    bienc_model, bienc_tok, mine_data, s1_stats = _train_bienc_stage1_and_mine(
        bienc_pairs, unused_csn_negs, model_name=base_name, mrl_dim=384, max_length=48,
        stage1_epochs=2, stage1_bs=256, stage1_lr=3.5e-5, n_se_negs=4, n_csn_negs=1, seed=42,
    )
    run.step(1, bienc_s1_s=s1_stats["stage1_s"], mine_s=s1_stats["mine_s"])

    teacher_model, teacher_tok, zeroshot_state, teacher_fwd, teacher_rev, teacher_sa_stats = _train_bge_reranker_teacher_stage_a(
        teacher_name, mine_data, max_length=80, epochs=1, bs=32, lr=2.0e-5, seed=42,
    )
    run.step(2, teacher_sa_s=teacher_sa_stats["stage_a_s"], teacher_score_s=teacher_sa_stats["score_groups_s"])

    distill_stats = _distill_bienc_from_teacher(
        bienc_model, bienc_tok, mine_data, teacher_fwd, teacher_rev,
        mrl_dim=384, max_length=48, epochs=2, bs=64, lr=2.0e-5, temp_teacher=1.5, kl_weight=0.55, seed=42,
    )
    run.step(3, bienc_distill_s=distill_stats["distill_s"])

    bienc_model = bienc_model.eval().to(dtype=torch.float16 if device.type == "cuda" else torch.float32)
    c_emb384, enc_1m_s = _encode_mrl384_batch(bienc_model, bienc_tok, corpus_texts, mrl_dim=384, batch_size=1024, max_length=48, device=device)
    tq_emb384, _ = _encode_mrl384_batch(bienc_model, bienc_tok, test_q, mrl_dim=384, batch_size=256, max_length=48, device=device)
    vq_emb384, _ = _encode_mrl384_batch(bienc_model, bienc_tok, val_q, mrl_dim=384, batch_size=256, max_length=48, device=device)
    rq_emb384, _ = _encode_mrl384_batch(bienc_model, bienc_tok, rerank_q, mrl_dim=384, batch_size=256, max_length=48, device=device)

    cg_bienc = CudaGraphMRL384Encoder(bienc_model, bienc_tok, mrl_dim=384, max_length=48)
    bienc_bench = cg_bienc.benchmark_vs_eager(test_q[:80])
    print(f"[encode_bench:distilled-bge-base-12l] {json.dumps(bienc_bench)}", flush=True)
    run.step(4, enc_1m_s=enc_1m_s, bge_base_12l_cg_p95_ms=bienc_bench["cudagraph_batch1_p95_ms"])

    mat_384_gpu = torch.from_numpy(c_emb384).to(device=device, dtype=torch.float16)
    del c_emb384

    # Tune Union Pool (dense_k, bm25_k) strictly on val_500 with explicit zero_lex_overlap non-regression guard!
    vq_gpu = torch.from_numpy(vq_emb384).to(device=device, dtype=torch.float16)
    val_lex_slices = _compute_lex_slice_ids(val_q, corpus_texts, val_targets)
    n_val_zlex = sum(1 for c in val_lex_slices if c == "0")
    union_cfgs = [(128, 0), (112, 16), (96, 32), (80, 48), (64, 64)]
    val_u_p128 = {c: 0 for c in union_cfgs}
    val_u_p64 = {c: 0 for c in union_cfgs}
    val_u_zlex_p128 = {c: 0 for c in union_cfgs}
    with torch.no_grad():
        for vi in range(len(val_q)):
            d_sc = (mat_384_gpu @ vq_gpu[vi]).float()
            b_sc = bm25.score_query_into_buf(val_q[vi])
            tgt = int(val_targets[vi])
            is_zlex = val_lex_slices[vi] == "0"
            for dk, bk in union_cfgs:
                ids = build_union_pool_gpu(d_sc, b_sc, dense_k=dk, bm25_k=bk, pool_m=128).cpu().tolist()
                if tgt in ids:
                    val_u_p128[(dk, bk)] += 1
                    if is_zlex:
                        val_u_zlex_p128[(dk, bk)] += 1
                dk64, bk64 = scale_union_split(dk, bk, 64)
                ids64 = build_union_pool_gpu(d_sc, b_sc, dense_k=dk64, bm25_k=bk64, pool_m=64).cpu().tolist()
                if tgt in ids64:
                    val_u_p64[(dk, bk)] += 1
    dense_zlex_floor = val_u_zlex_p128[(128, 0)]
    safe_cfgs = [c for c in union_cfgs if val_u_zlex_p128[c] >= dense_zlex_floor]
    best_dk, best_bk = max(safe_cfgs or union_cfgs, key=lambda c: (val_u_p128[c], val_u_p64[c], c[0]))
    val_union_summary = {
        "val_zero_lex_count": n_val_zlex,
        "grid_val_pool128": {f"d{dk}_b{bk}": round(val_u_p128[(dk, bk)] / float(len(val_q)), 4) for dk, bk in union_cfgs},
        "grid_val_pool64": {f"d{dk}_b{bk}": round(val_u_p64[(dk, bk)] / float(len(val_q)), 4) for dk, bk in union_cfgs},
        "grid_val_zero_lex_pool128": {f"d{dk}_b{bk}": round(val_u_zlex_p128[(dk, bk)] / float(max(1, n_val_zlex)), 4) for dk, bk in union_cfgs},
        "zero_lex_non_regression_floor": dense_zlex_floor,
        "selected_dense_k": best_dk,
        "selected_bm25_k": best_bk,
        "scaled_m64_split": list(scale_union_split(best_dk, best_bk, 64)),
        "scaled_m32_split": list(scale_union_split(best_dk, best_bk, 32)),
    }
    print(f"[val_union_pool] {json.dumps(val_union_summary)}", flush=True)

    # Phase 5: Build OOD natural top-128 union pools -> Calibrate 278M teacher + Ceiling -> Distill 4L & 12L d=768 BERT CEs
    run.phase("teacher_ceiling_and_bge_ce_distill", total=3, unit="models")
    test_target_set = set(int(x) for x in test_targets.tolist())
    masked_idx = torch.tensor(sorted(test_target_set | set(int(x) for x in val_targets.tolist())), device=device, dtype=torch.long)

    rq_cache = encode_token_cache(ce_tok, rerank_q, width=ce_query_width)
    vq_cache = encode_token_cache(ce_tok, val_q, width=ce_query_width)
    rq_gpu = torch.from_numpy(rq_emb384).to(device=device, dtype=torch.float16)

    nat_train_pools = []
    nat_train_text_pools = []
    neg_overlap_count = 0
    forced_outliers_count = 0
    skipped_natural_misses = 0
    with torch.no_grad():
        for ri in range(len(rerank_q)):
            d_sc = (mat_384_gpu @ rq_gpu[ri]).float()
            b_sc = bm25.score_query_into_buf(rerank_q[ri])
            d_sc[masked_idx] = -1e9
            b_sc[masked_idx] = 0.0
            cand_ids = build_union_pool_gpu(d_sc, b_sc, dense_k=best_dk, bm25_k=best_bk, pool_m=128).cpu().tolist()
            tgt = int(rerank_targets[ri])
            if tgt not in cand_ids:
                skipped_natural_misses += 1
                continue
            for c_doc in cand_ids:
                if c_doc in test_target_set:
                    neg_overlap_count += 1
            pos_loc = cand_ids.index(tgt)
            nat_train_pools.append((rq_cache[ri], doc_cache_np[cand_ids], pos_loc))
            nat_train_text_pools.append((rerank_q[ri], [corpus_texts[c] for c in cand_ids], pos_loc))
    assert neg_overlap_count == 0 and forced_outliers_count == 0

    dk64_sel, bk64_sel = scale_union_split(best_dk, best_bk, 64)
    val_pools_64, val_pools_128, val_text_pools_128 = [], [], []
    with torch.no_grad():
        for vi in range(len(val_q)):
            d_sc = (mat_384_gpu @ vq_gpu[vi]).float()
            b_sc = bm25.score_query_into_buf(val_q[vi])
            idx128 = build_union_pool_gpu(d_sc, b_sc, dense_k=best_dk, bm25_k=best_bk, pool_m=128)
            idx64 = build_union_pool_gpu(d_sc, b_sc, dense_k=dk64_sel, bm25_k=bk64_sel, pool_m=64)
            cand_ids = idx128.cpu().tolist()
            cand64 = idx64.cpu().tolist()
            base_sc = d_sc[idx128].float().cpu().numpy()
            base_sc64 = d_sc[idx64].float().cpu().numpy()
            tgt = int(val_targets[vi])
            p64 = cand64.index(tgt) if tgt in cand64 else -1
            p128 = cand_ids.index(tgt) if tgt in cand_ids else -1
            val_pools_64.append((vq_cache[vi], doc_cache_np[cand64], base_sc64, p64))
            val_pools_128.append((vq_cache[vi], doc_cache_np[cand_ids], base_sc, p128))
            val_text_pools_128.append((val_q[vi], [corpus_texts[c] for c in cand_ids], p128))
    del rq_gpu, vq_gpu

    teacher_model, ood_teacher_logits, ood_chosen_indices, teacher_sb_stats = _calibrate_teacher_and_score_ood(
        teacher_model, teacher_tok, zeroshot_state, nat_train_text_pools, val_text_pools_128,
        max_length=80, nat_epochs=1, nat_bs=16, nat_lr=1.0e-5, seed=42,
    )
    del nat_train_text_pools, val_text_pools_128

    # Evaluate 278M BGE-reranker-base empirical ceiling on test_1000 M=128 Union Pool!
    def _arm_teacher_ceiling(_qi: int, qt: str, qv: np.ndarray) -> tuple[list[int], list[int]]:
        with torch.no_grad():
            qg = torch.from_numpy(qv).to(device=device, dtype=torch.float16)
            idx128 = build_union_pool_gpu((mat_384_gpu @ qg).float(), bm25.score_query_into_buf(qt), dense_k=best_dk, bm25_k=best_bk, pool_m=128)
            cands = idx128.cpu().tolist()
            sc = _score_teacher_text_pairs(teacher_model, teacher_tok, [qt] * len(cands), [corpus_texts[c] for c in cands], max_length=80, bs=128, device=device)
            top8_loc = np.argsort(-sc)[:8].tolist()
            return [cands[j] for j in top8_loc], cands

    res_teacher_ceil = _eval_arm(_arm_teacher_ceiling, test_q, tq_emb384, test_targets, n_seeds, q_per_seed, sync_cuda=True)
    print(
        f"[ceiling:bge-reranker-base-278m-m128] R@1={res_teacher_ceil['recall_at_1']['mean']:.4f} "
        f"R@8={res_teacher_ceil['recall_at_8']['mean']:.4f} pool@128={res_teacher_ceil['pool_recall']['mean']:.4f} p95={res_teacher_ceil['p95_ms']:.2f}ms",
        flush=True,
    )
    del teacher_model, teacher_tok
    torch.cuda.empty_cache()
    run.step(1, teacher_ceil_r8=res_teacher_ceil["recall_at_8"]["mean"], teacher_ceil_pool128=res_teacher_ceil["pool_recall"]["mean"])

    # Pre-tokenize unique bienc texts for BERT student distillation
    q_cache_u = encode_token_cache(ce_tok, mine_data["u_texts"], width=ce_query_width)
    d_cache_u = encode_token_cache(ce_tok, mine_data["u_texts"], width=ce_doc_width)

    # Student 1: 4L d=768 BERT Cross-Encoder (initialized from bge-base layers {0,4,8,11})
    bge_ce_4l, w_ce_4l, ce4l_stats = _train_distilled_bge_bert_ce(
        base_name, (0, 4, 8, 11), ce_tok, mine_data, q_cache_u, d_cache_u, teacher_fwd, teacher_rev,
        nat_train_pools, ood_teacher_logits, ood_chosen_indices, val_pools_128,
        tag="bge_ce_4l_768", seq_len=ce_seq_len, query_width=ce_query_width,
        domain_epochs=2, domain_bs=64, domain_lr=4.0e-5, nat_epochs=2, nat_bs=32, nat_lr=1.5e-5, seed=42,
    )
    run.step(2, ce4l_val_r8=ce4l_stats["val_best_r8"])

    # Student 2: Full 12L d=768 BERT Cross-Encoder (initialized from full bge-base)
    bge_ce_12l, w_ce_12l, ce12l_stats = _train_distilled_bge_bert_ce(
        base_name, None, ce_tok, mine_data, q_cache_u, d_cache_u, teacher_fwd, teacher_rev,
        nat_train_pools, ood_teacher_logits, ood_chosen_indices, val_pools_64,
        tag="bge_ce_12l_768", seq_len=ce_seq_len, query_width=ce_query_width,
        domain_epochs=2, domain_bs=64, domain_lr=3.0e-5, nat_epochs=2, nat_bs=32, nat_lr=1.2e-5, seed=43,
    )
    run.step(3, ce12l_val_r8=ce12l_stats["val_best_r8"])
    del nat_train_pools, val_pools_64, val_pools_128, doc_cache_np, q_cache_u, d_cache_u, teacher_fwd, teacher_rev, ood_teacher_logits, ood_chosen_indices, mine_data
    torch.cuda.empty_cache()

    # Build @boop TinyBertCrossEncoder CUDA graphs for 4L-768 (M=64, M=128 k=24) & 12L-768 (M=24, M=32, M=64)
    cg_ce_4l_m64 = CudaGraphShortlistCE(bge_ce_4l, ce_tok, doc_cache_gpu, pool_m=64, seq_len=ce_seq_len, query_width=ce_query_width, k=8)
    cg_ce_4l_m128 = CudaGraphShortlistCE(bge_ce_4l, ce_tok, doc_cache_gpu, pool_m=128, seq_len=ce_seq_len, query_width=ce_query_width, k=24)
    cg_ce_12l_m24 = CudaGraphShortlistCE(bge_ce_12l, ce_tok, doc_cache_gpu, pool_m=24, seq_len=ce_seq_len, query_width=ce_query_width, k=8)
    cg_ce_12l_m32 = CudaGraphShortlistCE(bge_ce_12l, ce_tok, doc_cache_gpu, pool_m=32, seq_len=ce_seq_len, query_width=ce_query_width, k=8)
    cg_ce_12l_m64 = CudaGraphShortlistCE(bge_ce_12l, ce_tok, doc_cache_gpu, pool_m=64, seq_len=ce_seq_len, query_width=ce_query_width, k=8)

    sc24, sc32, sc64, sc128 = [], [], [], []
    with torch.no_grad():
        for qi in range(80):
            qg = torch.from_numpy(tq_emb384[qi]).to(device=device, dtype=torch.float16)
            idx128 = build_union_pool_gpu((mat_384_gpu @ qg).float(), bm25.score_query_into_buf(test_q[qi]), dense_k=best_dk, bm25_k=best_bk, pool_m=128)
            sc128.append(idx128)
            sc64.append(idx128[:64])
            sc32.append(idx128[:32])
            sc24.append(idx128[:24])
    ce_latency_bench = {
        "bge_ce_4l_768_m64": cg_ce_4l_m64.benchmark_isolated(test_q[:80], sc64),
        "bge_ce_4l_768_m128": cg_ce_4l_m128.benchmark_isolated(test_q[:80], sc128),
        "bge_ce_12l_768_m24": cg_ce_12l_m24.benchmark_isolated(test_q[:80], sc24),
        "bge_ce_12l_768_m32": cg_ce_12l_m32.benchmark_isolated(test_q[:80], sc32),
        "bge_ce_12l_768_m64": cg_ce_12l_m64.benchmark_isolated(test_q[:80], sc64),
    }
    print(f"[ce_latency_bench] {json.dumps(ce_latency_bench)}", flush=True)
    del sc24, sc32, sc64, sc128

    # Phase 6: Full 1M Live E2E Evaluation
    run.phase("eval_1m_union_bge_ce_and_cascade", total=7, unit="arms")
    arms_summary: dict[str, Any] = {}

    def _pack_arm(name: str, res: dict[str, Any], timing_scope: str, pool_m: int) -> None:
        arms_summary[name] = {
            "timing_scope": timing_scope,
            "ci_scope": "partition_5x200_single_corpus_student_t_df4",
            "pool_m": pool_m,
            "recall_at_1": res["recall_at_1"],
            "recall_at_8": res["recall_at_8"],
            "mrr": res["mrr"],
            "pool_recall": res["pool_recall"],
            "p50_ms": res["p50_ms"],
            "p95_ms": res["p95_ms"],
            "p99_ms": res["p99_ms"],
            "mean_ms": res["mean_ms"],
            "mcnemar_vs_frozen_bge_base": _exact_mcnemar(res["hits_r8"], res_ctrl["hits_r8"]),
            "hits_r8_bitmask": _pack_hits(res["hits_r8"]),
            "hits_pool_bitmask": _pack_hits(res["hits_pool"]),
        }
        print(
            f"[arm:{name}] R@1={res['recall_at_1']['mean']:.4f} R@8={res['recall_at_8']['mean']:.4f} "
            f"(CI95=[{res['recall_at_8']['ci95_lo']:.4f},{res['recall_at_8']['ci95_hi']:.4f}]) "
            f"pool@{pool_m}={res['pool_recall']['mean']:.4f} p95={res['p95_ms']:.3f}ms ({timing_scope})",
            flush=True,
        )

    _pack_arm("frozen_bge_base_384_exact_m128", res_ctrl, "pre_embedded_exact_gpu_fp16_384d", 128)
    _pack_arm("teacher_bge_reranker_278m_m128_ceiling", res_teacher_ceil, "offline_ceiling_278m_xlmr_cross_encoder_m128", 128)

    def _arm_dense_e2e(_qi: int, qt: str, _qv: np.ndarray) -> tuple[list[int], list[int]]:
        with torch.inference_mode(False), torch.no_grad():
            qg = cg_bienc.encode_gpu_fp16(qt)
            _, idx = torch.topk(mat_384_gpu @ qg, 128)
            ids = idx.cpu().tolist()
            return ids[:8], ids

    res_dense = _eval_arm(_arm_dense_e2e, test_q, tq_emb384, test_targets, n_seeds, q_per_seed, sync_cuda=True)
    _pack_arm("ce_distilled_bge_base_384_dense_m128_e2e", res_dense, "e2e_batch1_12l_cg_distilled_dense", 128)
    run.step(1, distilled_dense_r8=res_dense["recall_at_8"]["mean"], distilled_dense_pool128=res_dense["pool_recall"]["mean"])

    def _arm_union_e2e(_qi: int, qt: str, _qv: np.ndarray) -> tuple[list[int], list[int]]:
        with torch.inference_mode(False), torch.no_grad():
            qg = cg_bienc.encode_gpu_fp16(qt)
            idx128 = build_union_pool_gpu((mat_384_gpu @ qg).float(), bm25.score_query_into_buf(qt), dense_k=best_dk, bm25_k=best_bk, pool_m=128)
            ids = idx128.cpu().tolist()
            return ids[:8], ids

    res_union = _eval_arm(_arm_union_e2e, test_q, tq_emb384, test_targets, n_seeds, q_per_seed, sync_cuda=True)
    _pack_arm("ce_distilled_union_pool_m128_e2e", res_union, "e2e_batch1_12l_cg_distilled_union_pool", 128)
    run.step(2, union_pool128=res_union["pool_recall"]["mean"], union_e2e_p95_ms=res_union["p95_ms"])

    # Aligned 1,000-bit union component masks (dense@best_dk, positive bm25@best_bk, union@128 per #14186/#14220)
    dh_hits, bh_hits, uh_hits = [], [], []
    candidate_diagnostics = CandidateCutoffDiagnostics(corpus_is_csn, test_targets)

    with torch.inference_mode(False), torch.no_grad():
        for qi, qt in enumerate(test_q):
            qg = cg_bienc.encode_gpu_fp16(qt)
            d_sc = (mat_384_gpu @ qg).float()
            b_sc = bm25.score_query_into_buf(qt)
            tgt = int(test_targets[qi])
            u_ids = build_union_pool_gpu(d_sc, b_sc, dense_k=best_dk, bm25_k=best_bk, pool_m=128).cpu().tolist()
            d_head_ids = u_ids[:best_dk]
            if best_bk > 0:
                bv, bi = torch.topk(b_sc, best_bk)
                b_pos_ids = bi[bv > 0.0].cpu().tolist()
            else:
                b_pos_ids = []
            dh_hits.append(1 if tgt in d_head_ids else 0)
            bh_hits.append(1 if tgt in b_pos_ids else 0)
            uh_hits.append(1 if tgt in u_ids else 0)
            candidate_diagnostics.record("dense_head", qi, d_head_ids)
            candidate_diagnostics.record("bm25_top", qi, b_pos_ids)
            candidate_diagnostics.record("union_pool", qi, u_ids, hit8=res_union["hits_r8"][qi])
    union_component_masks = {
        "dense_k": best_dk,
        "bm25_k": best_bk,
        "dense_head_recall": round(float(np.mean(dh_hits)), 5),
        "bm25_top_recall": round(float(np.mean(bh_hits)), 5),
        "union_pool_recall": round(float(np.mean(uh_hits)), 5),
        "hits_dense_head_bitmask": _pack_hits(dh_hits),
        "hits_bm25_top_bitmask": _pack_hits(bh_hits),
        "hits_union_pool_bitmask": _pack_hits(uh_hits),
    }

    def _make_ce_arm(cg_ce: CudaGraphShortlistCE, w_ce: float, pool_m: int):
        dk_m, bk_m = scale_union_split(best_dk, best_bk, pool_m)

        def _fn(_qi: int, qt: str, _qv: np.ndarray) -> tuple[list[int], list[int]]:
            with torch.inference_mode(False), torch.no_grad():
                qg = cg_bienc.encode_gpu_fp16(qt)
                d_sc = (mat_384_gpu @ qg).float()
                b_sc = bm25.score_query_into_buf(qt)
                idx = build_union_pool_gpu(d_sc, b_sc, dense_k=dk_m, bm25_k=bk_m, pool_m=pool_m)
                ce_s, ce_topk = cg_ce.score_gpu(qt, idx)
                if w_ce >= 0.999:
                    return ce_topk[:8].cpu().tolist(), idx.cpu().tolist()
                base_v = d_sc[idx]
                z_ce = (ce_s - ce_s.mean()) / (ce_s.std(unbiased=False) + 1e-6)
                z_base = (base_v - base_v.mean()) / (base_v.std(unbiased=False) + 1e-6)
                _, loc = torch.topk(w_ce * z_ce + (1.0 - w_ce) * z_base, 8)
                return idx[loc].cpu().tolist(), idx.cpu().tolist()

        return _fn

    def _eval_ce_input(cg_ce: CudaGraphShortlistCE, weight: float, pool_m: int, arm: str):
        return _eval_arm(
            _make_ce_arm(cg_ce, weight, pool_m), test_q, tq_emb384, test_targets, n_seeds, q_per_seed,
            sync_cuda=True, record_candidates=partial(candidate_diagnostics.record, arm),
        )

    res_4l_m64 = _eval_ce_input(cg_ce_4l_m64, w_ce_4l, 64, "ce_4l_input_k64")
    _pack_arm("bge_ce_4l_768_m64_e2e", res_4l_m64, "e2e_batch1_12l_cg_union_bge_ce_4l_768_m64", 64)
    run.step(3, ce4l_m64_r8=res_4l_m64["recall_at_8"]["mean"], ce4l_m64_p95_ms=res_4l_m64["p95_ms"])

    res_4l_m128 = _eval_ce_input(cg_ce_4l_m128, w_ce_4l, 128, "ce_4l_input_k128")
    _pack_arm("bge_ce_4l_768_m128_e2e", res_4l_m128, "e2e_batch1_12l_cg_union_bge_ce_4l_768_m128", 128)
    run.step(4, ce4l_m128_r8=res_4l_m128["recall_at_8"]["mean"], ce4l_m128_p95_ms=res_4l_m128["p95_ms"])

    res_12l_m32 = _eval_ce_input(cg_ce_12l_m32, w_ce_12l, 32, "ce_12l_input_k32")
    _pack_arm("bge_ce_12l_768_m32_e2e", res_12l_m32, "e2e_batch1_12l_cg_union_bge_ce_12l_768_m32", 32)
    run.step(5, ce12l_m32_r8=res_12l_m32["recall_at_8"]["mean"], ce12l_m32_p95_ms=res_12l_m32["p95_ms"])

    res_12l_m64 = _eval_ce_input(cg_ce_12l_m64, w_ce_12l, 64, "ce_12l_input_k64")
    _pack_arm("bge_ce_12l_768_m64_e2e", res_12l_m64, "e2e_batch1_12l_cg_union_bge_ce_12l_768_m64", 64)
    run.step(6, ce12l_m64_r8=res_12l_m64["recall_at_8"]["mean"], ce12l_m64_p95_ms=res_12l_m64["p95_ms"])

    # Arm 7: 2-stage CUDA-graph cascade (Union M=128 -> 4L-768 CE -> top-24 -> 12L-768 CE -> top-8)
    def _arm_cascade_e2e(_qi: int, qt: str, _qv: np.ndarray) -> tuple[list[int], list[int]]:
        with torch.inference_mode(False), torch.no_grad():
            qg = cg_bienc.encode_gpu_fp16(qt)
            d_sc = (mat_384_gpu @ qg).float()
            b_sc = bm25.score_query_into_buf(qt)
            idx128 = build_union_pool_gpu(d_sc, b_sc, dense_k=best_dk, bm25_k=best_bk, pool_m=128)
            ce4_s, ce4_top24 = cg_ce_4l_m128.score_gpu(qt, idx128)
            if w_ce_4l < 0.999:
                base_v = d_sc[idx128]
                z4 = (ce4_s - ce4_s.mean()) / (ce4_s.std(unbiased=False) + 1e-6)
                zb = (base_v - base_v.mean()) / (base_v.std(unbiased=False) + 1e-6)
                _, loc24 = torch.topk(w_ce_4l * z4 + (1.0 - w_ce_4l) * zb, 24)
                top24_ids = idx128[loc24]
            else:
                top24_ids = ce4_top24
            ce12_s, ce12_top8 = cg_ce_12l_m24.score_gpu(qt, top24_ids)
            if w_ce_12l < 0.999:
                base24 = d_sc[top24_ids]
                z12 = (ce12_s - ce12_s.mean()) / (ce12_s.std(unbiased=False) + 1e-6)
                zb24 = (base24 - base24.mean()) / (base24.std(unbiased=False) + 1e-6)
                _, loc8 = torch.topk(w_ce_12l * z12 + (1.0 - w_ce_12l) * zb24, 8)
                return top24_ids[loc8].cpu().tolist(), idx128.cpu().tolist()
            return ce12_top8.cpu().tolist(), idx128.cpu().tolist()

    res_cascade = _eval_arm(_arm_cascade_e2e, test_q, tq_emb384, test_targets, n_seeds, q_per_seed, sync_cuda=True)
    _pack_arm("cascade_m128_bge4l_to_bge12l_top24_e2e", res_cascade, "e2e_batch1_12l_cg_union_cascade_4l768_m128_12l768_m24", 128)

    # Record exact target survival after Stage-1 4L-768 top-24 cut on identical live test_1000 rows (@boop #14229)
    c24_hits: list[int] = []
    with torch.inference_mode(False), torch.no_grad():
        for qi, qt in enumerate(test_q):
            qg = cg_bienc.encode_gpu_fp16(qt)
            d_sc = (mat_384_gpu @ qg).float()
            b_sc = bm25.score_query_into_buf(qt)
            idx128 = build_union_pool_gpu(d_sc, b_sc, dense_k=best_dk, bm25_k=best_bk, pool_m=128)
            ce4_s, ce4_top24 = cg_ce_4l_m128.score_gpu(qt, idx128)
            if w_ce_4l < 0.999:
                base_v = d_sc[idx128]
                z4 = (ce4_s - ce4_s.mean()) / (ce4_s.std(unbiased=False) + 1e-6)
                zb = (base_v - base_v.mean()) / (base_v.std(unbiased=False) + 1e-6)
                _, loc24 = torch.topk(w_ce_4l * z4 + (1.0 - w_ce_4l) * zb, 24)
                top24_list = idx128[loc24].cpu().tolist()
            else:
                top24_list = ce4_top24.cpu().tolist()
            c24_hits.append(1 if int(test_targets[qi]) in top24_list else 0)
            candidate_diagnostics.record("cascade_top24", qi, top24_list, hit8=res_cascade["hits_r8"][qi])
    union_component_masks["cascade_top24_survival_recall"] = round(float(np.mean(c24_hits)), 5)
    union_component_masks["hits_cascade_top24_bitmask"] = _pack_hits(c24_hits)

    e2e_cands = [
        ("ce_distilled_bge_base_384_dense_m128_e2e", res_dense),
        ("bge_ce_4l_768_m64_e2e", res_4l_m64),
        ("bge_ce_4l_768_m128_e2e", res_4l_m128),
        ("bge_ce_12l_768_m32_e2e", res_12l_m32),
        ("bge_ce_12l_768_m64_e2e", res_12l_m64),
        ("cascade_m128_bge4l_to_bge12l_top24_e2e", res_cascade),
    ]
    sub5 = [(n, r) for n, r in e2e_cands if r["p95_ms"] <= 5.0]
    if sub5:
        headline_arm_name, headline_res = max(sub5, key=lambda nr: (nr[1]["recall_at_8"]["mean"], -nr[1]["p95_ms"]))
        headline_r8_val = headline_res["recall_at_8"]["mean"]
        headline_p95_val = headline_res["p95_ms"]
    else:
        headline_arm_name, headline_res = "none_under_5ms", None
        headline_r8_val = 0.0
        headline_p95_val = -1.0
    run.step(
        7,
        cascade_r8=res_cascade["recall_at_8"]["mean"],
        cascade_p95_ms=res_cascade["p95_ms"],
        cascade_top24_survival=union_component_masks["cascade_top24_survival_recall"],
        headline_sub5_r8=headline_r8_val,
        headline_sub5_e2e_p95_ms=headline_p95_val,
    )

    pairwise_mcnemar = {
        "teacher_ceil_m128_vs_distilled_dense_m128": _exact_mcnemar(res_teacher_ceil["hits_r8"], res_dense["hits_r8"]),
        "bge_ce_4l_m128_vs_distilled_dense_m128": _exact_mcnemar(res_4l_m128["hits_r8"], res_dense["hits_r8"]),
        "bge_ce_12l_m32_vs_distilled_dense_m128": _exact_mcnemar(res_12l_m32["hits_r8"], res_dense["hits_r8"]),
        "bge_ce_12l_m64_vs_distilled_dense_m128": _exact_mcnemar(res_12l_m64["hits_r8"], res_dense["hits_r8"]),
        "cascade_m128_vs_distilled_dense_m128": _exact_mcnemar(res_cascade["hits_r8"], res_dense["hits_r8"]),
        "cascade_m128_vs_bge_ce_4l_m128": _exact_mcnemar(res_cascade["hits_r8"], res_4l_m128["hits_r8"]),
        "cascade_m128_vs_teacher_ceil_m128": _exact_mcnemar(res_cascade["hits_r8"], res_teacher_ceil["hits_r8"]),
    }
    if headline_res is not None:
        pairwise_mcnemar["exploratory_headline_sub5_vs_frozen_bge_base"] = _exact_mcnemar(headline_res["hits_r8"], res_ctrl["hits_r8"])
        pairwise_mcnemar["exploratory_headline_sub5_vs_distilled_dense_m128"] = _exact_mcnemar(headline_res["hits_r8"], res_dense["hits_r8"])
    top8_flip_audit = {
        "bge_ce_4l_m128_vs_distilled_dense": _top8_flip_rates(res_dense["top8_lists"], res_4l_m128["top8_lists"]),
        "bge_ce_12l_m64_vs_distilled_dense": _top8_flip_rates(res_dense["top8_lists"], res_12l_m64["top8_lists"]),
        "cascade_m128_vs_distilled_dense": _top8_flip_rates(res_dense["top8_lists"], res_cascade["top8_lists"]),
    }
    slice_diag = _slice_diagnostics(
        test_q, corpus_texts, test_targets,
        {
            "frozen_bge_base": res_ctrl["hits_r8"],
            "distilled_bge_base_384": res_dense["hits_r8"],
            "teacher_278m_ceil_m128": res_teacher_ceil["hits_r8"],
            "bge_ce_4l_m128": res_4l_m128["hits_r8"],
            "bge_ce_12l_m64": res_12l_m64["hits_r8"],
            "cascade_m128": res_cascade["hits_r8"],
        },
    )
    leakage_audit = {
        "bienc_train_in_eval_corpus_count": int(bienc_eval_overlap),
        "verified_zero_biencoder_train_in_eval_corpus": bool(bienc_eval_overlap == 0),
        "query_in_eval_corpus_count": int(query_eval_overlap),
        "verified_zero_query_in_corpus": bool(query_eval_overlap == 0),
        "verified_zero_csn_hardneg_in_eval_corpus": bool(zero_csn_overlap),
        "force_appended_outliers": int(forced_outliers_count),
        "skipped_natural_misses": int(skipped_natural_misses),
        "test_neg_overlap_count": int(neg_overlap_count),
        "verified_zero_test_neg_overlap": bool(neg_overlap_count == 0),
    }

    run.flush()
    payload = {
        "hardware": hw,
        "guardrails": guard_summary,
        "preflight": preflight_info,
        "corpus_hashes": corpus_hashes,
        "leakage_audit": leakage_audit,
        "bm25_stats": {"build_s": bm25.build_s, "nnz": bm25.nnz, "vocab_size": bm25.vocab_size},
        "bienc_stage1_stats": s1_stats,
        "teacher_stage_a_stats": teacher_sa_stats,
        "teacher_stage_b_stats": teacher_sb_stats,
        "bienc_distill_stats": distill_stats,
        "bienc_encode_bench": bienc_bench,
        "val_union_pool": val_union_summary,
        "bge_ce_4l_stats": ce4l_stats,
        "bge_ce_12l_stats": ce12l_stats,
        "ce_latency_bench": ce_latency_bench,
        "headline_sub5_arm": headline_arm_name,
        "lex_slice_ids": lex_slice_ids,
        "union_component_masks": union_component_masks,
        "candidate_source_diagnostics": candidate_diagnostics.summary(),
        "arms": arms_summary,
        "pairwise_mcnemar": pairwise_mcnemar,
        "top8_flip_audit": top8_flip_audit,
        "slice_diagnostics": slice_diag,
        "total_runtime_seconds": round(time.perf_counter() - t_total, 2),
    }
    os.makedirs("results", exist_ok=True)
    Path("results/lane2e_se_csn_1m_ce_distill_deep_ce.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("=== LANE2E_SE_CSN_1M_CE_DISTILL_DEEP_CE_JSON_START ===", flush=True)
    print(json.dumps(payload, separators=(",", ":")), flush=True)
    print("=== LANE2E_SE_CSN_1M_CE_DISTILL_DEEP_CE_JSON_END ===", flush=True)
    return payload


def main() -> None:
    run_benchmark()


if __name__ == "__main__":
    main()
