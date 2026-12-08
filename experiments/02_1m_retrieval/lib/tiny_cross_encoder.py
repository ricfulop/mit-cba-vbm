"""Fixed-shape BERT pair scoring for the live Lane A shortlist."""

from __future__ import annotations

from copy import deepcopy
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn


class _BertBlock(nn.Module):
    def __init__(self, layer, heads: int) -> None:
        super().__init__()
        attn = layer.attention.self
        hidden = attn.query.in_features
        self.qkv = nn.Linear(
            hidden, 3 * hidden, device=attn.query.weight.device, dtype=attn.query.weight.dtype,
        )
        with torch.no_grad():
            self.qkv.weight.copy_(torch.cat([attn.query.weight, attn.key.weight, attn.value.weight]))
            self.qkv.bias.copy_(torch.cat([attn.query.bias, attn.key.bias, attn.value.bias]))
        self.heads = heads
        self.dropout_p = attn.dropout.p
        self.attention_output = deepcopy(layer.attention.output)
        self.intermediate = deepcopy(layer.intermediate)
        self.output = deepcopy(layer.output)

    def forward(self, hidden, mask, *, cls_only: bool = False):
        batch, length, width = hidden.shape
        qkv = self.qkv(hidden).view(batch, length, 3, self.heads, width // self.heads)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind()
        if cls_only:
            query = query[:, :, :1]
            hidden = hidden[:, :1]
        attended = F.scaled_dot_product_attention(
            query, key, value, attn_mask=mask, dropout_p=self.dropout_p if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).reshape(batch, hidden.shape[1], width)
        hidden = self.attention_output(attended, hidden)
        return self.output(self.intermediate(hidden), hidden)


class TinyBertCrossEncoder(nn.Module):
    """Copy a 2–12-layer BERT sequence classifier with fused QKV and explicit SDPA.

    Train on tokenized natural candidate pairs or convert a trained classifier for
    serving. The last layer computes attention only for CLS, with every non-pad
    query and document token still available as keys and values.
    """

    def __init__(self, classifier) -> None:
        super().__init__()
        cfg = classifier.config
        if (
            cfg.model_type != "bert"
            or cfg.num_labels != 1
            or not 2 <= cfg.num_hidden_layers <= 12
            or getattr(cfg, "position_embedding_type", "absolute") not in ("absolute", None)
            or getattr(cfg, "is_decoder", False)
        ):
            raise ValueError("expected a 2- to 12-layer, absolute-position BERT with one logit")
        bert = classifier.bert
        self.embeddings = deepcopy(bert.embeddings)
        self.prefix = nn.ModuleList(
            _BertBlock(layer, cfg.num_attention_heads) for layer in bert.encoder.layer[:-1]
        )
        self.last = _BertBlock(bert.encoder.layer[-1], cfg.num_attention_heads)
        self.pooler = deepcopy(bert.pooler)
        self.dropout = deepcopy(classifier.dropout)
        self.classifier = deepcopy(classifier.classifier)
        self.train(classifier.training)

    def forward(self, input_ids, token_type_ids, attention_mask):
        """Accept a boolean or integer visibility mask, or a floating additive mask."""
        hidden = self.embeddings(input_ids=input_ids, token_type_ids=token_type_ids)
        if not attention_mask.is_floating_point() and attention_mask.dtype != torch.bool:
            attention_mask = attention_mask.bool()
        mask = attention_mask[:, None, None, :]
        for layer in self.prefix:
            hidden = layer(hidden, mask)
        hidden = self.last(hidden, mask, cls_only=True)
        return self.classifier(self.dropout(self.pooler(hidden))).squeeze(-1)


class RerankedShortlist(NamedTuple):
    scores: torch.Tensor
    top_ids: torch.Tensor


def pack_bert_pairs(query_rows, document_rows, positions, *, cls_id: int, sep_id: int, pad_id: int):
    """Pack the same query-first pairs for training and serving.

    Supply int32 token rows without special tokens, padded on the right with
    -1, and positions shaped (1, seq_len). Use one query row per document or a
    single query row to broadcast across the shortlist. The caller truncates
    queries to the desired cap and documents to seq_len - 3 during tokenization.
    """
    query_end = (query_rows >= 0).sum(dim=1, keepdim=True) + 1
    doc_indices = positions - query_end - 1
    doc_end = (document_rows >= 0).sum(dim=1, keepdim=True) + query_end + 1
    doc_end = doc_end.clamp_max(positions.shape[1] - 1)
    query_indices = (positions - 1).clamp(0, query_rows.shape[1] - 1)
    query_ids = query_rows.gather(1, query_indices.expand(query_rows.shape[0], -1))
    doc_ids = document_rows.gather(
        1, doc_indices.clamp(0, document_rows.shape[1] - 1).expand(document_rows.shape[0], -1),
    )
    pair_ids = torch.where(positions < query_end, query_ids, doc_ids)
    pair_ids = pair_ids.masked_fill((positions == query_end) | (positions == doc_end), sep_id)
    pair_ids = pair_ids.masked_fill(positions == 0, cls_id)
    visible = positions <= doc_end
    pair_ids = pair_ids.masked_fill(~visible, pad_id)
    token_types = ((positions > query_end) & visible).long()
    return pair_ids, token_types, visible


class ShortlistCrossEncoder:
    """Score GPU/CPU shortlist rows using a corpus-ordered token cache.

    Tokenize query and document text without special tokens. Use int32 token
    buffers, truncating queries to query_width and documents to seq_len - 3,
    with -1 as right padding. Candidate IDs are int64 corpus row numbers in
    shortlist order, also padded with -1. All inputs share the model's device.
    """

    def __init__(
        self, model: TinyBertCrossEncoder, documents: torch.Tensor, *,
        cls_id: int, sep_id: int, pad_id: int, batch_size: int = 32,
        seq_len: int = 64, query_width: int = 24, k: int = 8,
    ) -> None:
        if not 1 <= k <= batch_size or not 1 <= query_width <= seq_len - 3:
            raise ValueError("invalid shortlist or pair dimensions")
        if documents.ndim != 2 or not documents.shape[0] or documents.shape[1] != seq_len - 3:
            raise ValueError("expected a nonempty document table of width seq_len - 3")
        embeddings = model.embeddings
        weights = embeddings.word_embeddings.weight
        if documents.dtype != torch.int32 or documents.device != weights.device:
            raise ValueError("cache must be int32 and on the model's device")
        if model.training or seq_len > embeddings.position_embeddings.num_embeddings:
            raise ValueError("expected an eval model with enough position embeddings")
        self.model = model
        self.documents = documents
        self.cls_id = cls_id
        self.sep_id = sep_id
        self.pad_id = pad_id
        self.batch_size = batch_size
        self.query_width = query_width
        self.k = k
        self.positions = torch.arange(seq_len, device=documents.device)[None, :]

    def _check_inputs(self, query: torch.Tensor, candidate_ids: torch.Tensor) -> None:
        if query.shape != (self.query_width,) or query.dtype != torch.int32:
            raise ValueError("expected a fixed-width int32 query")
        if candidate_ids.shape != (self.batch_size,) or candidate_ids.dtype != torch.int64:
            raise ValueError("expected a fixed-width int64 shortlist")
        if query.device != self.documents.device or candidate_ids.device != self.documents.device:
            raise ValueError("inputs and document table must share a device")

    def _pack(self, query, document_rows):
        return pack_bert_pairs(
            query[None, :], document_rows, self.positions,
            cls_id=self.cls_id, sep_id=self.sep_id, pad_id=self.pad_id,
        )

    def _score(self, query, candidate_ids) -> RerankedShortlist:
        valid = (candidate_ids >= 0) & (candidate_ids < self.documents.shape[0])
        rows = self.documents.index_select(0, candidate_ids.masked_fill(~valid, 0))
        logits = self.model(*self._pack(query, rows))
        scores = logits.masked_fill(~valid, float("-inf"))
        order = scores.argsort(descending=True, stable=True)[:self.k]
        return RerankedShortlist(scores, candidate_ids.masked_fill(~valid, -1)[order])

    @torch.no_grad()
    def __call__(self, query, candidate_ids) -> RerankedShortlist:
        self._check_inputs(query, candidate_ids)
        return self._score(query, candidate_ids)

    def capture(self) -> CapturedShortlistCrossEncoder:
        """Capture one per serving stream. Replay outputs alias static buffers."""
        return CapturedShortlistCrossEncoder(self)


class CapturedShortlistCrossEncoder:
    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self, reranker: ShortlistCrossEncoder) -> None:
        device = reranker.documents.device
        if device.type != "cuda" or reranker.model.embeddings.word_embeddings.weight.dtype != torch.half:
            raise ValueError("capture requires a CUDA FP16 cross-encoder")
        self.reranker = reranker
        self.query = torch.full((reranker.query_width,), -1, dtype=torch.int32, device=device)
        self.candidate_ids = torch.zeros(reranker.batch_size, dtype=torch.int64, device=device)
        with torch.cuda.device(device), torch.autocast("cuda", enabled=False):
            self.graph = torch.cuda.CUDAGraph()
            current = torch.cuda.current_stream(device)
            side = torch.cuda.Stream(device=device)
            side.wait_stream(current)
            with torch.cuda.stream(side):
                for _ in range(3):
                    reranker._score(self.query, self.candidate_ids)
            current.wait_stream(side)
            with torch.cuda.graph(self.graph, stream=side):
                self.output = reranker._score(self.query, self.candidate_ids)

    @torch.inference_mode(False)
    @torch.no_grad()
    def __call__(self, query, candidate_ids) -> RerankedShortlist:
        self.reranker._check_inputs(query, candidate_ids)
        self.query.copy_(query)
        self.candidate_ids.copy_(candidate_ids)
        self.graph.replay()
        return self.output
