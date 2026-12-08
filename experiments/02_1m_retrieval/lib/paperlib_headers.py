"""Comment-aware, bracket-depth-aware Lean 4 declaration header parser & frozen-ID sidecar.

Purely observable syntax extraction over raw Lean 4 source text (zero label reads).
Addresses the Phase 2 240-character truncation and regex hazards audited in #13910, #13930, #13973:
  - Strips nested Lean block comments (`/- ... -/`) and line comments (`-- ...`) outside strings.
  - Ignores binder-local `:=` inside `(...)`, `{...}`, `[...]`, `⦃...⦄` when locating declaration end.
  - Finds the top-level (depth-0) conclusion colon `:` and observable head symbol / type-class binders.
  - Preserves complete headers (~800 chars covers ~99% of PaperLib) as a sidecar attached at
    source-declaration admission time (`_try_index_decl`) and permuted with the exact frozen `shuf`,
    never perturbing legacy 240-char admission, deduplication, or corpus IDs.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

_SORRY_OR_AX_RE = re.compile(r"\b(?:sorry|admit|sorryAx)\b")
_IDENT_HEAD_RE = re.compile(r"([A-Za-z_α-ωΑ-Ω][A-Za-z0-9_'.α-ωΑ-Ω]*)")
_WHERE_BOUNDARY_RE = re.compile(r"\bwhere\b")

_OPEN_TO_CLOSE = {"(": ")", "{": "}", "[": "]", "⦃": "⦄", "⟨": "⟩"}
_CLOSERS = frozenset(_OPEN_TO_CLOSE.values())
_TOP_COMMENT_OR_STR_RE = re.compile(r'/-|--|"')
_STR_ESC_OR_END_RE = re.compile(r'\\.|"', re.DOTALL)
_BLK_NEST_RE = re.compile(r'/-|-/')
_NON_NL_RE = re.compile(r'[^\n]+')


def _mask_non_newlines(segment: str) -> str:
    return _NON_NL_RE.sub(lambda m: " " * (m.end() - m.start()), segment)


def strip_lean_comments_preserve_len(text: str) -> str:
    """Replace Lean 4 `--` line comments and nested `/- ... -/` block comments with spaces.

    Preserves string length and character offsets so spans remain aligned with the source text.
    Uses C-speed regex jumps between comment/string tokens (bit-identical to char-by-char scan).
    """
    n = len(text)
    if n == 0 or ("-" not in text and '"' not in text):
        return text
    parts: list[str] = []
    i = 0
    while i < n:
        m = _TOP_COMMENT_OR_STR_RE.search(text, i)
        if m is None:
            parts.append(text[i:])
            break
        start = m.start()
        if start > i:
            parts.append(text[i:start])
        tok = m.group(0)
        if tok == '"':
            # Copy string literal verbatim until unescaped closing quote or EOF
            j = m.end()
            while j < n:
                sm = _STR_ESC_OR_END_RE.search(text, j)
                if sm is None:
                    j = n
                    break
                j = sm.end()
                if sm.group(0) == '"':
                    break
            parts.append(text[start:j])
            i = j
        elif tok == "--":
            nl = text.find("\n", m.end())
            if nl == -1:
                parts.append(" " * (n - start))
                break
            parts.append(" " * (nl - start))
            i = nl
        else:
            # Nested block comment `/- ... -/`
            depth = 1
            j = m.end()
            while depth > 0 and j < n:
                bm = _BLK_NEST_RE.search(text, j)
                if bm is None:
                    j = n
                    break
                if bm.group(0) == "/-":
                    depth += 1
                else:
                    depth -= 1
                j = bm.end()
            parts.append(_mask_non_newlines(text[start:j]))
            i = j
    return "".join(parts)


def _clean_ws_budget(s: str, max_chars: int) -> str:
    out = " ".join(s.strip().split())
    if max_chars > 0 and len(out) > max_chars:
        cut = out[:max_chars].rsplit(" ", 1)[0]
        out = cut if len(cut) >= max_chars // 2 else out[:max_chars]
    return out


def _extract_top_level_head_symbol(conclusion: str) -> str:
    """Return an observable head symbol / leading connective from a Lean 4 conclusion expression."""
    c = conclusion.strip()
    if not c:
        return ""
    for sym in ("↔", "∀", "∃", "¬"):
        if c.startswith(sym):
            return sym
    # Check top-level binary relation/connective at depth 0
    depth = 0
    in_str = False
    top_ops: list[str] = []
    i = 0
    n = len(c)
    while i < n:
        ch = c[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if ch in _OPEN_TO_CLOSE:
            depth += 1
        elif ch in _CLOSERS:
            depth = max(0, depth - 1)
        elif depth == 0:
            if ch == "↔":
                return "↔"
            if ch == "→":
                top_ops.append("→")
            elif ch in ("≤", "≥", "<", ">"):
                top_ops.append(ch)
            elif ch == "=" and (i == 0 or c[i - 1] not in (":", "<", ">", "!", "≠")) and (i + 1 >= n or c[i + 1] != "="):
                top_ops.append("=")
            elif ch == "≠":
                top_ops.append("≠")
            elif ch == "∈":
                top_ops.append("∈")
            elif ch == "⊆":
                top_ops.append("⊆")
        i += 1
    if "→" in top_ops:
        return "→"
    for rel in ("=", "≤", "≥", "<", ">", "≠", "∈", "⊆"):
        if rel in top_ops:
            return rel
    m = _IDENT_HEAD_RE.match(c)
    return m.group(1) if m else c[:16]


def extract_complete_lean_header(
    decl_body: str,
    max_chars: int = 800,
    *,
    already_stripped: bool = False,
) -> dict[str, Any]:
    """Extract a complete, comment-stripped, bracket-depth-aware Lean 4 declaration header.

    Locates the first top-level (depth-0) `:=` (or `where` after the top-level type colon `:`)
    while ignoring binder-local default assignments such as `(h : x = 0 := by rfl)`.
    """
    cleaned = decl_body if already_stripped else strip_lean_comments_preserve_len(decl_body)
    has_sorry_or_ax = bool(_SORRY_OR_AX_RE.search(cleaned))

    n = len(cleaned)
    depth = 0
    in_str = False
    top_colon_pos = -1
    header_end_pos = n
    binders_implicit = 0
    binders_explicit = 0
    binders_instance = 0
    typeclass_chunks: list[str] = []
    bracket_stack: list[tuple[str, int]] = []

    i = 0
    while i < n:
        ch = cleaned[i]
        nxt = cleaned[i + 1] if i + 1 < n else ""
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue

        if ch in _OPEN_TO_CLOSE:
            if depth == 0 and top_colon_pos == -1:
                bracket_stack.append((ch, i))
            depth += 1
            i += 1
            continue
        if ch in _CLOSERS:
            depth = max(0, depth - 1)
            if depth == 0 and bracket_stack and top_colon_pos == -1:
                open_ch, start_pos = bracket_stack.pop()
                if open_ch == "[":
                    binders_instance += 1
                    chunk = _clean_ws_budget(cleaned[start_pos + 1 : i], 120)
                    if chunk:
                        typeclass_chunks.append(chunk)
                elif open_ch in ("{", "⦃"):
                    binders_implicit += 1
                elif open_ch == "(":
                    binders_explicit += 1
            i += 1
            continue

        if depth == 0:
            # Top-level assignment := ends the declaration header
            if ch == ":" and nxt == "=":
                header_end_pos = i
                break
            # First top-level type colon : separates binders from conclusion type
            if ch == ":" and top_colon_pos == -1:
                top_colon_pos = i
                i += 1
                continue
            # Top-level `where` or match bar `|` after the type colon ends the header
            if top_colon_pos != -1:
                if ch == "w" and cleaned[i : i + 5] == "where":
                    prev_ok = i == 0 or not (cleaned[i - 1].isalnum() or cleaned[i - 1] == "_")
                    next_ok = (i + 5 >= n) or not (cleaned[i + 5].isalnum() or cleaned[i + 5] == "_")
                    if prev_ok and next_ok:
                        header_end_pos = i
                        break
                if ch == "|" and i > top_colon_pos + 1 and cleaned[i - 1] in (" ", "\n", "\t"):
                    # Lean pattern-matching theorem arms start with `\n|`
                    if "\n" in cleaned[max(top_colon_pos, i - 8) : i]:
                        header_end_pos = i
                        break
        i += 1

    raw_header = cleaned[:header_end_pos]
    complete_header = _clean_ws_budget(raw_header, max_chars=max_chars)
    has_type_colon = top_colon_pos != -1 and top_colon_pos < header_end_pos
    conclusion_raw = cleaned[top_colon_pos + 1 : header_end_pos] if has_type_colon else ""
    conclusion = _clean_ws_budget(conclusion_raw, max_chars=max_chars)
    head_symbol = _extract_top_level_head_symbol(conclusion) if has_type_colon else ""
    arity = binders_implicit + binders_explicit + binders_instance

    return {
        "complete_header": complete_header,
        "has_type_colon": has_type_colon,
        "conclusion": conclusion,
        "head_symbol": head_symbol,
        "typeclasses": typeclass_chunks,
        "n_implicit_binders": binders_implicit,
        "n_explicit_binders": binders_explicit,
        "n_instance_binders": binders_instance,
        "arity": arity,
        "has_sorry_or_sorryax": has_sorry_or_ax,
        "raw_header_len": len(" ".join(raw_header.strip().split())),
    }


def format_complete_decl_sidecar(module: str, complete_header: str, max_header_chars: int = 800) -> str:
    """Format `module | complete_header` without letting a long module prefix erase the header."""
    hdr = _clean_ws_budget(complete_header, max_chars=max_header_chars)
    mod = " ".join(module.strip().split())
    return f"{mod} | {hdr}" if mod else hdr


def ordered_texts_sha256(texts: list[str]) -> str:
    """Length-prefixed SHA-256 digest over an ordered sequence of corpus texts."""
    h = hashlib.sha256()
    for txt in texts:
        enc = txt.encode("utf-8")
        h.update(len(enc).to_bytes(4, "big"))
        h.update(enc)
    return h.hexdigest()


def is_offset_in_comment(raw_text: str, start_offset: int) -> bool:
    """Return True if a declaration match offset fell inside a Lean block or line comment."""
    stripped = strip_lean_comments_preserve_len(raw_text)
    if start_offset < 0 or start_offset >= len(stripped):
        return False
    return stripped[start_offset : min(len(stripped), start_offset + 5)].strip() == ""
