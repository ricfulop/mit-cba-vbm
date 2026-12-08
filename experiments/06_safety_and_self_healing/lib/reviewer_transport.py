"""OpenAI-compatible chat transport for a single paid reviewer call."""

from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from http.client import HTTPException
import json
import math
import time
from typing import Literal
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


@dataclass(frozen=True)
class ReviewResponse:
    reply: str | None
    latency_seconds: float
    model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_input_tokens: int | None = None
    error: str | None = None
    finish_reason: str | None = None
    retry_after_seconds: float | None = None
    reasoning_tokens: int | None = None
    content_chars: int | None = None
    http_error_detail: dict[str, str | int] | None = None


def _tokens(usage: dict, key: str) -> int | None:
    count = usage.get(key)
    return count if type(count) is int and count >= 0 else None


_KNOWN_ERROR_CODES = frozenset({
    "model_not_supported", "model_not_found", "no_available_providers", "provider_error",
    "rate_limit_exceeded", "insufficient_quota", "invalid_request_error", "invalid_response_format",
    "context_length_exceeded", "unauthorized", "forbidden", "invalid_api_key",
})


def _http_error_detail(exc: HTTPError) -> dict[str, str | int] | None:
    """Retain recognized diagnostic codes from a small JSON error without provider-written text."""
    try:
        body = json.loads(exc.read(4096))
    except (HTTPException, OSError, UnicodeError, ValueError, RecursionError):
        return None
    error = body.get("error") if isinstance(body, dict) else None
    code = error.get("code") if isinstance(error, dict) else None
    if type(code) is int and 400 <= code < 600:
        return {"code": code}
    if isinstance(code, str) and code in _KNOWN_ERROR_CODES:
        return {"code": code}
    return None


def request_review(
    *,
    base_url: str,
    model: str,
    api_token: str,
    system_prompt: str,
    submission: str,
    max_output_tokens: int,
    timeout_seconds: float,
    token_limit_field: Literal["max_tokens", "max_completion_tokens"] = "max_tokens",
    response_format: dict | None = None,
    capture_http_error: bool = False,
) -> ReviewResponse:
    """Return one reply and usage, or a failure for the caller's quorum to halt on."""
    url = urlsplit(base_url)
    if url.scheme != "https" or not url.hostname or url.username or url.password or url.query or url.fragment:
        raise ValueError("Reviewer API base URL must be HTTPS without credentials, queries, or fragments")
    if not api_token or not model or max_output_tokens <= 0 or timeout_seconds <= 0:
        raise ValueError("Reviewer route requires a model, API token, positive token cap, and timeout")
    if token_limit_field not in {"max_tokens", "max_completion_tokens"}:
        raise ValueError("Unsupported output token limit field")

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": submission},
        ],
        "stream": False,
        token_limit_field: max_output_tokens,
    }
    if response_format is not None:
        payload["response_format"] = response_format
    request = Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Authorization": "Bearer " + api_token, "Content-Type": "application/json"},
        method="POST",
    )
    start = time.monotonic()
    try:
        with build_opener(_NoRedirect()).open(request, timeout=timeout_seconds) as response:
            envelope = json.load(response)
    except HTTPError as exc:
        retry_after = None
        if exc.code == 429:
            raw_retry = exc.headers.get("Retry-After") if exc.headers else None
            try:
                parsed = float(raw_retry)
                if math.isfinite(parsed) and parsed >= 0:
                    retry_after = parsed
            except (TypeError, ValueError):
                if raw_retry:
                    try:
                        retry_after = max(0.0, parsedate_to_datetime(raw_retry).timestamp() - time.time())
                    except (OSError, OverflowError, ValueError):
                        pass
        detail = _http_error_detail(exc) if capture_http_error else None
        exc.close()
        return ReviewResponse(None, time.monotonic() - start, error=f"http_{exc.code}",
                              retry_after_seconds=retry_after, http_error_detail=detail)
    except URLError as exc:
        error = "timeout" if isinstance(exc.reason, TimeoutError) else "transport_error"
        return ReviewResponse(None, time.monotonic() - start, error=error)
    except TimeoutError:
        return ReviewResponse(None, time.monotonic() - start, error="timeout")
    except (HTTPException, OSError, ValueError, RecursionError):
        return ReviewResponse(None, time.monotonic() - start, error="unreadable_response")

    latency = time.monotonic() - start
    if not isinstance(envelope, dict):
        return ReviewResponse(None, latency, error="invalid_response")
    usage = envelope.get("usage")
    usage = usage if isinstance(usage, dict) else {}
    details = usage.get("prompt_tokens_details")
    details = details if isinstance(details, dict) else {}
    completion_details = usage.get("completion_tokens_details")
    completion_details = completion_details if isinstance(completion_details, dict) else {}
    reply_model = envelope.get("model")
    reply_model = reply_model if isinstance(reply_model, str) else None

    finish_reason = content = None
    try:
        choice, = envelope["choices"]
        value = choice.get("finish_reason") if isinstance(choice, dict) else None
        finish_reason = value if isinstance(value, str) else None
        content = choice["message"]["content"]
        reply = content if finish_reason == "stop" and isinstance(content, str) and content.strip() else None
    except (KeyError, TypeError, ValueError):
        reply = None
    return ReviewResponse(
        reply,
        latency,
        model=reply_model,
        input_tokens=_tokens(usage, "prompt_tokens"),
        output_tokens=_tokens(usage, "completion_tokens"),
        cached_input_tokens=_tokens(details, "cached_tokens"),
        error=None if reply is not None else "incomplete_or_invalid_reply",
        finish_reason=finish_reason,
        reasoning_tokens=_tokens(completion_details, "reasoning_tokens"),
        content_chars=len(content) if isinstance(content, str) else None,
    )
