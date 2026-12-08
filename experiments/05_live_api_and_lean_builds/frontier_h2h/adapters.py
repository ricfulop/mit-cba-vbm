"""Model adapters. Each returns the text and exact token usage of one call.

SDK imports are lazy, so the dry run needs no network, keys or packages.

- ClaudeAdapter uses the official anthropic SDK (zero-arg client: ANTHROPIC_API_KEY
  or an `ant auth login` profile). Adaptive thinking, explicit effort, no
  server-side `fallbacks`: a fallback would silently change the model under test.
- OpenAIAdapter uses chat completions with a configurable base_url, so direct API
  keys and an OpenAI-compatible router are interchangeable once q48 is decided.
  Not yet exercised against the live API.
- ClaudeCLIAdapter runs one call through the local Claude Code CLI on the subscription
  login. No API key is read or sent; tools, MCP, skills and session persistence are off.
- DryRunAdapter is plumbing only. It never touches the network.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
import threading
from dataclasses import dataclass

from .pricing import Usage, cost_usd


@dataclass(frozen=True)
class Completion:
    text: str
    usage: Usage
    stop_reason: str
    # The provider's own figure for the call, when it reports one. None means the wrapper prices the usage.
    cost_usd: float | None = None


class Adapter:
    model: str

    def complete(
        self, messages: list[dict], *, max_output_tokens: int, task_key: str | None = None
    ) -> Completion:
        raise NotImplementedError


class ClaudeAdapter(Adapter):
    def __init__(self, model: str = "claude-opus-5-5", *, effort: str = "high") -> None:
        import anthropic  # lazy: needs the SDK and credentials

        self.model = model
        self.effort = effort
        self._client = anthropic.Anthropic()

    def complete(
        self, messages: list[dict], *, max_output_tokens: int, task_key: str | None = None
    ) -> Completion:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        turns = [m for m in messages if m["role"] != "system"]
        kwargs: dict = {
            "model": self.model,
            "max_tokens": max_output_tokens,
            "messages": turns,
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": self.effort},
            "cache_control": {"type": "ephemeral"},
        }
        if system:
            kwargs["system"] = system
        resp = self._client.messages.create(**kwargs)
        text = "".join(block.text for block in resp.content if block.type == "text")
        u = resp.usage
        usage = Usage(
            input_tokens=u.input_tokens,
            cache_write_tokens=u.cache_creation_input_tokens or 0,
            cache_read_tokens=u.cache_read_input_tokens or 0,
            output_tokens=u.output_tokens,
        )
        return Completion(text=text, usage=usage, stop_reason=resp.stop_reason or "unknown")


class OpenAIAdapter(Adapter):
    def __init__(
        self, model: str = "gpt-6.2-sol", *, base_url: str | None = None, api_key_env: str = "OPENAI_API_KEY"
    ) -> None:
        from openai import OpenAI  # lazy

        self.model = model
        self._client = OpenAI(base_url=base_url, api_key=os.environ[api_key_env])

    def complete(
        self, messages: list[dict], *, max_output_tokens: int, task_key: str | None = None
    ) -> Completion:
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_completion_tokens=max_output_tokens,
        )
        choice = resp.choices[0]
        u = resp.usage
        details = getattr(u, "prompt_tokens_details", None)
        cached = int(getattr(details, "cached_tokens", 0) or 0)
        usage = Usage(
            input_tokens=u.prompt_tokens - cached,
            cache_read_tokens=cached,
            output_tokens=u.completion_tokens,
        )
        return Completion(text=choice.message.content or "", usage=usage, stop_reason=choice.finish_reason or "unknown")


class CLIError(RuntimeError):
    """A CLI call failed, timed out, or returned something the wrapper cannot audit. Nothing is guessed. A call made
    inside run_task ends its row with the error and the arm goes on; a setup error still stops the run.

    billed_usd is what the CLI reported the call billed, when its reply gave a figure. None means nothing was reported.
    """

    def __init__(self, message: str, *, billed_usd: float | None = None) -> None:
        super().__init__(message)
        self.billed_usd = billed_usd


# Removed from the child's environment, so a call can only use the subscription login.
API_KEY_VARIABLES = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL")

# Models the CLI may call on its own, beside the model under test. Their cost is recorded and charged. Any other
# model in a call's billing record fails closed.
CLAUDE_AUX_MODELS = frozenset({"claude-haiku-5-5"})


def render_transcript(turns: list[dict]) -> str:
    """One prompt for a stateless CLI call. A lone user turn is sent unchanged; a longer history is labelled."""
    if not turns:
        raise CLIError("no user turn to send")
    if len(turns) == 1 and turns[0]["role"] == "user":
        return turns[0]["content"]
    labels = {"user": "USER", "assistant": "ASSISTANT"}
    parts = []
    for turn in turns:
        if turn["role"] not in labels:
            raise CLIError(f"unexpected role {turn['role']!r} in the transcript")
        parts.append(f"{labels[turn['role']]}:\n{turn['content']}")
    parts.append("ASSISTANT:")
    return "\n\n".join(parts)


def _is_money(value: object) -> bool:
    """A reported cost the budget can take: a finite, non-negative number."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def _cli_report(data: dict) -> str:
    """The fields that say how a CLI call ended, for an error message: enough to tell a length stop from a refusal."""
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    fields = {
        "subtype": data.get("subtype"),
        "is_error": data.get("is_error"),
        "stop_reason": data.get("stop_reason"),
        "num_turns": data.get("num_turns"),
        "output_tokens": usage.get("output_tokens"),
    }
    shown = ", ".join(f"{name}={value!r}" for name, value in fields.items() if value is not None)
    return shown or "no reason fields"


class ClaudeCLIAdapter(Adapter):
    """One model call through the local Claude Code CLI on the subscription login. No API key is read or sent.

    Each call is stateless: the messages are replayed as one transcript on stdin. Tools, MCP servers, skills and
    slash commands are off, session persistence is off, and the call runs in a fresh empty directory. A call must be
    one turn with no permission denials, and every model it bills must be the model under test or a listed side
    model. Anything else raises CLIError.

    max_output_tokens is passed to the CLI as CLAUDE_CODE_MAX_OUTPUT_TOKENS, so the reserved output is also the cap on
    billed output. The variable is in this CLI build (2.1.337); no live call has tested it yet.
    """

    def __init__(
        self,
        model: str = "claude-opus-5-5",
        *,
        cli: str | None = None,
        effort: str = "high",
        timeout_s: float = 240.0,  # per call: the approved setting for the 88-row run (q85)
    ) -> None:
        resolved = cli or shutil.which("claude")
        if not resolved or not os.path.isfile(resolved):
            raise CLIError(f"no claude CLI at {resolved!r}; pass the path with --claude-cli")
        self.model = model
        self.effort = effort
        self._cli = resolved
        self._timeout = timeout_s
        self._env = {k: v for k, v in os.environ.items() if k not in API_KEY_VARIABLES}
        self._lock = threading.Lock()  # guards self.audit: several workers call this adapter at once
        self.audit: dict = {
            "cli": resolved,
            "version": None,
            "stripped_env": [k for k in API_KEY_VARIABLES if k in os.environ],
            "calls": 0,
            "aux_calls": {},
            "aux_cost_usd": 0.0,
            "effort": effort,
            "timeout_s": timeout_s,
        }

    def complete(
        self, messages: list[dict], *, max_output_tokens: int, task_key: str | None = None
    ) -> Completion:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        prompt = render_transcript([m for m in messages if m["role"] != "system"])
        with self._lock:
            if self.audit["version"] is None:
                self.audit["version"] = self._version()
        argv = [
            self._cli,
            "-p",
            "--model", self.model,
            "--effort", self.effort,
            "--output-format", "json",
            "--tools", "",
            "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
            "--disable-slash-commands",
            "--no-session-persistence",
            "--system-prompt", system,
        ]
        with tempfile.TemporaryDirectory(prefix="clm-claude-cli-") as workdir:
            with self._lock:
                self.audit["calls"] += 1  # counted before launch: a call that times out may still have been billed
            try:
                proc = subprocess.run(
                    argv,
                    input=prompt,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    cwd=workdir,
                    env={**self._env, "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(int(max_output_tokens))},
                    timeout=self._timeout,
                )
            except subprocess.TimeoutExpired as exc:
                raise CLIError(f"claude call exceeded {self._timeout:g}s") from exc
            except OSError as exc:
                raise CLIError(f"cannot run {self._cli}: {exc}") from exc
        if proc.returncode != 0:
            # The CLI reports a failed call on stdout as JSON. Its own account of the failure goes in the message.
            try:
                told = json.loads(proc.stdout)
            except ValueError:
                told = None
            said = _cli_report(told) if isinstance(told, dict) else f"stdout {proc.stdout.strip()[:100]!r}"
            raise CLIError(
                f"claude exited {proc.returncode} [{said}]: {proc.stderr.strip()[:120]}",
                billed_usd=self._reported_cost(told) if isinstance(told, dict) else None,
            )
        try:
            data = json.loads(proc.stdout)
        except ValueError as exc:
            raise CLIError(f"claude printed no JSON result: stdout {proc.stdout.strip()[:100]!r}") from exc
        if not isinstance(data, dict):
            raise CLIError(f"claude printed JSON that is not an object: {proc.stdout.strip()[:100]!r}")
        return self._completion(data)

    def _version(self) -> str:
        try:
            proc = subprocess.run(
                [self._cli, "--version"], capture_output=True, text=True, encoding="utf-8", env=self._env, timeout=60
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return f"unavailable: {exc}"
        return proc.stdout.strip() or f"exit {proc.returncode}"

    def _completion(self, data: dict) -> Completion:
        try:
            return self._audited(data)
        except CLIError as exc:
            # The CLI billed a reply the wrapper refuses, so its own figure goes with the refusal.
            exc.billed_usd = self._reported_cost(data)
            raise

    def _reported_cost(self, data: dict) -> float | None:
        """What the CLI reports a call billed, for a reply the wrapper refuses: its total, or the main model's usage
        priced here, whichever is larger. None when the reply reports neither."""
        figures: list[float] = []
        if _is_money(data.get("total_cost_usd")):
            figures.append(float(data["total_cost_usd"]))
        record = data.get("modelUsage")
        if isinstance(record, dict) and isinstance(record.get(self.model), dict):
            main = record[self.model]
            try:
                usage = Usage(
                    input_tokens=int(main["inputTokens"]),
                    cache_write_tokens=int(main["cacheCreationInputTokens"]),
                    cache_read_tokens=int(main["cacheReadInputTokens"]),
                    output_tokens=int(main["outputTokens"]),
                )
            except (KeyError, TypeError, ValueError):
                usage = None
            if usage is not None:
                figures.append(cost_usd(self.model, usage))
        return max(figures) if figures else None

    def _audited(self, data: dict) -> Completion:
        told = _cli_report(data)
        if data.get("type") != "result" or data.get("subtype") != "success" or data.get("is_error") is not False:
            raise CLIError(f"claude returned {data.get('subtype')!r} (is_error={data.get('is_error')!r}) [{told}]")
        if data.get("num_turns") != 1:
            raise CLIError(f"expected one turn with tools off, got {data.get('num_turns')!r} [{told}]")
        if data.get("permission_denials"):
            raise CLIError(f"claude reported permission denials with tools off [{told}]")
        billed = data.get("modelUsage")
        if not isinstance(billed, dict) or self.model not in billed:
            raise CLIError(f"no billing record for {self.model} [{told}]")
        unknown = sorted(set(billed) - {self.model} - CLAUDE_AUX_MODELS)
        if unknown:
            raise CLIError(f"claude billed models outside the audit list: {unknown} [{told}]")
        total = data.get("total_cost_usd")
        text = data.get("result")
        if not _is_money(total) or not isinstance(text, str):
            raise CLIError(f"claude reported no usable total cost or no text result [{told}]")
        try:
            main = billed[self.model]
            usage = Usage(
                input_tokens=int(main["inputTokens"]),
                cache_write_tokens=int(main["cacheCreationInputTokens"]),
                cache_read_tokens=int(main["cacheReadInputTokens"]),
                output_tokens=int(main["outputTokens"]),
            )
            side = {name: float(row["costUSD"]) for name, row in billed.items() if name != self.model}
        except (KeyError, TypeError, ValueError) as exc:
            raise CLIError(f"claude billing record is missing a field: {exc} [{told}]") from exc
        with self._lock:
            for name in side:
                self.audit["aux_calls"][name] = self.audit["aux_calls"].get(name, 0) + 1
            self.audit["aux_cost_usd"] = round(self.audit["aux_cost_usd"] + sum(side.values()), 10)
        # The CLI's total is an API-equivalent figure with its own cache-write rates. The wrapper prices the same
        # usage from its table. The larger of the two is charged, so the cap never under-counts.
        cost = max(float(total), cost_usd(self.model, usage))
        return Completion(
            text=text,
            usage=usage,
            stop_reason=str(data.get("stop_reason") or "unknown"),
            cost_usd=cost,
        )


class DryRunAdapter(Adapter):
    """Plumbing only. Returns scripted JSON actions and fake usage, with no network.

    Every third final answer is deliberately wrong, so the checker and the
    admission gate both run. Results from this adapter are not evidence.
    """

    def __init__(self, model: str, answers: dict[str, str]) -> None:
        self.model = model
        self._answers = answers  # task key -> reference answer
        self._finals = 0

    def complete(
        self, messages: list[dict], *, max_output_tokens: int, task_key: str | None = None
    ) -> Completion:
        system = messages[0]["content"]
        saw_result = any(m["content"].startswith("TOOL_RESULT:") for m in messages)
        if "TOOLS: none" not in system and not saw_result:
            text = json.dumps({"action": "tool", "tool": "search", "args": {"query": "dry run", "limit": 3}})
        else:
            self._finals += 1
            expected = self._answers.get(task_key or "", "")
            answer = "WRONG" if self._finals % 3 == 0 else expected
            text = json.dumps({"action": "final", "answer": answer})
        prompt_chars = sum(len(m["content"]) for m in messages)
        usage = Usage(input_tokens=prompt_chars // 4, output_tokens=len(text) // 4 + 16)
        return Completion(text=text, usage=usage, stop_reason="end_turn")
