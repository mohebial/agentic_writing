"""
Claude backend adapter for the journal review system.

Implements the ReviewBackend protocol using the Anthropic SDK.
PDF manuscripts are base64-encoded and sent inline.
"""

from __future__ import annotations

import base64
import os
import sys
import time
from pathlib import Path
from typing import Any

try:
    import anthropic as _anthropic
    _SDK_OK = True
except ImportError:
    _anthropic = None  # type: ignore[assignment]
    _SDK_OK = False

from ..helpers import banner

# ── Configuration ─────────────────────────────────────────────────────────────

DEFAULT_MODEL = "claude-sonnet-4-20250514"
PDF_MIME      = "application/pdf"
MAX_TOKENS    = 16384

MODEL_FALLBACK_CHAIN = [
    "claude-sonnet-4-20250514",
    "claude-3-5-sonnet-20241022",
    "claude-3-5-haiku-20241022",
]

_529_RETRY_DELAYS = [15, 30, 60]
_429_RETRY_DELAYS = [60, 120]


# ── Backend ───────────────────────────────────────────────────────────────────

class ClaudeBackend:
    """Claude backend — base64 PDF, Anthropic streaming API."""

    name = "Claude"
    default_model = DEFAULT_MODEL

    def __init__(self) -> None:
        self._client: Any = None

    # -- Protocol methods ---------------------------------------------------

    def validate_startup(self) -> None:
        if not _SDK_OK:
            sys.exit(
                "Error: missing dependency 'anthropic'.\n"
                "Install it with: pip install anthropic"
            )
        if not os.environ.get("ANTHROPIC_API_KEY"):
            sys.exit(
                "Error: ANTHROPIC_API_KEY environment variable is not set.\n"
                "Export it with: export ANTHROPIC_API_KEY=sk-ant-..."
            )

    def init_client(self) -> None:
        self._client = _anthropic.Anthropic()

    def prepare_manuscript(self, pdf_path: str) -> dict[str, Any]:
        pdf = Path(pdf_path)
        pdf_base64 = base64.standard_b64encode(pdf.read_bytes()).decode("ascii")
        print(f"  Encoded {pdf.stat().st_size // 1024} KB → base64  OK\n")
        return {"pdf_base64": pdf_base64}

    def cleanup_manuscript(self, context: dict[str, Any]) -> None:
        pass  # Claude uses inline base64; nothing to clean up

    def build_message(
        self,
        prompt: str,
        manuscript_ref: str | None,
        manuscript_text: str | None,
    ) -> list[dict]:
        if manuscript_ref:
            return [
                {
                    "type": "document",
                    "source": {
                        "type": "base64",
                        "media_type": PDF_MIME,
                        "data": manuscript_ref,
                    },
                },
                {"type": "text", "text": prompt},
            ]
        combined = (
            f"## Manuscript (Revised)\n\n{manuscript_text}\n\n{prompt}"
            if manuscript_text else prompt
        )
        return [{"type": "text", "text": combined}]

    def stream_agent(
        self,
        model: str,
        system: str,
        message: Any,
        label: str,
    ) -> tuple[str, str]:
        """
        Stream a Claude response with retry and model fallback.

        - 529 overloaded: retry same model up to 3 times (15/30/60 s)
        - 429 rate limit: retry with 60/120 s backoff
        - Other errors: re-raise
        """
        models_to_try = [model] + [m for m in MODEL_FALLBACK_CHAIN if m != model]
        last_exc: Exception | None = None

        for attempt_model in models_to_try:
            if attempt_model != model:
                print(f"\n[Fallback] Switching → '{attempt_model}'\n")

            for retry_num in range(1 + len(_529_RETRY_DELAYS)):
                print(banner(f"{label}  [model: {attempt_model}]"))
                try:
                    return self._do_stream(attempt_model, system, message)

                except Exception as exc:  # noqa: BLE001
                    exc_str = str(exc)
                    status  = getattr(exc, "status_code", None)

                    is_overloaded = (
                        (_anthropic and isinstance(exc, _anthropic.OverloadedError))
                        or status == 529
                        or "529" in exc_str
                        or "overloaded" in exc_str.lower()
                    )
                    is_rate_limit = (
                        (_anthropic and isinstance(exc, _anthropic.RateLimitError))
                        or status == 429
                        or "429" in exc_str
                        or "rate_limit" in exc_str.lower()
                    )

                    if is_overloaded and retry_num < len(_529_RETRY_DELAYS):
                        wait = _529_RETRY_DELAYS[retry_num]
                        print(
                            f"\n[529] '{attempt_model}' is overloaded. "
                            f"Retrying in {wait} s… "
                            f"(attempt {retry_num + 1}/{len(_529_RETRY_DELAYS)})"
                        )
                        time.sleep(wait)
                        continue

                    if is_rate_limit:
                        for i, wait in enumerate(_429_RETRY_DELAYS):
                            print(
                                f"\n[429] Rate limit hit for '{attempt_model}'. "
                                f"Waiting {wait} s… (attempt {i + 1}/{len(_429_RETRY_DELAYS)})"
                            )
                            time.sleep(wait)
                            try:
                                return self._do_stream(attempt_model, system, message)
                            except Exception:
                                if i == len(_429_RETRY_DELAYS) - 1:
                                    raise
                        break

                    if is_overloaded:
                        more = attempt_model != models_to_try[-1]
                        print(
                            f"\n[Fallback] '{attempt_model}' still overloaded after retries."
                            + (" Trying next model…" if more else " No more fallbacks.")
                        )
                        last_exc = exc
                        break

                    raise

                break  # success path already returned; break retry loop

        raise RuntimeError(
            f"All models exhausted ({models_to_try}). Last: {last_exc}"
        ) from last_exc

    # -- Internal -----------------------------------------------------------

    def _do_stream(
        self,
        model: str,
        system: str,
        content: list[dict],
    ) -> tuple[str, str]:
        """Single streaming call — used by both the primary path and 429 retries."""
        collected: list[str] = []
        with self._client.messages.stream(
            model=model,
            system=system,
            messages=[{"role": "user", "content": content}],
            max_tokens=MAX_TOKENS,
            temperature=1.0,
        ) as stream:
            for text in stream.text_stream:
                print(text, end="", flush=True)
                collected.append(text)
        print("\n")
        return "".join(collected), model


# ── Factory ───────────────────────────────────────────────────────────────────

def create_backend() -> ClaudeBackend:
    return ClaudeBackend()
