"""
Gemini backend adapter for the journal review system.

Implements the ReviewBackend protocol using the Google GenAI SDK.
PDF manuscripts are uploaded to Gemini servers and referenced by URI.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

try:
    from google import genai
    from google.genai import types
    _SDK_OK = True
except ImportError:
    genai = types = None  # type: ignore[assignment]
    _SDK_OK = False

from ..helpers import banner

# ── Configuration ─────────────────────────────────────────────────────────────

DEFAULT_MODEL = "gemini-2.0-flash"
PDF_MIME      = "application/pdf"

MODEL_FALLBACK_CHAIN = [
    "gemini-2.0-flash",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite-preview-06-17",
]

_503_RETRY_DELAYS = [15, 30, 60]


# ── Backend ───────────────────────────────────────────────────────────────────

class GeminiBackend:
    """Gemini backend — remote file upload, Google GenAI streaming API."""

    name = "Gemini"
    default_model = DEFAULT_MODEL

    def __init__(self) -> None:
        self._client: Any = None

    # -- Protocol methods ---------------------------------------------------

    def validate_startup(self) -> None:
        if not _SDK_OK:
            sys.exit(
                "Error: missing dependency 'google-genai'.\n"
                "Install it with: pip install google-genai"
            )
        if not os.environ.get("GEMINI_API_KEY"):
            sys.exit(
                "Error: GEMINI_API_KEY environment variable is not set.\n"
                "Export it with: export GEMINI_API_KEY=AIza..."
            )

    def init_client(self) -> None:
        self._client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    def prepare_manuscript(self, pdf_path: str) -> dict[str, Any]:
        pdf = Path(pdf_path)
        uploaded = self._client.files.upload(
            file=pdf_path,
            config=types.UploadFileConfig(
                mime_type=PDF_MIME, display_name=pdf.name,
            ),
        )
        print(f"  Uploaded → {uploaded.uri}\n")
        return {"file_uri": uploaded.uri, "file_name": uploaded.name}

    def cleanup_manuscript(self, context: dict[str, Any]) -> None:
        try:
            self._client.files.delete(name=context["file_name"])
            print(f"\nCleaned up remote file: {context['file_name']}")
        except Exception:
            pass

    def build_message(
        self,
        prompt: str,
        manuscript_ref: str | None,
        manuscript_text: str | None,
    ) -> list[Any]:
        if manuscript_ref:
            return [
                types.Part.from_uri(file_uri=manuscript_ref, mime_type=PDF_MIME),
                types.Part.from_text(text=prompt),
            ]
        combined = (
            f"## Manuscript (Revised)\n\n{manuscript_text}\n\n{prompt}"
            if manuscript_text else prompt
        )
        return [types.Part.from_text(text=combined)]

    def stream_agent(
        self,
        model: str,
        system: str,
        message: Any,
        label: str,
    ) -> tuple[str, str]:
        """
        Stream a Gemini response with retry and model fallback.

        - 503 UNAVAILABLE: retry same model up to 3 times (15/30/60 s)
        - 429 RESOURCE_EXHAUSTED: raise immediately (daily quota shared)
        - Other errors: re-raise
        """
        models_to_try = [model] + [m for m in MODEL_FALLBACK_CHAIN if m != model]
        last_exc: Exception | None = None

        for attempt_model in models_to_try:
            if attempt_model != model:
                print(f"\n[Fallback] Switching → '{attempt_model}'\n")

            for retry_num in range(1 + len(_503_RETRY_DELAYS)):
                print(banner(f"{label}  [model: {attempt_model}]"))
                collected: list[str] = []
                try:
                    config = types.GenerateContentConfig(
                        system_instruction=system,
                        temperature=1.0,
                    )
                    for chunk in self._client.models.generate_content_stream(
                        model=attempt_model,
                        contents=[types.Content(parts=message, role="user")],
                        config=config,
                    ):
                        if chunk.text:
                            print(chunk.text, end="", flush=True)
                            collected.append(chunk.text)
                    print("\n")
                    return "".join(collected), attempt_model

                except Exception as exc:  # noqa: BLE001
                    exc_str = str(exc)
                    status  = getattr(exc, "status_code", None)
                    is_503  = status == 503 or "503" in exc_str or "UNAVAILABLE" in exc_str
                    is_429  = status == 429 or "429" in exc_str or "RESOURCE_EXHAUSTED" in exc_str

                    if is_503 and retry_num < len(_503_RETRY_DELAYS):
                        wait = _503_RETRY_DELAYS[retry_num]
                        print(
                            f"\n[503] '{attempt_model}' is under high demand. "
                            f"Retrying in {wait} s… "
                            f"(attempt {retry_num + 1}/{len(_503_RETRY_DELAYS)})"
                        )
                        time.sleep(wait)
                        continue

                    if is_429:
                        print(
                            f"\n[429] Daily request quota exhausted for '{attempt_model}'.\n"
                            "All free-tier models share the same RPD quota — "
                            "no point trying fallbacks.\n"
                            "Wait until tomorrow or upgrade your API plan."
                        )
                        raise RuntimeError(
                            f"Daily quota exhausted (429). Model: {attempt_model}."
                        ) from exc

                    if is_503:
                        more = attempt_model != models_to_try[-1]
                        print(
                            f"\n[Fallback] '{attempt_model}' still unavailable after retries."
                            + (" Trying next model…" if more else " No more fallbacks.")
                        )
                        last_exc = exc
                        break

                    raise

                break  # success path already returned; break retry loop

        raise RuntimeError(
            f"All models exhausted ({models_to_try}). Last: {last_exc}"
        ) from last_exc


# ── Factory ───────────────────────────────────────────────────────────────────

def create_backend() -> GeminiBackend:
    return GeminiBackend()
