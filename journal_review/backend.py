"""
Backend protocol and shared prompt cache for the journal review system.

Defines the contract that every AI backend must satisfy, plus a lazy
prompt cache that replaces the eager module-level loading.
"""

from __future__ import annotations

import functools
from typing import Any, Protocol


class ReviewBackend(Protocol):
    """Contract that every AI backend must satisfy."""

    name: str
    default_model: str

    def validate_startup(self) -> None:
        """Check SDK installed + API key present.  Call sys.exit on failure."""
        ...

    def init_client(self) -> None:
        """Initialise the SDK client.  Called once before the pipeline starts."""
        ...

    def prepare_manuscript(self, pdf_path: str) -> dict[str, Any]:
        """
        Backend-specific manuscript preparation.

        Returns a context dict with keys the backend needs later, e.g.:
          Claude:  {"pdf_base64": "..."}
          Gemini:  {"file_uri": "...", "file_name": "..."}
        """
        ...

    def cleanup_manuscript(self, context: dict[str, Any]) -> None:
        """Optional cleanup after pipeline completes (e.g. Gemini file deletion)."""
        ...

    def build_message(
        self,
        prompt: str,
        manuscript_ref: str | None,
        manuscript_text: str | None,
    ) -> Any:
        """
        Build the SDK-specific message payload.

        manuscript_ref:  opaque reference (base64 string or file URI)
        manuscript_text: revised manuscript text (Round 2+)
        """
        ...

    def stream_agent(
        self,
        model: str,
        system: str,
        message: Any,
        label: str,
    ) -> tuple[str, str]:
        """
        Stream a response from the model.

        Returns (full_text, model_used).
        Handles retries, fallbacks, and error recovery internally.
        """
        ...


@functools.lru_cache(maxsize=1)
def get_prompts() -> dict[str, str]:
    """
    Lazy-load all system prompts exactly once, on first access.

    Replaces the module-level eager loading that previously occurred
    at import time in both backend files.
    """
    from .helpers import (
        build_challenge_system,
        build_combined_reviewer_system,
        load_prompt,
    )

    return {
        "combined_reviewer": build_combined_reviewer_system(),
        "challenge": build_challenge_system(),
        "editor": load_prompt("editor"),
        "author": load_prompt("author"),
    }
