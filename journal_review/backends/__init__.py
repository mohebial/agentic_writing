"""Backend registry for the journal review system."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..backend import ReviewBackend

_BACKENDS = {
    "claude": ".claude",
    "gemini": ".gemini",
}


def get_backend(name: str) -> "ReviewBackend":
    """Lazily import and instantiate a backend by name."""
    if name not in _BACKENDS:
        raise ValueError(
            f"Unknown backend: {name!r}. Choose from: {list(_BACKENDS)}"
        )

    import importlib

    module = importlib.import_module(_BACKENDS[name], package=__package__)
    return module.create_backend()
