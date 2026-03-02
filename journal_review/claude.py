#!/usr/bin/env python3
"""
Backward-compatible entry point for the Claude backend.

Delegates to the unified pipeline.  Preserves:
    python journal_review/claude.py manuscript.pdf
"""

from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__" and __package__ in (None, ""):
    _pkg_root = Path(__file__).resolve().parent.parent
    if str(_pkg_root) not in sys.path:
        sys.path.insert(0, str(_pkg_root))
    __package__ = "journal_review"

from .pipeline import main as _pipeline_main


def main() -> None:
    # Inject --backend claude so the unified parser picks the right backend.
    sys.argv.insert(1, "--backend")
    sys.argv.insert(2, "claude")
    _pipeline_main()


if __name__ == "__main__":
    main()
