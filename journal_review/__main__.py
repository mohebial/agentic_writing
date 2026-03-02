#!/usr/bin/env python3
"""
Entry point for ``python -m journal_review``.

Usage:
    python -m journal_review manuscript.pdf --backend gemini
    python -m journal_review manuscript.pdf --backend claude
    python -m journal_review manuscript.pdf --backend claude --model claude-opus-4-20250514
"""

from journal_review.pipeline import main

if __name__ == "__main__":
    main()
