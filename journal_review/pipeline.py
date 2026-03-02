"""
Unified orchestration pipeline and CLI for the journal review system.

Contains the shared two-round peer review workflow, utility functions,
and command-line interface.  Backend-specific logic is delegated to the
ReviewBackend protocol (see backend.py).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .backend import ReviewBackend, get_prompts
from .helpers import (
    banner,
    build_revised_text,
    convert_to_pdf,
    extract_author_revision,
    format_critiques,
    merge_challenge_addenda,
    parse_combined_critiques,
    parse_decision,
    RESPONSE_LETTER_START,
    RESPONSE_LETTER_END,
    REVISED_MANUSCRIPT_START,
    REVISED_MANUSCRIPT_END,
)


# ── Shared Utilities ─────────────────────────────────────────────────────────

def _save(log: list[str], output_path: str) -> None:
    """Write the review log to markdown and convert to PDF."""
    Path(output_path).write_text("\n".join(log), encoding="utf-8")
    print(f"Output saved → {output_path}")
    pdf_out = str(Path(output_path).with_suffix(".pdf"))
    if convert_to_pdf(output_path, pdf_out):
        print(f"PDF saved    → {pdf_out}\n")
    else:
        print("[PDF] Could not export PDF. Install with: pip install reportlab\n")


def _print_revision(
    sections: dict[str, str | None], rnd: int, decision: str,
) -> None:
    """Print an excerpt of the author's revision to the terminal."""
    print(banner(f"Author Output — Round {rnd} ({decision})", "─"))
    if sections.get("response_letter"):
        print("── Response to Reviewers ──\n")
        print(sections["response_letter"][:1000])
        if len(sections["response_letter"]) > 1000:
            print(f"\n[… {len(sections['response_letter']) - 1000} more chars — see output file …]\n")
        print()
    if sections.get("manuscript"):
        print("── Revised Manuscript (excerpt) ──\n")
        print(sections["manuscript"][:800])
        if len(sections["manuscript"]) > 800:
            print(f"\n[… {len(sections['manuscript']) - 800} more chars — see output file …]\n")
        print()


def _pick_pdf() -> str:
    """Open a tkinter file picker to select a PDF manuscript."""
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        title="Select PDF manuscript",
        filetypes=[("PDF files", "*.pdf"), ("All files", "*.*")],
    )
    root.destroy()
    if not path:
        sys.exit("No file selected. Exiting.")
    return path


# ── Orchestration ─────────────────────────────────────────────────────────────

def run(
    backend: ReviewBackend,
    pdf_path: str,
    model: str,
    output_path: str,
) -> None:
    """
    Run the full two-round peer review pipeline.

    Round 1: Review Panel → Challenge Pass → Editor Decision → Author Revision
    Round 2 (if needed): same sequence with final decision
    """
    prompts = get_prompts()
    backend.init_client()
    log: list[str] = []

    def record(heading: str, content: str, level: int = 3) -> None:
        log.append(f"{'#' * level} {heading}\n\n{content}\n")

    pdf = Path(pdf_path)
    if not pdf.exists():
        sys.exit(f"Error: file not found — {pdf_path}")

    print(banner(f"Preparing {pdf.name}  [model: {model}]", "═"))
    ms_context = backend.prepare_manuscript(pdf_path)
    # Extract the opaque reference for Round 1 (base64 string or file URI)
    manuscript_ref = ms_context.get("pdf_base64") or ms_context.get("file_uri")

    log.append(
        f"# Journal Peer Review ({backend.name}): {pdf.name}\n\nModel: `{model}`\n"
    )

    current_ref:     str | None = manuscript_ref
    current_text:    str | None = None
    prev_editor_out: str        = ""

    try:
        # ══════════════════════════════════════════════════════════════════════
        # ROUND 1
        # ══════════════════════════════════════════════════════════════════════
        print(banner("REVIEW ROUND 1 — Initial Submission", "═"))
        log.append("## Review Round 1 — Initial Submission\n")

        combined_out, model = backend.stream_agent(
            model, prompts["combined_reviewer"],
            backend.build_message(
                "Review the manuscript above. Produce all three reviewer critiques "
                "between their sentinel markers, following each role's instructions exactly.",
                manuscript_ref=current_ref, manuscript_text=current_text,
            ),
            "Review Panel (3 reviewers — combined)",
        )
        critiques = parse_combined_critiques(combined_out)
        for name, text in critiques.items():
            record(name, text)

        challenge_out, model = backend.stream_agent(
            model, prompts["challenge"],
            backend.build_message(
                "Below are three reviewer critiques of the same manuscript. "
                "Evaluate each for independence biases and produce addenda as instructed.\n\n"
                + format_critiques(critiques),
                manuscript_ref=current_ref, manuscript_text=current_text,
            ),
            "Independence Auditor — Challenge Pass",
        )
        critiques = merge_challenge_addenda(critiques, challenge_out)
        for name, text in critiques.items():
            if "### Independence Auditor" in text:
                record(f"{name} (with addendum)", text)
        critiques_text = format_critiques(critiques)

        editor_out, model = backend.stream_agent(
            model, prompts["editor"],
            backend.build_message(
                f"The following three peer-reviewer critiques were submitted for this manuscript.\n\n"
                f"{critiques_text}\n\n"
                "Synthesize these into an official editorial decision letter following "
                "your output format. This is Round 1; valid decisions are Accept, "
                "Minor Revision, or Major Revision.",
                manuscript_ref=current_ref, manuscript_text=current_text,
            ),
            "Editor — Decision Letter (Round 1)",
        )
        prev_editor_out = editor_out
        record("Editorial Decision Letter (Round 1)", editor_out)

        decision = parse_decision(editor_out)
        print(f"\n{'━'*72}\n  Editorial Decision (Round 1): {decision}\n{'━'*72}\n")
        log.append(f"**Editorial Decision (Round 1): {decision}**\n")

        if decision == "Accept":
            author_prompt = (
                "The editor has accepted your manuscript. Congratulations.\n\n"
                "Produce a final polished version. Apply only light copyediting, "
                "clarify any passages flagged by reviewers, and correct minor issues "
                "mentioned in the decision letter. No response letter is required.\n\n"
                f"Reviewer feedback for reference:\n{critiques_text}\n\n"
                f"Editorial Decision Letter:\n{editor_out}\n\n"
                f"Place the final manuscript between {REVISED_MANUSCRIPT_START} "
                f"and {REVISED_MANUSCRIPT_END}."
            )
        else:
            author_prompt = (
                "You have received the following reviewer critiques and editorial "
                "decision letter for your manuscript.\n\n"
                f"Reviewer Critiques:\n{critiques_text}\n\n"
                f"Editorial Decision Letter:\n{editor_out}\n\n"
                "Revise your manuscript accordingly and produce:\n"
                "  1. A point-by-point response letter.\n"
                "  2. A full revised manuscript.\n\n"
                f"  Response letter: {RESPONSE_LETTER_START} ... {RESPONSE_LETTER_END}\n"
                f"  Revised manuscript: {REVISED_MANUSCRIPT_START} ... {REVISED_MANUSCRIPT_END}"
            )

        author_out, model = backend.stream_agent(
            model, prompts["author"],
            backend.build_message(
                author_prompt,
                manuscript_ref=current_ref, manuscript_text=current_text,
            ),
            f"Author — {'Final Polish' if decision == 'Accept' else 'Revision (Round 1)'}",
        )
        record(
            f"Author — {'Final Polished Manuscript' if decision == 'Accept' else 'Response & Revised Manuscript (Round 1)'}",
            author_out,
        )

        sections = extract_author_revision(author_out)
        current_text = build_revised_text(sections, fallback=author_out)
        current_ref  = None   # Round 2 uses text, not the original PDF
        _print_revision(sections, rnd=1, decision=decision)

        if decision == "Accept":
            print(banner("✓ MANUSCRIPT ACCEPTED — Round 1", "═"))
            log.append(f"\n# Final Manuscript\n\n{current_text}\n")
            return

        # ══════════════════════════════════════════════════════════════════════
        # ROUND 2
        # ══════════════════════════════════════════════════════════════════════
        print(banner(f"REVIEW ROUND 2 — Revised Submission ({decision})", "═"))
        log.append(f"## Review Round 2 — Revised Submission ({decision})\n")

        combined_out_r2, model = backend.stream_agent(
            model, prompts["combined_reviewer"],
            backend.build_message(
                "Review the REVISED manuscript below. Produce all three reviewer "
                "critiques between their sentinel markers. Note that this is a "
                "revised submission — assess whether prior concerns were addressed.",
                manuscript_ref=None, manuscript_text=current_text,
            ),
            "Review Panel (Round 2 — 3 reviewers combined)",
        )
        critiques_r2 = parse_combined_critiques(combined_out_r2)
        for name, text in critiques_r2.items():
            record(f"{name} (Round 2)", text)

        challenge_out_r2, model = backend.stream_agent(
            model, prompts["challenge"],
            backend.build_message(
                "Below are three Round 2 reviewer critiques of a revised manuscript. "
                "Evaluate each for independence biases and produce addenda as instructed.\n\n"
                + format_critiques(critiques_r2),
                manuscript_ref=None, manuscript_text=current_text,
            ),
            "Independence Auditor — Challenge Pass (Round 2)",
        )
        critiques_r2 = merge_challenge_addenda(critiques_r2, challenge_out_r2)
        for name, text in critiques_r2.items():
            if "### Independence Auditor" in text:
                record(f"{name} (Round 2, with addendum)", text)
        critiques_text_r2 = format_critiques(critiques_r2)

        editor_out_r2, model = backend.stream_agent(
            model, prompts["editor"],
            backend.build_message(
                f"Round 1 Decision Letter (for context):\n{prev_editor_out}\n\n"
                f"Round 2 Reviewer Critiques:\n{critiques_text_r2}\n\n"
                "Synthesize into a final editorial decision letter. "
                "This is Round 2 (final); valid decisions are Accept, Minor Revision, or Reject.",
                manuscript_ref=None, manuscript_text=current_text,
            ),
            "Editor — Final Decision Letter (Round 2)",
        )
        record("Editorial Decision Letter (Round 2 — Final)", editor_out_r2)

        decision_r2 = parse_decision(editor_out_r2)
        print(f"\n{'━'*72}\n  Editorial Decision (Round 2 — Final): {decision_r2}\n{'━'*72}\n")
        log.append(f"**Editorial Decision (Round 2 — Final): {decision_r2}**\n")

        if decision_r2 == "Reject":
            author_prompt_r2 = (
                "The editor has rejected your manuscript after Round 2. "
                "Produce a fully revised version addressing all concerns, "
                "for future resubmission elsewhere.\n\n"
                f"Round 2 Reviewer Critiques:\n{critiques_text_r2}\n\n"
                f"Final Editorial Decision Letter:\n{editor_out_r2}\n\n"
                f"Place the final manuscript between {REVISED_MANUSCRIPT_START} "
                f"and {REVISED_MANUSCRIPT_END}. No response letter required."
            )
        else:
            author_prompt_r2 = (
                "You have received the final editorial decision.\n\n"
                f"Round 2 Reviewer Critiques:\n{critiques_text_r2}\n\n"
                f"Final Editorial Decision Letter:\n{editor_out_r2}\n\n"
                "Produce:\n"
                "  1. A point-by-point response letter for remaining concerns.\n"
                "  2. A final revised manuscript.\n\n"
                f"  Response letter: {RESPONSE_LETTER_START} ... {RESPONSE_LETTER_END}\n"
                f"  Final manuscript: {REVISED_MANUSCRIPT_START} ... {REVISED_MANUSCRIPT_END}"
            )

        author_out_r2, model = backend.stream_agent(
            model, prompts["author"],
            backend.build_message(
                author_prompt_r2,
                manuscript_ref=None, manuscript_text=current_text,
            ),
            f"Author — Final Version (Round 2 — {decision_r2})",
        )
        record(f"Author — Final Version (Round 2 — {decision_r2})", author_out_r2)

        sections_r2 = extract_author_revision(author_out_r2)
        final_text  = build_revised_text(sections_r2, fallback=author_out_r2)
        _print_revision(sections_r2, rnd=2, decision=decision_r2)
        log.append(f"\n# Final Manuscript (after Round 2)\n\n{final_text}\n")

        if decision_r2 in ("Accept", "Minor Revision"):
            print(banner(
                f"✓ MANUSCRIPT {'ACCEPTED' if decision_r2 == 'Accept' else 'CONDITIONALLY ACCEPTED'} — Round 2",
                "═",
            ))
        else:
            print(banner("✗ MANUSCRIPT REJECTED — Final version saved for resubmission", "═"))

    finally:
        backend.cleanup_manuscript(ms_context)
        _save(log, output_path)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    """Unified CLI entry point for all backends."""
    parser = argparse.ArgumentParser(
        description="Multi-Agent Journal Peer Review",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  %(prog)s                                      # opens file picker\n"
            "  %(prog)s manuscript.pdf                       # review (default: gemini)\n"
            "  %(prog)s manuscript.pdf --backend claude\n"
            "  %(prog)s manuscript.pdf --model gemini-2.5-flash\n"
            "  %(prog)s manuscript.pdf --backend claude --model claude-opus-4-20250514"
        ),
    )
    parser.add_argument("pdf", nargs="?", help="PDF manuscript (omit to open file picker)")
    parser.add_argument(
        "--backend", "-b", choices=["gemini", "claude"],
        default="gemini", help="AI backend to use (default: gemini)",
    )
    parser.add_argument(
        "--model", "-m", default=None,
        help="Model name (default: backend's default model)",
    )
    parser.add_argument(
        "--output", "-o", metavar="FILE",
        help="Output markdown file (default: <pdf_stem>_peer_review.md)",
    )
    args = parser.parse_args()

    from .backends import get_backend

    backend = get_backend(args.backend)
    backend.validate_startup()

    model = args.model or backend.default_model
    pdf_path = str(Path(args.pdf or _pick_pdf()).resolve())
    output_path = (
        str(Path(args.output).resolve()) if args.output
        else str(Path(pdf_path).parent / f"{Path(pdf_path).stem}_peer_review.md")
    )
    run(backend, pdf_path, model, output_path)
