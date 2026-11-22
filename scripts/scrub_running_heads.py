#!/usr/bin/env python3
"""Remove PDF running heads and page numbers and re-flow paragraphs.

Page-furniture lines are detected from one or more running titles (the book
title and/or a repeated chapter head). A removed header marks a page break:
the next body line is joined back onto the previous sentence instead of
starting a new paragraph. Blank lines remain the only paragraph separators.
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

PAGE_NUMBER_RE = re.compile(
    r"^[\(\[]?\s*(?:\d{1,4}|[ivxlcdm]{1,8})\s*[\)\].:]?$", re.IGNORECASE
)
CHAPTER_RE = re.compile(
    r"^(?:chapter|book|part|section|canto|act|scene)\b", re.IGNORECASE
)
ROMAN_HEAD_RE = re.compile(r"^(?:[IVXLCDM]+\.?\s+)?[A-Z][A-Z0-9 ,'’\-—:;!?&]+$")


def title_pattern(title: str) -> re.Pattern[str]:
    compact = re.sub(r"\s+", " ", title.strip())
    escaped = re.escape(compact).replace(r"\ ", r"\s+")
    # OCR page numbers can be garbled (jO, |H, t6l), so allow a short
    # non-space token before the title. Optional page number after it.
    return re.compile(
        rf"^\s*(?:\S{{1,8}}\s+){{0,3}}(?:{escaped})\s*(?:\S{{1,6}})?\s*$"
    )


def inline_title_pattern(title: str) -> re.Pattern[str]:
    compact = re.sub(r"\s+", " ", title.strip())
    escaped = re.escape(compact).replace(r"\ ", r"\s+")
    return re.compile(rf"^\s*(?:\S{{1,8}}\s+)?(?:{escaped})\s+")


def is_heading(line: str) -> bool:
    stripped = line.strip()
    if not stripped or len(stripped) > 90:
        return False
    if CHAPTER_RE.match(stripped):
        return True
    letters = [ch for ch in stripped if ch.isalpha()]
    if len(letters) < 4:
        return False
    if stripped.isupper() and len(stripped.split()) <= 12:
        return True
    return False


def scrub(text: str, titles: list[str], *, indent_paragraphs: bool = False) -> str:
    full_res = [title_pattern(t) for t in titles]
    inline_res = [inline_title_pattern(t) for t in titles]
    paragraphs: list[str] = []
    current: list[str] = []
    join_next = False

    def flush() -> None:
        nonlocal current
        if current:
            joined = " ".join(current)
            joined = re.sub(r"\s+", " ", joined).strip()
            if joined:
                paragraphs.append(joined)
            current = []

    for raw in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = raw.replace("\u00ad", "").replace("\u00a0", " ").rstrip()
        stripped = line.strip()
        if not stripped:
            flush()
            # Do not clear join_next: a running head is often surrounded by
            # blank lines, and the body line after them still continues the
            # sentence that the head interrupted.
            continue

        if PAGE_NUMBER_RE.match(stripped):
            join_next = True
            continue

        matched_full = any(rx.match(stripped) for rx in full_res)
        if matched_full:
            join_next = True
            continue

        replaced_inline = False
        for rx in inline_res:
            if rx.match(stripped):
                stripped = rx.sub("", stripped, count=1).strip()
                replaced_inline = True
                break
        if replaced_inline and not stripped:
            join_next = True
            continue

        if is_heading(stripped):
            flush()
            paragraphs.append(stripped)
            join_next = False
            continue

        if join_next and paragraphs:
            # A page break fell here: append to the previous paragraph.
            current = [paragraphs.pop()]
            if current[0].endswith("-"):
                current[0] = current[0][:-1] + stripped
            else:
                current[0] = current[0] + " " + stripped
            join_next = False
            continue

        if indent_paragraphs and raw[:1] in {" ", "\t"} and current:
            flush()

        current.append(stripped)

    flush()
    return "\n\n".join(paragraphs) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--title", action="append", required=True, help="Running head to remove (repeatable)")
    parser.add_argument("--backup", action="store_true", help="Write <input>.bak_pageclean once")
    parser.add_argument("--indent-paragraphs", action="store_true", help="Treat 2+ leading spaces as a paragraph start")
    args = parser.parse_args()

    if args.backup and args.input.exists():
        backup = args.input.with_suffix(args.input.suffix + ".bak_pageclean")
        if not backup.exists():
            shutil.copy2(args.input, backup)

    text = args.input.read_text(encoding="utf-8-sig", errors="replace")
    cleaned = scrub(text, args.title, indent_paragraphs=args.indent_paragraphs)
    args.output.write_text(cleaned, encoding="utf-8")
    print(
        f"wrote {args.output} ({len(cleaned.split())} words, "
        f"{cleaned.count(chr(10) * 2)} paragraph breaks)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
