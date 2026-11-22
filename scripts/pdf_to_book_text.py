#!/usr/bin/env python3
"""Extract a clean TTS manuscript from a text-layer PDF.

Uses PyMuPDF's block layout (one block is usually one paragraph), drops page
numbers and running heads, repairs the common ligature PUA codepoints, and
dehyphenates line breaks.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import fitz

LIGATURES = {
    "\ue027": "fi",
    "\ue016": "ff",
    "\ue028": "fl",
    "\ue019": "ffi",
    "\ue021": "ffl",
    "\ue00a": "fi",
    "\ue00b": "fl",
    "\ue046": "fir",
    "\ue047": "fl",
    "\ue008": "ffi",
    "\ue04e": "ff",
    "\ue050": "C",
    "\ue070": "é",
    "\ue071": "",
    "ɹ": "fi",
    "ɻ": "fl",
    "ʃ": "ff",
    "ɽ": "ffi",
    "ʀ": "ff",
}
PAGE_NUMBER_RE = re.compile(
    r"^[\(\[]?\s*(?:\d{1,4}|[ivxlcdm]{1,10})\s*[\)\].:]?$", re.IGNORECASE
)


def repair(text: str) -> str:
    for bad, good in LIGATURES.items():
        text = text.replace(bad, good)
    # Drop any remaining private-use glyphs.
    text = "".join(ch if not (0xE000 <= ord(ch) <= 0xF8FF) else "" for ch in text)
    text = text.replace("\u00ad", "").replace("\u00a0", " ")
    # Footnote/reference stars are not spoken.
    text = re.sub(r"(?:(?<=\s)|^)\*+(?=\s|$)", "", text)
    return text


def join_block(lines: list[str]) -> str:
    out: list[str] = []
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if not out:
            out.append(line)
            continue
        prev = out[-1]
        if prev.endswith("-") and len(prev) > 1 and line[:1].islower():
            out[-1] = prev[:-1] + line
        else:
            out[-1] = prev + " " + line
    return re.sub(r"\s+", " ", " ".join(out)).strip()


def block_paragraphs(block_text: str, *, split_short: bool) -> list[str]:
    lines = [line for line in block_text.splitlines() if line.strip()]
    if not lines:
        return []
    if split_short and len(lines) <= 3 and all(len(line.strip()) < 70 for line in lines):
        return [repair(line.strip()) for line in lines]
    joined = repair(join_block(lines))
    return [joined] if joined else []


def dict_block_text(block: dict) -> tuple[str, float | None]:
    lines: list[str] = []
    sizes: list[float] = []
    for line in block.get("lines", []):
        parts: list[str] = []
        for span in line.get("spans", []):
            parts.append(span.get("text", ""))
            if span.get("size"):
                sizes.append(float(span["size"]))
        line_text = "".join(parts).strip()
        if line_text:
            lines.append(line_text)
    average = sum(sizes) / len(sizes) if sizes else None
    return "\n".join(lines), average


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start-page", type=int, required=True, help="1-based, inclusive")
    parser.add_argument("--end-page", type=int, required=True, help="1-based, inclusive")
    parser.add_argument("--drop-line", action="append", default=[], help="Exact line to drop everywhere")
    parser.add_argument("--running-head", action="append", default=[], help="Drop all but the first occurrence of this line")
    parser.add_argument("--drop-regex", action="append", default=[], help="Regex line to drop")
    parser.add_argument("--split-short-blocks", action="store_true")
    parser.add_argument("--min-font-size", type=float, default=0.0, help="Drop blocks smaller than this average font size (footnotes)")
    parser.add_argument("--drop-bracket-numbers", action="store_true", help="Drop blocks that are only [12]")
    args = parser.parse_args()

    drop_exact = {line.strip().lower() for line in args.drop_line}
    running_heads = {line.strip().lower() for line in args.running_head}
    seen_running_heads: set[str] = set()
    drop_res = [re.compile(rx, re.IGNORECASE) for rx in args.drop_regex]
    doc = fitz.open(args.pdf)
    paragraphs: list[str] = []
    for page_index in range(args.start_page - 1, args.end_page):
        page = doc[page_index]
        for block in page.get_text("dict")["blocks"]:
            if block.get("type") != 0:
                continue
            block_text, font_size = dict_block_text(block)
            if not block_text:
                continue
            if args.min_font_size and font_size is not None and font_size < args.min_font_size:
                continue
            if args.drop_bracket_numbers and re.fullmatch(r"\[\d{1,4}\]", block_text.strip()):
                continue
            kept_lines: list[str] = []
            for line in block_text.splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                if PAGE_NUMBER_RE.match(stripped):
                    continue
                if stripped.lower() in drop_exact:
                    continue
                if stripped.lower() in running_heads:
                    key = stripped.lower()
                    if key in seen_running_heads:
                        continue
                    seen_running_heads.add(key)
                if any(rx.match(stripped) for rx in drop_res):
                    continue
                kept_lines.append(stripped)
            if not kept_lines:
                continue
            paragraphs.extend(
                block_paragraphs(
                    "\n".join(kept_lines),
                    split_short=args.split_short_blocks,
                )
            )
    text = "\n\n".join(paragraphs)
    text = re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"
    args.out.write_text(text, encoding="utf-8")
    print(f"wrote {args.out} ({len(text.split())} words, {text.count(chr(10)*2)} paragraphs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
