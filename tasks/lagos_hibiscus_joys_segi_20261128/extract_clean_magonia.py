#!/usr/bin/env python3
"""Re-extract and clean Passport to Magonia using PDF layout + macOS Vision OCR."""

from __future__ import annotations

import json
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

import fitz

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PDF = Path("/tmp/passportToMagonia.pdf")
DEFAULT_VISION = Path(
    "/Users/ruwodda/.gemini/antigravity-cli/brain/93bb7c76-72cf-43f8-84a7-a18eac73c430/scratch/magonia_vision.json"
)
OUT_TXT = REPO_ROOT / "library" / "passportToMagonia" / "passportToMagonia.txt"

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import make_autoscroll_video as mav
from textChunkingAdapter import WebTTSChunker

HEADING_TITLES = {
    9: ("Part One: Foreword to the 2014 Edition", None),
    13: ("Part Two: Preface", None),
    17: ("Chapter One: Visions of a Parallel World", None),
    37: ("Chapter Two: The Good People", None),
    63: ("Chapter Three: The Secret Commonwealth", None),
    97: ("Chapter Four: To Magonia and Back", None),
    137: ("Chapter Five: Nurslings of Immortality", None),
    169: ("Part Three: Appendix — A Century of UFO Landings", "(1868-1968)"),
}

# Exact fixes for missing 3-line initial drop-caps on chapter/section openers.
OPENER_DROP_CAPS = [
    (re.compile(r"^RITTEN IN Paris\b"), "WRITTEN IN Paris"),
    (re.compile(r"^HIS BOOK is\b"), "THIS BOOK is"),
    (re.compile(r"^N JUNE 15, 1952\b"), "ON JUNE 15, 1952"),
    (re.compile(r"^WAS an unusual day\b"), "IT WAS an unusual day"),
    (re.compile(r"^To TELETYPE message\b"), "THE TELETYPE message"),
    (re.compile(r"^HE MIND of Private\b"), "THE MIND of Private"),
    (re.compile(r"^HEY SPEAK all\b"), "THEY SPEAK all"),
    (re.compile(r"^O COMPILE a catalogue\b"), "TO COMPILE a catalogue"),
]

# Compound prefixes that genuinely retain a hyphen when wrapped at line end.
ALWAYS_HYPHEN_PREFIXES = {
    "anti", "non", "pseudo", "self", "semi", "well",
    "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    "two", "three", "four", "five", "six", "seven", "eight", "nine",
}

ALWAYS_HYPHEN_SUFFIXES = {
    "year", "years", "old", "shaped", "eyed", "colored", "coloured",
    "known", "like", "born", "speaking", "wide", "handed",
}


def group_rows_by_y(items: list[tuple[float, float, float, float, str]], y_tol: float = 0.010) -> list[tuple[float, float, float, float, str]]:
    """Cluster slightly tilted scan lines into horizontal rows ordered left-to-right."""
    if not items:
        return []
    by_y = sorted(items, key=lambda r: r[0])
    clusters: list[list[tuple[float, float, float, float, str]]] = []
    for row in by_y:
        if not clusters or (row[0] - clusters[-1][0][0]) > y_tol:
            clusters.append([row])
        else:
            clusters[-1].append(row)
    merged: list[tuple[float, float, float, float, str]] = []
    for cluster in clusters:
        ordered = sorted(cluster, key=lambda r: r[1])
        merged.append((
            sum(r[0] for r in ordered) / len(ordered),
            ordered[0][1],
            max(r[2] for r in ordered),
            max(r[3] for r in ordered),
            " ".join(r[4] for r in ordered),
        ))
    return merged


def repair_inline_ocr(text: str) -> str:
    text = text.replace("\xa0", " ").replace("\u200b", "")
    # Common Abbyy ligature / glyph misreads confirmed in Magonia PDF
    text = re.sub(r"(?<!\S)[\|{](?!\S)", "I", text)
    text = re.sub(r"(?<=\s)[\|{](?=[,\.;:!\?])", "I", text)
    text = re.sub(r"^[\|{](?=\s)", "I", text)
    text = re.sub(r"\b1\s+(had|have|was|am|did|saw|could|would|should|quoted|felt)\b", r"I \1", text)
    text = text.replace("\\utiner", "lutiner").replace("\\utin", "lutin")
    text = re.sub(r"^\s*~\s*", "", text)
    text = text.replace("…°", "...").replace("...°", "...")
    # Frequent kerned 'of+word' / 'if+those' / 'a+word' splits missed by Abbyy
    text = re.sub(r"\bofa\b", "of a", text)
    text = re.sub(r"\bofthe\b", "of the", text)
    text = re.sub(r"\bofall\b", "of all", text)
    text = re.sub(r"\bofits\b", "of its", text)
    text = re.sub(r"\bofred\b", "of red", text)
    text = re.sub(r"\bofaccuracy\b", "of accuracy", text)
    text = re.sub(r"\bofany\b", "of any", text)
    text = re.sub(r"\bofthose\b", "of those", text)
    text = re.sub(r"\bifthose\b", "if those", text)
    text = re.sub(r"\basomewhat\b", "a somewhat", text)
    text = re.sub(r"\bawider\b", "a wider", text)
    text = text.replace("Zhe Science of Fairy", "The Science of Fairy")
    text = re.sub(r"\bJnside\b", "Inside", text)
    return re.sub(r"\s+", " ", text).strip()


def merge_fitz_and_vision_tokens(fitz_line: str, vis_line: str) -> str:
    """Use Vision to split any kerned merged tokens in clean fitz prose."""
    fitz_line = repair_inline_ocr(fitz_line)
    vis_line = re.sub(r"\s+", " ", vis_line).strip()
    if not vis_line:
        return fitz_line
    f_tokens = fitz_line.split(" ")
    v_tokens = vis_line.split(" ")
    if len(v_tokens) <= len(f_tokens):
        return fitz_line
    out: list[str] = []
    vi = 0
    for ft in f_tokens:
        if vi + 1 < len(v_tokens):
            merged2 = v_tokens[vi] + v_tokens[vi + 1]
            if len(ft) >= 4 and re.sub(r"[^a-z]", "", ft.lower()) == re.sub(r"[^a-z]", "", merged2.lower()):
                out.append(v_tokens[vi])
                out.append(v_tokens[vi + 1])
                vi += 2
                continue
        out.append(ft)
        if vi < len(v_tokens) and SequenceMatcher(None, ft.lower(), v_tokens[vi].lower()).ratio() >= 0.45:
            vi += 1
        else:
            for look in (1, 2):
                if vi + look < len(v_tokens) and SequenceMatcher(None, ft.lower(), v_tokens[vi + look].lower()).ratio() >= 0.65:
                    vi += look + 1
                    break
            else:
                vi += 1
    return " ".join(out)


def join_wrapped_lines(lines: list[str]) -> str:
    if not lines:
        return ""
    acc = lines[0].strip()
    for nxt in lines[1:]:
        nxt = nxt.strip()
        if not nxt:
            continue
        m = re.search(r"([A-Za-z]+)-$", acc)
        if m and re.match(r"^[a-z]", nxt):
            prefix = m.group(1)
            first_word_m = re.match(r"^([a-z]+)(.*)$", nxt)
            assert first_word_m is not None
            suffix, rest = first_word_m.group(1), first_word_m.group(2)
            if prefix.lower() in ALWAYS_HYPHEN_PREFIXES or suffix.lower() in ALWAYS_HYPHEN_SUFFIXES:
                acc = acc + nxt
            else:
                acc = acc[: -len(prefix) - 1] + prefix + suffix + rest
        else:
            acc = f"{acc} {nxt}"
    return re.sub(r"\s+", " ", acc).strip()


def is_all_caps_heading(text: str) -> bool:
    clean = text.strip()
    if len(clean) < 4 or len(clean.split()) > 10:
        return False
    return clean.upper() == clean and any(c.isalpha() for c in clean)


def extract_narrative_paragraphs(doc: fitz.Document, vis: dict) -> list[tuple[bool, str]]:
    """Extract Foreword, Preface, Ch 1-5, and Appendix Essay from P9..176."""
    paragraphs: list[tuple[bool, str]] = []
    current_lines: list[str] = []

    def flush_para(is_heading: bool = False) -> None:
        nonlocal current_lines
        if not current_lines:
            return
        text = join_wrapped_lines(current_lines)
        current_lines = []
        if text:
            paragraphs.append((is_heading, text))

    for p in range(9, 177):
        v_raw = [
            (o["y0"], o["x0"], o["x1"], o["y1"], o["text"].strip())
            for o in vis.get(str(p), [])
            if o["y0"] >= 0.048 and (p != 176 or o["y0"] < 0.68) and o["text"].strip()
        ]
        v_rows = group_rows_by_y(v_raw, y_tol=0.011)
        if len(v_rows) <= 1 and p not in HEADING_TITLES:
            continue

        page = doc[p - 1]
        pw, ph = page.rect.width, page.rect.height

        raw_fitz = []
        footnote_y_cutoff = 1.0
        for b in page.get_text("dict")["blocks"]:
            for l in b.get("lines", []):
                t = "".join(s["text"] for s in l["spans"]).strip()
                if not t:
                    continue
                x0, y0, x1, y1 = l["bbox"]
                nx0, ny0, nx1, ny1 = x0 / pw, y0 / ph, x1 / pw, y1 / ph
                if ny0 < 0.048 or (p == 176 and ny0 >= 0.68):
                    continue
                if ny0 >= 0.86 and t.startswith("*"):
                    footnote_y_cutoff = min(footnote_y_cutoff, ny0 - 0.005)
                raw_fitz.append((ny0, nx0, nx1, ny1, t))

        raw_fitz = [r for r in raw_fitz if r[0] < footnote_y_cutoff]
        fitz_rows = group_rows_by_y(raw_fitz, y_tol=0.009)

        if p in HEADING_TITLES:
            flush_para()
            heading, sub = HEADING_TITLES[p]
            paragraphs.append((True, heading))
            if sub:
                paragraphs.append((False, sub))

        left_xs = [fr[1] for fr in fitz_rows if len(fr[4]) >= 25 and fr[1] < 0.20]
        page_left = min(left_xs) if left_xs else 0.06
        dys = [fitz_rows[i][0] - fitz_rows[i - 1][0] for i in range(1, len(fitz_rows)) if 0.012 <= (fitz_rows[i][0] - fitz_rows[i - 1][0]) <= 0.035]
        med_dy = sorted(dys)[len(dys) // 2] if dys else 0.021

        prev_y: float | None = None
        for fy0, fx0, fx1, fy1, f_raw in fitz_rows:
            if p in HEADING_TITLES and fy0 < 0.21:
                up = f_raw.upper()
                if any(
                    k in up
                    for k in (
                        "FOREWORD", "PREFACE", "PREERACE", "CHAPTER", "APPENDIX",
                        "VISTONS", "VISIONS", "PARALLEL", "PEI", "CIEL",
                        "GOOD PEOPLE", "JEBEL", "COMMONWEALTH", "MAGONIA",
                        "NURSLINGS", "CENTURY OF UFO", "(1868",
                    )
                ):
                    continue

            f_clean = re.sub(r"^(?:\[:|‘<9|<9)\s*", "", f_raw.strip())
            if not f_clean:
                continue
            if re.fullmatch(r"\d{1,3}", f_clean):
                continue

            # Match nearest Vision row
            matched_v = [vr for vr in v_rows if abs(vr[0] - fy0) <= 0.016]
            v_match = min(matched_v, key=lambda vr: abs(vr[0] - fy0)) if matched_v else None
            v_text = v_match[4] if v_match else ""

            # Author signatures on Foreword/Preface
            if v_text.strip() == "JACQUES VALLEE, 2014":
                flush_para()
                paragraphs.append((False, "Jacques Vallee, 2014"))
                prev_y = fy0
                continue
            if v_text.strip() == "JACQUES VALLEE":
                flush_para()
                paragraphs.append((False, "Jacques Vallee"))
                prev_y = fy0
                continue

            # Vision-backed ALL-CAPS section subheadings (never chapter-split words like 'chapter')
            if v_text and is_all_caps_heading(v_text) and not re.match(r"^(THE TELETYPE|WAS |RITTEN |HIS |N JUNE|HE MIND|HEY SPEAK|O COMPILE)", v_text):
                flush_para()
                paragraphs.append((False, v_text.title()))
                prev_y = fy0
                continue

            line_text = merge_fitz_and_vision_tokens(f_clean, v_text)
            for pat, repl in OPENER_DROP_CAPS:
                if pat.search(line_text):
                    line_text = pat.sub(repl, line_text)
                    break

            if not line_text or re.fullmatch(r"[\W_]{1,4}", line_text):
                continue

            is_opener_block = p in HEADING_TITLES and fy0 < 0.65
            is_indented = (fx0 - page_left) >= 0.025 and not is_opener_block
            has_gap = prev_y is not None and (fy0 - prev_y) >= max(0.032, 1.48 * med_dy)
            if (is_indented or has_gap) and current_lines:
                prev_joined = current_lines[-1].rstrip()
                starts_lower = bool(line_text and line_text[0].islower())
                # Keep broken sentences joined unless it's clearly a new numbered/quoted line or epigraph
                if not starts_lower and (has_gap or re.search(r"[.!?\"”’:\u2014]$", prev_joined)):
                    flush_para()
            current_lines.append(line_text)
            prev_y = fy0

    flush_para()
    return paragraphs


def extract_catalog_cases(doc: fitz.Document, vis: dict) -> list[str]:
    """Row-align the 923 Appendix UFO Landings cases across P192..P361."""
    raw_entries: list[dict] = []

    for p in range(192, 362):
        page = doc[p - 1]
        pw, ph = page.rect.width, page.rect.height
        v_all = [o for o in vis.get(str(p), []) if o["y0"] >= 0.048]
        if p == 192:
            v_all = [o for o in v_all if o["y0"] >= 0.16]

        right_v = sorted([o for o in v_all if o["x0"] >= 0.22], key=lambda o: (o["y0"], o["x0"]))
        left_v = sorted([o for o in v_all if o["x0"] < 0.22], key=lambda o: (o["y0"], o["x0"]))

        raw_fitz_r = []
        for b in page.get_text("dict")["blocks"]:
            for l in b.get("lines", []):
                t = "".join(s["text"] for s in l["spans"]).strip()
                if not t:
                    continue
                x0, y0, x1, y1 = l["bbox"]
                nx0, ny0, nx1, ny1 = x0 / pw, y0 / ph, x1 / pw, y1 / ph
                if ny0 < 0.048 or nx0 < 0.22 or (p == 192 and ny0 < 0.16):
                    continue
                raw_fitz_r.append((ny0, nx0, nx1, ny1, t))
        fitz_right = [(r[0], r[4]) for r in group_rows_by_y(raw_fitz_r, y_tol=0.008)]

        segs: list[list[dict]] = []
        for o in right_v:
            if not segs or (o["y0"] - segs[-1][-1]["y0"]) > 0.031:
                segs.append([o])
            else:
                segs[-1].append(o)

        for seg in segs:
            sy0, sy1 = seg[0]["y0"], seg[-1]["y1"]
            meta = [m["text"].strip() for m in left_v if (sy0 - 0.015) <= m["y0"] <= (sy1 + 0.008)]
            seg_lines: list[str] = []
            for o in seg:
                cands = [fr for fr in fitz_right if abs(fr[0] - o["y0"]) <= 0.013]
                if cands:
                    best = min(cands, key=lambda fr: abs(fr[0] - o["y0"]))
                    seg_lines.append(merge_fitz_and_vision_tokens(best[1], o["text"]))
                else:
                    seg_lines.append(repair_inline_ocr(o["text"]))

            if not meta and raw_entries:
                raw_entries[-1]["lines"].extend(seg_lines)
            else:
                raw_entries.append({"page": p, "meta": meta, "lines": seg_lines})

    assert len(raw_entries) == 923, f"Expected 923 catalog entries, got {len(raw_entries)}"

    formatted: list[str] = []
    for idx, entry in enumerate(raw_entries, start=1):
        meta_clean = [m for m in entry["meta"] if m]
        if meta_clean and re.fullmatch(r"\d{1,3}|[DOaiIl]", meta_clean[0]):
            meta_clean = meta_clean[1:]
        meta_parts = []
        for m in meta_clean:
            m = re.sub(r"\b(Jan|Feb|Mar|Apr|Aug|Sept|Sep|Oct|Nov|Dec)[.,]?\s+(\d{1,2})[.,]\s*(\d{4})\b", r"\1. \2, \3", m)
            m = re.sub(r"^(Jan|Feb|Mar|Apr|Aug|Sept|Sep|Oct|Nov|Dec),\s*", r"\1. ", m)
            meta_parts.append(m)
        meta_str = ", ".join(meta_parts)
        body_str = join_wrapped_lines(entry["lines"])
        body_str = re.sub(r"^\*\s+", "", body_str)
        body_str = body_str.replace("Copiago (Chile)", "Copiapo (Chile)")
        formatted.append(f"Case {idx}. {meta_str}. {body_str}" if meta_str else f"Case {idx}. {body_str}")

    return formatted


def main() -> None:
    doc = fitz.open(DEFAULT_PDF)
    vis = json.loads(DEFAULT_VISION.read_text(encoding="utf-8"))

    narrative_paras = extract_narrative_paragraphs(doc, vis)
    catalog_cases = extract_catalog_cases(doc, vis)

    all_blocks = [t for _, t in narrative_paras]
    all_blocks.append("Part Four: Catalogue of Sightings, 1868 to 1968")
    all_blocks.extend(catalog_cases)

    final_text = "\n\n".join(all_blocks) + "\n"
    OUT_TXT.parent.mkdir(parents=True, exist_ok=True)
    OUT_TXT.write_text(final_text, encoding="utf-8")

    blocks = mav.parse_blocks(final_text)
    spans = mav.build_block_spans(blocks)
    chapters = mav.build_chapters(spans)
    chunks = WebTTSChunker(max_chunk_size=850, min_chunk_size=200).chunk_text_optimized(final_text)
    max_chunk = max(len(c["text"]) for c in chunks)
    words = len(final_text.split())
    print(f"Wrote {OUT_TXT} bytes={OUT_TXT.stat().st_size} words={words} blocks={len(blocks)} chapters={len(chapters)} chunks={len(chunks)} max_chunk={max_chunk}")
    for c in chapters:
        ch_words = sum(b.word_count for b in blocks[c.start_block_index : c.end_block_index + 1])
        print(f"  ch[{c.index}] words={ch_words:6d} title={c.title!r}")

    assert len(chapters) == 9, f"Expected 9 chapters, got {len(chapters)}: {[c.title for c in chapters]}"
    assert not re.search(r"NOTES TO CHAPTERS|INDEX OF LANDINGS|VISTONS OFA|Jebel GiQ|PReerAce|THEBUNCTIONINGAE|ct\)-<o", final_text)


if __name__ == "__main__":
    main()
