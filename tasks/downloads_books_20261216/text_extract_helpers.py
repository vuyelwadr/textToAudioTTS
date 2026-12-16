#!/usr/bin/env python3
"""Shared PDF, EPUB, and QA text-cleaning helpers reusing scripts/pdf_to_book_text.py."""
from __future__ import annotations

import posixpath
import re
import sys
import unicodedata
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import fitz
from bs4 import BeautifulSoup

import importlib.util

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))


def _load_smart_title():
    spec = importlib.util.spec_from_file_location(
        "downloads_books_20261130_build_texts",
        REPO_ROOT / "tasks" / "downloads_books_20261130" / "build_texts.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.smart_title


smart_title = _load_smart_title()
from pdf_to_book_text import repair as pdf_repair  # noqa: E402

NCX = "{http://www.daisy.org/z3986/2005/ncx/}"
SENTENCE_END = tuple(".!?:;…)]\"'”’")
NO_IMG_DICT_FLAGS = fitz.TEXT_PRESERVE_WHITESPACE | fitz.TEXT_PRESERVE_LIGATURES
PAGE_NUM_ONLY_RE = re.compile(
    r"^[\(\[\s]*(?:\d{1,4}|[ivxlcdm]{1,8})[\)\]\s.:]*$", re.IGNORECASE
)


def load_english_words() -> set[str]:
    dict_path = Path("/usr/share/dict/words")
    if not dict_path.exists():
        return set()
    return {
        w.strip().lower()
        for w in dict_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        if w.strip()
    }


ENGLISH_WORDS = load_english_words()


def base_clean(text: str) -> str:
    # NFKC compatibility-normalizes standard Unicode ligatures (ﬀ, ﬁ, ﬂ, ﬃ, ﬄ, ﬅ, ﬆ) -> ff, fi, etc.
    # Only normalize presentation-form ligatures U+FB00..U+FB06 to avoid altering accents/quotes.
    text = re.sub(
        r"[\ufb00-\ufb06]",
        lambda m: unicodedata.normalize("NFKC", m.group(0)),
        text,
    )
    text = pdf_repair(text)
    text = text.replace("\u200b", "").replace("\ufeff", "")
    return re.sub(r"¬\s*", "", text)


def collapse_ws(text: str) -> str:
    return re.sub(r"\s+", " ", base_clean(text)).strip()


def page_english_ratio(txt: str) -> tuple[int, float]:
    tokens = re.findall(r"[A-Za-z]{2,}", txt.lower())
    if not ENGLISH_WORDS or not tokens:
        return len(tokens), 1.0 if tokens else 0.0
    hits = sum(1 for tok in tokens if tok in ENGLISH_WORDS)
    return len(tokens), hits / len(tokens)


def join_lines_to_text(lines: list[str]) -> str:
    """Join wrapped lines while repairing end-of-line hyphenation."""
    buf: list[str] = []
    for raw in lines:
        s = collapse_ws(raw)
        if not s:
            continue
        if not buf:
            buf.append(s)
            continue
        prev = buf[-1]
        if prev.endswith("-") and len(prev) > 1 and prev[-2].isalpha() and s[:1].islower():
            buf[-1] = prev[:-1] + s
        else:
            buf[-1] = prev + " " + s
    return re.sub(r"\s+", " ", " ".join(buf)).strip()


def flush_paragraphs_across_pages(chunks: list[tuple[str, str]]) -> str:
    """Merge ('head'|'para', text) items across page breaks so split sentences rejoin."""
    merged: list[tuple[str, str]] = []
    for kind, text in chunks:
        text = collapse_ws(text)
        if not text:
            continue
        if kind == "head":
            merged.append(("head", text))
            continue
        if merged and merged[-1][0] == "para":
            prev = merged[-1][1]
            if prev.endswith("-") and len(prev) > 1 and prev[-2].isalpha() and text[:1].islower():
                merged[-1] = ("para", prev[:-1] + text)
                continue
            if text[:1].islower() and not prev.endswith(SENTENCE_END):
                merged[-1] = ("para", prev + " " + text)
                continue
        merged.append(("para", text))
    return "\n\n".join(t for _k, t in merged).strip() + "\n"


def _span_line_record(line: dict, min_y: float, max_y: float, min_font_size: float) -> dict | None:
    x0, y0, x1, y1 = line["bbox"]
    if y0 < min_y or y1 > max_y:
        return None
    parts: list[str] = []
    sizes: list[float] = []
    for sp in line.get("spans", []):
        txt = base_clean(sp.get("text", ""))
        parts.append(txt)
        if txt.strip() and sp.get("size"):
            sizes.append(float(sp["size"]))
    text = re.sub(r"\s+", " ", "".join(parts)).strip()
    if not text:
        return None
    avg_sz = sum(sizes) / len(sizes) if sizes else 0.0
    if min_font_size and avg_sz < min_font_size:
        return None
    return {"x0": x0, "x1": x1, "y0": y0, "y1": y1, "yc": 0.5 * (y0 + y1), "sz": avg_sz, "text": text}


def page_visual_lines(
    page: fitz.Page,
    *,
    y_merge_tol: float = 3.5,
    min_y: float = 0.0,
    max_y: float = 1e9,
    min_font_size: float = 0.0,
) -> list[dict]:
    """Extract visual lines sorted top-to-bottom, clustering same-baseline spans cleanly."""
    raw_lines: list[dict] = []
    for blk in page.get_text("dict", flags=NO_IMG_DICT_FLAGS).get("blocks", []):
        if blk.get("type") != 0:
            continue
        for line in blk.get("lines", []):
            rec = _span_line_record(line, min_y, max_y, min_font_size)
            if rec:
                raw_lines.append(rec)
    raw_lines.sort(key=lambda r: (r["yc"], r["x0"]))
    rows: list[list[dict]] = []
    for item in raw_lines:
        if rows and abs(item["yc"] - rows[-1][0]["yc"]) <= y_merge_tol:
            rows[-1].append(item)
        else:
            rows.append([item])
    rows.sort(key=lambda row: min(r["y0"] for r in row))
    merged: list[dict] = []
    for row in rows:
        row.sort(key=lambda r: r["x0"])
        acc = dict(row[0])
        w_sum = len(acc["text"]) * acc["sz"]
        c_sum = len(acc["text"])
        for item in row[1:]:
            gap = item["x0"] - acc["x1"]
            no_space = gap < 0.2 and (acc["text"].endswith("-") or item["text"][:1] in ",.;:!?")
            sep = "" if (acc["text"].endswith("-") and item["text"][:1].islower()) or no_space else " "
            acc["text"] = (acc["text"] + sep + item["text"]).strip()
            acc["x1"] = max(acc["x1"], item["x1"])
            acc["y1"] = max(acc["y1"], item["y1"])
            acc["sz"] = max(acc["sz"], item["sz"])
            w_sum += len(item["text"]) * item["sz"]
            c_sum += len(item["text"])
        acc["avg_sz"] = w_sum / max(1, c_sum)
        merged.append(acc)
    return merged


def strip_ocr_diagram_blocks(
    lines: list[dict],
    *,
    min_y: float = 78.0,
    max_avg_sz: float = 9.2,
    min_x0: float = 75.0,
    min_lines: int = 4,
    max_english_ratio: float = 0.70,
) -> list[dict]:
    """Drop contiguous small-font indented runs whose English token ratio indicates an OCR diagram/map."""
    kept: list[dict] = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        is_candidate = ln["y0"] >= min_y and ln.get("avg_sz", ln["sz"]) < max_avg_sz and ln["x0"] >= min_x0
        if not is_candidate:
            kept.append(ln)
            i += 1
            continue
        j = i
        while j < len(lines):
            nxt = lines[j]
            if nxt.get("avg_sz", nxt["sz"]) >= max_avg_sz or nxt["x0"] < min_x0:
                break
            j += 1
        run = lines[i:j]
        _toks, ratio = page_english_ratio(" ".join(item["text"] for item in run))
        if not (len(run) >= min_lines and ratio < max_english_ratio):
            kept.extend(run)
        i = j
    return kept


def ncx_entries(z: zipfile.ZipFile, ncx_name: str) -> list[tuple[int, str, str]]:
    base = posixpath.dirname(ncx_name)
    root = ET.fromstring(z.read(ncx_name))
    entries: list[tuple[int, str, str]] = []

    def walk(node: ET.Element, depth: int) -> None:
        for point in node.findall(NCX + "navPoint"):
            label = collapse_ws(point.findtext(NCX + "navLabel/" + NCX + "text") or "")
            src = point.find(NCX + "content").get("src", "").split("#")[0]
            entries.append((depth, label, posixpath.normpath(posixpath.join(base, src))))
            walk(point, depth + 1)

    walk(root.find(NCX + "navMap"), 0)
    return entries


def clean_soup_blocks(
    html_bytes: bytes,
    *,
    drop_sup_notes: bool = False,
    join_inline_no_sep: bool = False,
) -> list[str]:
    soup = BeautifulSoup(html_bytes, "html.parser")
    body = soup.body or soup
    for br in body.find_all("br"):
        br.replace_with(" ")
    if drop_sup_notes:
        for sup in body.find_all("sup"):
            sup.decompose()
        for a in body.find_all("a"):
            href = (a.get("href") or "").lower()
            txt = a.get_text(strip=True)
            if "footnote" in href or "note" in href or txt in {"*", "†", "‡"} or re.fullmatch(r"[\[\(]?\d{1,3}[\]\)]?", txt):
                a.decompose()
    tags = body.find_all(["h1", "h2", "h3", "h4", "p", "blockquote", "li"])
    tag_ids = {id(tag) for tag in tags}
    blocks: list[str] = []
    for tag in tags:
        if any(id(parent) in tag_ids for parent in tag.parents):
            continue
        raw = tag.get_text("" if join_inline_no_sep else " ", strip=False)
        raw = re.sub(r"\[Page\s*\d+\s*\]", " ", raw)
        raw = re.sub(r"\[Illustration[^\]]*\]", " ", raw, flags=re.IGNORECASE)
        text = collapse_ws(raw)
        if text:
            blocks.append(text)
    return blocks
