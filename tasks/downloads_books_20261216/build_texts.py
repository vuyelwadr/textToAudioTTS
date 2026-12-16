#!/usr/bin/env python3
"""Extract, clean, and validate all 13 Downloads books (2026-12-15 & 2026-12-16)."""
from __future__ import annotations

import argparse
import re
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import fitz

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
sys.path.insert(0, str(THIS_DIR))

from ocr_cleanup import fix_alchemy_ocr  # noqa: E402
from text_extract_helpers import (  # noqa: E402
    NO_IMG_DICT_FLAGS,
    PAGE_NUM_ONLY_RE,
    base_clean,
    clean_soup_blocks,
    collapse_ws,
    flush_paragraphs_across_pages,
    join_lines_to_text,
    ncx_entries,
    page_english_ratio,
    page_visual_lines,
    smart_title,
    strip_ocr_diagram_blocks,
)


def default_downloads_dir() -> Path:
    return Path.home() / "Downloads"


def _flush_para(chunks: list[tuple[str, str]], para_lines: list[str]) -> list[str]:
    if para_lines:
        chunks.append(("para", join_lines_to_text(para_lines)))
    return []


def _blk_text_and_size(blk: dict, *, min_y: float = 0.0, skip_ornament_sz: float = 0.0) -> tuple[list[tuple[float, str]], float]:
    items: list[tuple[float, str]] = []
    sizes: list[float] = []
    for ln in blk["lines"]:
        if ln["bbox"][1] < min_y:
            continue
        kept_spans = [
            sp for sp in ln["spans"]
            if not (skip_ornament_sz and float(sp.get("size", 0.0)) >= skip_ornament_sz and sp["text"].strip() in {"f", "t", "j", "|", "~", "^"})
        ]
        lt = base_clean("".join(sp["text"] for sp in kept_spans)).strip()
        if lt:
            items.append((ln["bbox"][0], lt))
            sizes.extend(float(sp["size"]) for sp in kept_spans if sp["text"].strip() and sp.get("size"))
    avg_sz = sum(sizes) / len(sizes) if sizes else 0.0
    return items, avg_sz


def _collect_run(lines: list[dict], idx: int, pred: Callable[[dict], bool]) -> tuple[str, int]:
    parts = [lines[idx]["text"]]
    while idx + 1 < len(lines) and pred(lines[idx + 1]):
        idx += 1
        parts.append(lines[idx]["text"])
    return collapse_ws(" ".join(parts)), idx + 1


# --------------------------------------------------------- Book #1: In Sorcery's Shadow

SORCERY_OPENERS: dict[int, str] = {
    13: "Prologue",
    23: "Part I: 1976–1977",
    25: "Chapter 1: Mehanna",
    30: "Chapter 2: A Lesson in Survey Research",
    33: "Chapter 3: Discussion Groups",
    39: "Chapter 4: Guided Interpretations",
    43: "Chapter 5: Two Birds in the Rafters Are Better Than One in the Bush",
    49: "Chapter 6: Sorko Djibo",
    53: "Chapter 7: An Apprentice's First Mission",
    60: "Chapter 8: Immersed in Texts",
    63: "Chapter 9: Wanzerbe",
    71: "Chapter 10: Initiation",
    78: "Chapter 11: Witches",
    87: "Chapter 12: A Tonic for Work",
    89: "Chapter 13: Between Sound and the Shadow",
    95: "Chapter 14: Tillaberi",
    102: "Chapter 15: The Young Sohanci",
    107: "Chapter 16: Asking Questions",
    111: "Chapter 17: Prison Years",
    115: "Chapter 18: The Coming of Serci",
    120: "Chapter 19: Words of Protection",
    125: "Chapter 20: On the Road",
    131: "Chapter 21: Vengeance for the Powerful",
    137: "Part II: 1979–1980",
    139: "Chapter 22: Frightening Discoveries",
    141: "Chapter 23: Evidence of Power",
    147: "Chapter 24: Repelled by the Cold in Ayoru",
    155: "Chapter 25: An Interpretation",
    157: "Chapter 26: The Path to Wanzerbe",
    165: "Chapter 27: A Test of Hardness",
    174: "Part III: 1981",
    175: "Chapter 28: Rites of Clairvoyance",
    180: "Chapter 29: Sohanci Business",
    183: "Chapter 30: Journey Under the River",
    188: "Chapter 31: Amadu Zima",
    196: "Chapter 32: An Invitation from Kassey",
    199: "Part IV: 1982–1983",
    201: "Chapter 33: A Father and His Son",
    208: "Chapter 34: Fatouma",
    212: "Chapter 35: Kassey",
    221: "Part V: 1984",
    226: "Chapter 37: A Lecture on Medicine",
    229: "Chapter 38: Mehanna Revisited",
    231: "Chapter 39: The Way of the Cowry",
    234: "Chapter 40: Showdown with Djibo",
    239: "Chapter 41: Last Stand in Wanzerbe",
    249: "Epilogue: In Sorcery's Shadow",
}


def _emit_sorcery_opener(pno: int, title: str, chunks: list[tuple[str, str]]) -> None:
    if pno == 221:
        chunks.append(("head", "Part V: 1984"))
    chunks.append(("head", title))


def _process_sorcery_page(pno: int, lines: list[dict], chunks: list[tuple[str, str]]) -> None:
    para_lines: list[str] = []
    pending_opener = None if pno in {23, 174} else SORCERY_OPENERS.get(pno)
    for ln in lines:
        t = ln["text"]
        if t in {"\\", "/", "|", "—", "-"} or PAGE_NUM_ONLY_RE.match(t):
            continue
        if ln["sz"] >= 12.6:
            if pending_opener is not None:
                para_lines = _flush_para(chunks, para_lines)
                _emit_sorcery_opener(pno, pending_opener, chunks)
                pending_opener = None
            continue
        if ln["sz"] >= 10.6 and len(t) <= 75 and not t.endswith((".", ",", ";")):
            para_lines = _flush_para(chunks, para_lines)
            chunks.append(("head", t))
            continue
        if ln["x0"] >= 47.0:
            para_lines = _flush_para(chunks, para_lines)
        para_lines.append(t)
    _flush_para(chunks, para_lines)
    if pending_opener is not None:
        _emit_sorcery_opener(pno, pending_opener, chunks)


def build_in_sorcerys_shadow(dl: Path) -> str:
    doc = fitz.open(dl / "In Sorcerys Shadow A Memoir of Apprenticeship Among the Songhay of Niger (Paul Stoller).pdf")
    skip_pages = {14, 18, 19, 20, 21, 22, 24, 29, 32, 50, 81, 96, 117, 126, 136, 138, 167, 172, 173, 174, 191, 200, 218, 219, 220, 224, 228}
    chunks: list[tuple[str, str]] = []
    for pno in range(13, 255):
        if pno in {23, 174}:
            chunks.append(("head", SORCERY_OPENERS[pno]))
            continue
        if pno in skip_pages:
            continue
        page = doc[pno - 1]
        tok_cnt, ratio = page_english_ratio(page.get_text("text"))
        if tok_cnt < 30 or ratio < 0.70:
            if pno in SORCERY_OPENERS:
                _emit_sorcery_opener(pno, SORCERY_OPENERS[pno], chunks)
            continue
        lines = page_visual_lines(page, y_merge_tol=4.0, min_y=32.0, max_y=548.0, min_font_size=0.0)
        _process_sorcery_page(pno, lines, chunks)
    text = flush_paragraphs_across_pages(chunks)
    text = re.sub(
        r'([“"])(?:I?T)\s+(?=(?:am|have|had|was|will|would|can|could|should|do|don[’\']t|know|knew|greet|hope|slept|got|want|spent|think|thought|told|saw|felt|went|took|asked|said|heard)\b)',
        r"\1I ",
        text,
    )
    return text.replace("“Lam.", "“I am.").replace("“Lam,", "“I am,")


# --------------------------------------------------------- Books #2, #3, #7, #8 (EPUBs)

def build_hunger(dl: Path) -> str:
    paras: list[str] = []
    files = [
        ("Introduction: Knut Hamsun", "OEBPS/1935438466645468315_8387-h-2.htm.html"),
        ("Part I", "OEBPS/1935438466645468315_8387-h-3.htm.html"),
        ("Part II", "OEBPS/1935438466645468315_8387-h-4.htm.html"),
        ("Part III", "OEBPS/1935438466645468315_8387-h-5.htm.html"),
        ("", "OEBPS/1935438466645468315_8387-h-6.htm.html"),
        ("Part IV", "OEBPS/1935438466645468315_8387-h-7.htm.html"),
    ]
    with zipfile.ZipFile(dl / "Hunger - Hamsun (Gutenberg).epub") as z:
        for head, path in files:
            if head:
                paras.append(head)
            for blk in clean_soup_blocks(z.read(path)):
                if blk.lower() in {"knut hamsun", "part i", "part ii", "part iii", "part iv"}:
                    continue
                if re.match(r"^\[\d+\]\s", blk) or blk.strip().lower() == "footnotes" or blk.startswith("*** END OF THE PROJECT GUTENBERG"):
                    break
                if blk.strip().upper() == "THE END":
                    continue
                blk = re.sub(r"\s*\[\d+\]", "", blk)
                blk = re.sub(r"([A-Za-z])-\s+([a-z])", r"\1-\2", blk)
                paras.append(blk)
    return "\n\n".join(paras) + "\n"


def build_we(dl: Path) -> str:
    paras: list[str] = []
    with zipfile.ZipFile(dl / "We - Zamyatin (Gutenberg).epub") as z:
        seen: set[str] = set()
        for _depth, label, path in ncx_entries(z, "OEBPS/toc.ncx"):
            up = label.upper()
            if path in seen or up in {"WE", "CONTENTS"} or "PROJECT GUTENBERG" in up:
                continue
            seen.add(path)
            if up == "FOREWORD" or up.startswith("RECORD "):
                paras.append("Foreword" if up == "FOREWORD" else smart_title(label))
                for blk in clean_soup_blocks(z.read(path)):
                    if "PROJECT GUTENBERG" in blk.upper() or blk.lower().startswith("transcriber's note"):
                        break
                    if blk.strip().upper() == "THE END":
                        continue
                    if collapse_ws(blk).upper() != collapse_ws(label).upper():
                        paras.append(blk)
    return "\n\n".join(paras) + "\n"


def build_serpent_and_rainbow(dl: Path) -> str:
    paras: list[str] = []
    part_map = {
        "part01.html": "Part One: The Poison",
        "part02.html": "Part Two: Interlude at Harvard",
        "part03.html": "Part Three: The Secret Societies",
    }
    keep_files = (
        ["ops/xhtml/ch00_fm07.html", "ops/xhtml/part01.html"]
        + [f"ops/xhtml/ch{i:02d}.html" for i in range(1, 5)]
        + ["ops/xhtml/part02.html"]
        + [f"ops/xhtml/ch{i:02d}.html" for i in range(5, 9)]
        + ["ops/xhtml/part03.html"]
        + [f"ops/xhtml/ch{i:02d}.html" for i in range(9, 14)]
        + ["ops/xhtml/ch14_epilogue.html"]
    )
    with zipfile.ZipFile(dl / "The Serpent and the Rainbow - A Scientists Journey into Hatian Voodoo, Zombis and Magic (1985) (Wade Davis).epub") as z:
        for path in keep_files:
            name = Path(path).name
            if name in part_map:
                paras.append(part_map[name])
                continue
            blocks = clean_soup_blocks(z.read(path), join_inline_no_sep=True)
            m = re.match(r"ch(\d{2})\.html$", name)
            if m and blocks:
                num = int(m.group(1))
                if blocks[0].isdigit() and len(blocks) >= 2:
                    paras.append(f"Chapter {num}: {blocks[1]}")
                    blocks = blocks[2:]
                elif blocks[0].startswith(f"{num} "):
                    paras.append(f"Chapter {num}: {blocks[0][len(str(num)) + 1:].strip()}")
                    blocks = blocks[1:]
                else:
                    paras.append(f"Chapter {num}")
            paras.extend(blocks)
    return "\n\n".join(paras) + "\n"


def build_man_who_solved_market(dl: Path) -> str:
    paras: list[str] = []
    with zipfile.ZipFile(dl / "The Man Who Solved the Market How Jim Simons Launched the Quant Revolution (Gregory Zuckerman).epub") as z:
        ncx_path = next(n for n in z.namelist() if n.endswith(".ncx"))
        for _depth, _label, path in ncx_entries(z, ncx_path):
            if not re.match(r"^(09|1\d|2\d)_", Path(path).name):
                continue
            for idx, blk in enumerate(clean_soup_blocks(z.read(path), drop_sup_notes=True)):
                cleaned = collapse_ws(re.sub(r"\s*\*(?=\s|$)", "", blk))
                if idx == 0 and re.match(r"^(INTRODUCTION|PROLOGUE|PART\s+|CHAPTER\s+|EPILOGUE)\b", cleaned, re.I):
                    paras.append(smart_title(cleaned))
                else:
                    paras.append(cleaned)
    return "\n\n".join(paras) + "\n"


# --------------------------------------------------------- Book #4: Mama Lola

def _mama_heading(txt: str) -> str | None:
    up = txt.upper()
    if "PREFACE TO THE 2001" in up:
        return "Preface to the 2001 Edition"
    if "PREFACE TO THE FIRST" in up:
        return "Preface to the First Edition"
    if up == "INTRODUCTION":
        return "Introduction"
    if up == "AFTERWORD":
        return "Afterword"
    if "CHAPTER " in up:
        return None
    return smart_title(txt)


def _is_low_english_ornament(blk_txt: str) -> bool:
    if len(blk_txt) >= 250:
        return False
    if len(blk_txt) < 100 and (
        re.search(r"[\\^%<>]|:[~^]|N-\s|sV", blk_txt)
        or sum(c.isalnum() for c in blk_txt) < len(blk_txt) * 0.45
    ):
        return True
    toks, ratio = page_english_ratio(blk_txt)
    if toks < 3:
        return False
    return ratio < 0.38 or (ratio < 0.55 and bool(re.search(r"[\\^%<>]|N-\s", blk_txt)))


def _is_mama_margin_noise(blk: dict, blk_txt: str, avg_sz: float) -> bool:
    top, bot = blk["bbox"][1], blk["bbox"][3]
    if (top < 52.0 and avg_sz < 13.0) or (bot > 690 and avg_sz < 10.8):
        return True
    return avg_sz < 10.2 and (top < 165 or top > 500 or len(blk_txt) < 40)


def _is_mama_skip_block(blk: dict, blk_txt: str, avg_sz: float) -> bool:
    if not blk_txt or PAGE_NUM_ONLY_RE.match(blk_txt) or blk_txt.startswith(("◄", "►", "▲", "▼")):
        return True
    if len(blk_txt) <= 2 and blk_txt not in {"I", "a", "A"} and blk_txt.islower():
        return True
    if _is_mama_margin_noise(blk, blk_txt, avg_sz) or _is_low_english_ornament(blk_txt):
        return True
    return bool(re.search(r"Photograph(?:er)?\s+(?:by|unknown)", blk_txt, re.I) and len(blk_txt) < 260)


def _mama_block_to_chunks(blk: dict, chunks: list[tuple[str, str]]) -> None:
    line_items, avg_sz = _blk_text_and_size(blk, skip_ornament_sz=14.0)
    if not line_items:
        return
    blk_txt = collapse_ws(" ".join(lt for _x, lt in line_items))
    if _is_mama_skip_block(blk, blk_txt, avg_sz):
        return
    if avg_sz >= 13.0 and len(blk_txt) <= 80:
        head = _mama_heading(blk_txt)
        if head:
            chunks.append(("head", head))
        return
    base_x = min(x for x, _ in line_items)
    cur: list[str] = []
    for x, lt in line_items:
        if cur and x >= base_x + 7.0 and x > 95.0:
            cur = _flush_para(chunks, cur)
        cur.append(lt)
    _flush_para(chunks, cur)


def build_mama_lola(dl: Path) -> str:
    doc = fitz.open(dl / "Mama Lola A Vodou Priestess in Brooklyn (Karen McCarthy Brown).pdf")
    chap_titles = {
        43: "Chapter 1: Joseph Binbin Mauvant", 65: "Chapter 2: Azaka", 101: "Chapter 3: Raise That Woman's Petticoat",
        115: "Chapter 4: Ogou", 163: "Chapter 5: The Baka Made from Jealousy", 177: "Chapter 6: Kouzinn",
        235: "Chapter 7: Dreams and Promises", 251: "Chapter 8: Ezili", 291: "Chapter 9: Sojeme, Sojeme",
        303: "Chapter 10: Danbala", 343: "Chapter 11: Plenty Confidence", 361: "Chapter 12: Gede",
    }
    photo_pages = {56, 57, 114, 121, 162, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 234, 250, 290, 342}
    chunks: list[tuple[str, str]] = []
    for pno in range(13, 435):
        if pno in chap_titles:
            chunks.append(("head", chap_titles[pno]))
            continue
        if pno in photo_pages:
            continue
        for blk in doc[pno - 1].get_text("dict", flags=NO_IMG_DICT_FLAGS).get("blocks", []):
            if blk.get("type") == 0:
                _mama_block_to_chunks(blk, chunks)
    text = flush_paragraphs_across_pages(chunks)
    text = re.sub(r"(?m)^f([A-Z][a-z])", r"\1", text)
    return re.sub(r'([.!?]["\'”’]?)\d{1,2}(?=\s|$)', r"\1", text)


# --------------------------------------------------------- Book #5: Divine Horsemen

DIVINE_CHAPTER_PAGES: dict[int, str] = {
    39: "Chapter I: The Trinity: Les Morts, Les Mysteres, et les Marassa",
    74: "Chapter II: Les Serviteurs",
    108: "Chapter III: The Divine Horsemen",
    175: "Chapter IV: Houngan, Hierarchy and Hounfor",
    216: "Chapter V: The Rites",
    255: "Chapter VI: Drums and Dance",
    281: "Chapter VII: The White Darkness",
}


def _is_divine_subhead(ln: dict) -> bool:
    t = ln["text"]
    return t.isupper() and 5 <= len(t) <= 75 and not t.endswith((".", "!", "?")) and not t.startswith("IN ")


def _is_divine_footnote(ln: dict, t: str) -> bool:
    return ln["y0"] >= 420.0 and (
        bool(re.match(r"^(?:\*{1,3}|[†‡])\s*\S", t))
        or ln.get("avg_sz", ln["sz"]) < 8.7
    )


def _is_divine_skip_line(pno: int, ln: dict, t: str) -> bool:
    if (ln["y0"] < 78.0 and ln["sz"] < 11.2 and len(t) < 85) or PAGE_NUM_ONLY_RE.match(t):
        return True
    if re.match(r"^(?:Vever\s+for\b|The\s+Cardinal\s+Points\s+and\s+Points\s+Between$|\d+\.\s+[A-Z]{3,})", t):
        return True
    return pno in DIVINE_CHAPTER_PAGES and (ln["sz"] >= 14.0 or bool(re.match(r"^CHAPTER\b", t, re.I)))


def _process_divine_page(pno: int, lines: list[dict], chunks: list[tuple[str, str]]) -> None:
    if pno in DIVINE_CHAPTER_PAGES:
        chunks.append(("head", DIVINE_CHAPTER_PAGES[pno]))
    para_lines: list[str] = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        t = ln["text"]
        if _is_divine_footnote(ln, t):
            break
        if _is_divine_skip_line(pno, ln, t):
            i += 1
            continue
        if ln["sz"] >= 14.5 and len(t) <= 80:
            para_lines = _flush_para(chunks, para_lines)
            chunks.append(("head", smart_title(t)))
            i += 1
            continue
        if _is_divine_subhead(ln):
            para_lines = _flush_para(chunks, para_lines)
            sub, i = _collect_run(lines, i, lambda r: _is_divine_subhead(r) and len(r["text"]) <= 65)
            chunks.append(("head", smart_title(sub)))
            continue
        if ln["x0"] >= 69.0:
            para_lines = _flush_para(chunks, para_lines)
        para_lines.append(t)
        i += 1
    _flush_para(chunks, para_lines)


def build_divine_horsemen(dl: Path) -> str:
    doc = fitz.open(dl / "Divine Horsemen The Living Gods of Haiti (Maya Deren).pdf")
    skip_pages = {20, 21, 22, 57, 58, 75, 76, 104, 105, 174, 191, 209, 210, 227, 228, 261, 262}
    chunks: list[tuple[str, str]] = []
    for pno in range(13, 297):
        if pno in skip_pages:
            continue
        page = doc[pno - 1]
        if pno not in DIVINE_CHAPTER_PAGES and pno != 296 and len(collapse_ws(page.get_text("text"))) < 280:
            continue
        lines = page_visual_lines(page, y_merge_tol=4.0, min_y=55.0, max_y=620.0, min_font_size=0.0)
        lines = strip_ocr_diagram_blocks(lines)
        _process_divine_page(pno, lines, chunks)
    text = flush_paragraphs_across_pages(chunks)
    text = re.sub(r'([.!?]["\'”’]?)[*†‡]\s*', r"\1 ", text)
    text = re.sub(r'([.!?]["\'”’]?)\d{1,2}(?=\s|$)', r"\1", text)
    return text.replace("My TH is", "Myth is")


# --------------------------------------------------------- Book #6: Boiling Energy

def build_boiling_energy(dl: Path) -> str:
    doc = fitz.open(dl / "Boiling energy Community Healing among the Kalahari Kung (Richard Katz).pdf")
    chap_pages = {
        23: "Chapter 1: Starting Points", 34: "Chapter 2: Kung Hunter-Gatherers", 55: "Chapter 3: The Kung Approach to Healing",
        80: "Chapter 4: At a Healing Dance", 102: "Chapter 5: Kinachau, a Traditional Healer", 114: 'Chapter 6: "The Death That Kills Us All"',
        139: "Chapter 7: Education for Healing", 163: "Chapter 8: Career of the Healer", 181: "Chapter 9: Female Perspectives",
        199: "Chapter 10: Toma Zho, a Healer in Transition", 218: "Chapter 11: The Tradition of Sharing", 233: "Chapter 12: Kau Dwa, a Strong Healer",
        244: "Chapter 13: Wa Na, a Healer among Healers", 251: "Chapter 14: Psychological and Spiritual Growth",
        272: "Chapter 15: The Challenge of Change", 302: "Chapter 16: A Final Meeting with Kinachau",
        317: 'Chapter 17: "Tell Our Story to Your People"',
    }
    pages = list(range(11, 14)) + list(range(19, 22)) + list(range(23, 331))
    chunks: list[tuple[str, str]] = []
    for pno in pages:
        if pno in chap_pages:
            chunks.append(("head", chap_pages[pno]))
            continue
        if pno in {14, 18, 22, 259}:
            continue
        if pno == 11:
            chunks.append(("head", "Foreword by Richard Lee"))
        elif pno == 19:
            chunks.append(("head", "Kung Who Speak in This Book"))
        para_lines: list[str] = []
        for ln in page_visual_lines(doc[pno - 1], y_merge_tol=4.5, min_y=51.0, max_y=625.0, min_font_size=0.0):
            t = ln["text"]
            if PAGE_NUM_ONLY_RE.match(t) or t in {"/", "'", '"', "*"} or (ln["sz"] >= 13.0 and len(t) <= 60):
                continue
            if ln["x0"] >= 43.0:
                para_lines = _flush_para(chunks, para_lines)
            para_lines.append(t)
        _flush_para(chunks, para_lines)
    return flush_paragraphs_across_pages(chunks)


# --------------------------------------------------------- Book #9: Alchemy of Finance

TABLE_MARKERS = (
    "quantum fund equity", "portfolio structure", "net asset value per share",
    "profits and losses", "courtesy of securities research", "closing % change",
    "foreign stocks p/l", "foreign stock market", "u.s. stock market",
    "commodity prices", "commodity profits and losses", "fixed income securities",
    "currency prices", "relative to markets", "summary of transactions",
    "total u.s. stock market profits", "total foreign stock market profits",
)
WEEKDAY_RE = re.compile(r"^(?:MONDAY|TUESDAY|WEDNESDAY|THURSDAY|FRIDAY|SATURDAY|SUNDAY)\b")
ALCHEMY_MAJOR_PAGES = {6: "Foreword", 9: "Preface", 16: "Introduction", 372: "Epilogue", 379: "Appendix: Prospect for European Disintegration"}


def _is_alchemy_table_text(texts: list[str], full: str) -> bool:
    if any(m in full.lower() for m in TABLE_MARKERS):
        return True
    digits = sum(c.isdigit() for c in full)
    alpha = sum(c.isalpha() for c in full)
    if len(texts) >= 5 and (sum(len(l) for l in texts) / len(texts) < 28 or digits > alpha * 0.22):
        return True
    return bool(re.search(r"\b(?:Closing|Positions\s*\(|Long\s+Short|Change from)\b", full) and digits >= 6)


def _is_alchemy_skip(blk: dict, items: list[tuple[float, str]], avg_sz: float, full: str) -> bool:
    if not full or full in {"I", "I I", "1", "t", ",", ".", "-", "4-"} or PAGE_NUM_ONLY_RE.match(full):
        return True
    if blk["bbox"][1] < 126.0 and len(items) <= 2 and avg_sz < 13.5 and len(full) < 85 and not WEEKDAY_RE.match(full.upper()):
        return True
    if _is_alchemy_table_text([lt for _x, lt in items], full):
        return True
    toks, ratio = page_english_ratio(full)
    return toks >= 4 and len(full) < 180 and (ratio < 0.55 or (ratio < 0.65 and bool(re.search(r"[=+^~<>]", full))))


def _process_alchemy_block(pno: int, blk: dict, chunks: list[tuple[str, str]]) -> None:
    items, avg_sz = _blk_text_and_size(blk, min_y=124.0)
    if not items:
        return
    full = collapse_ws(" ".join(lt for _x, lt in items))
    if _is_alchemy_skip(blk, items, avg_sz, full):
        return
    if (avg_sz >= 13.0 or full.isupper()) and len(full) <= 95 and not re.search(r"\d{4}$", full):
        if pno in ALCHEMY_MAJOR_PAGES:
            return
        chunks.append(("head", smart_title(full)))
        return
    cur: list[str] = []
    for x0, lt in items:
        if lt in {"I", "1", "t", "|"}:
            continue
        if cur and x0 >= 164.0:
            cur = _flush_para(chunks, cur)
        cur.append(lt)
    _flush_para(chunks, cur)


def build_alchemy_of_finance(dl: Path) -> str:
    doc = fitz.open(dl / "The Alchemy of Finance Reading the Mind of the Market (George Soros, Paul Tudor Jones).pdf")
    chunks: list[tuple[str, str]] = []
    for pno in list(range(6, 377)) + list(range(379, 390)):
        if pno in ALCHEMY_MAJOR_PAGES:
            chunks.append(("head", ALCHEMY_MAJOR_PAGES[pno]))
        for blk in doc[pno - 1].get_text("dict", flags=NO_IMG_DICT_FLAGS).get("blocks", []):
            if blk.get("type") == 0:
                _process_alchemy_block(pno, blk, chunks)
    text = flush_paragraphs_across_pages(chunks).replace("~", " ")
    return fix_alchemy_ocr(text)


# --------------------------------------------------------- Book #10: Blindsight

def build_blindsight(dl: Path) -> str:
    doc = fitz.open(dl / "Blindsight.mobi")
    chunks: list[tuple[str, str]] = []
    for pno in range(7, 272):
        lines = page_visual_lines(doc[pno - 1], y_merge_tol=3.0)
        para_lines: list[str] = []
        i = 0
        while i < len(lines):
            ln = lines[i]
            if ln["sz"] >= 16.0:
                para_lines = _flush_para(chunks, para_lines)
                title, i = _collect_run(lines, i, lambda r: r["sz"] >= 16.0)
                chunks.append(("head", re.sub(r"^(Part\s+\d+)\s+", r"\1: ", title)))
                continue
            if ln["sz"] >= 12.2 and len(ln["text"]) <= 60:
                para_lines = _flush_para(chunks, para_lines)
                chunks.append(("head", ln["text"]))
                i += 1
                continue
            if ln["x0"] >= 40.0:
                para_lines = _flush_para(chunks, para_lines)
            para_lines.append(ln["text"])
            i += 1
        _flush_para(chunks, para_lines)
    return flush_paragraphs_across_pages(chunks)


# --------------------------------------------------------- Books #11..#13: Guiley PDFs

def _is_guiley_skip(blk: dict, full: str, avg_sz: float) -> bool:
    if blk["bbox"][1] > 565.0 and re.search(r"\bi\s+\d+\s+j\b", full):
        return True
    if full.lower() == "(continued)" or full in {"❍", "•", "i", "j"} or (avg_sz <= 7.0 and len(full) <= 3):
        return True
    if avg_sz <= 9.2 and re.match(r"^figure\s+\d+(?:\.\d+)?\b", full, re.I):
        return True
    return bool(avg_sz >= 32.0 and re.fullmatch(r"\d{1,2}", full))


def _guiley_heading(lines_raw: list[str], full: str, avg_sz: float, chap_num: int) -> tuple[str | None, int, str | None]:
    if len(lines_raw) >= 2 and len(lines_raw[-1]) == 1 and lines_raw[-1].isupper() and avg_sz >= 15.0:
        return collapse_ws(" ".join(lines_raw[:-1])) or None, chap_num, lines_raw[-1]
    if avg_sz >= 18.0 and len(full) <= 95:
        if full.lower() in {"foreword", "introduction"}:
            return smart_title(full), chap_num, None
        chap_num += 1
        return f"Chapter {chap_num}: {smart_title(full)}", chap_num, None
    if avg_sz >= 13.0 and len(full) <= 95:
        return smart_title(full), chap_num, None
    return None, chap_num, None


def _process_guiley_block(
    blk: dict, chunks: list[tuple[str, str]], chap_num: int, dropcap: str | None
) -> tuple[int, str | None]:
    # Running heads sit strictly in top margin y0 < 85 with sz < 15.0; body starts y0 >= 90.
    items, avg_sz = _blk_text_and_size(blk, min_y=85.0 if blk["bbox"][1] < 85.0 else 0.0)
    if not items:
        return chap_num, dropcap
    lines_raw = [lt for _x, lt in items]
    full = collapse_ws(" ".join(lines_raw))
    if _is_guiley_skip(blk, full, avg_sz):
        return chap_num, dropcap
    if avg_sz >= 22.0 and len(full) == 1 and full.isalpha():
        return chap_num, full
    head, next_chap, next_drop = _guiley_heading(lines_raw, full, avg_sz, chap_num)
    if head is not None or next_drop is not None:
        if head:
            chunks.append(("head", head))
        return next_chap, next_drop if next_drop is not None else dropcap
    chunks.append(("para", (dropcap or "") + join_lines_to_text(lines_raw)))
    return chap_num, None


def _guiley_blk_sort_key(blk: dict) -> tuple[int, int, float]:
    szs = [float(sp["size"]) for ln in blk.get("lines", []) for sp in ln.get("spans", []) if sp["text"].strip()]
    txt = "".join(sp["text"] for ln in blk.get("lines", []) for sp in ln.get("spans", [])).strip()
    is_drop = 0 if (szs and max(szs) >= 22.0 and len(txt) == 1 and txt.isalpha()) else 1
    first_x0 = blk["lines"][0]["bbox"][0] if blk.get("lines") else blk["bbox"][0]
    return (round(blk["bbox"][1] / 6.0), is_drop, first_x0)


def build_guiley_book(dl: Path, filename: str, start_page: int, end_page: int) -> str:
    doc = fitz.open(dl / filename)
    chunks: list[tuple[str, str]] = []
    chap_num = 0
    dropcap: str | None = None
    for pno in range(start_page, end_page + 1):
        blocks = [b for b in doc[pno - 1].get_text("dict", flags=NO_IMG_DICT_FLAGS).get("blocks", []) if b.get("type") == 0]
        blocks.sort(key=_guiley_blk_sort_key)
        for blk in blocks:
            chap_num, dropcap = _process_guiley_block(blk, chunks, chap_num, dropcap)
    text = flush_paragraphs_across_pages(chunks)
    return re.sub(r"\b(fi|fl|ff|ffi|ffl)\s+([a-z]{2,})\b", r"\1\2", text)


@dataclass(frozen=True)
class BookSpec:
    priority: int
    stem: str
    slug: str
    title: str
    source_name: str
    downloaded_at: str
    builder: Callable[[Path], str]
    nice: int
    time_limit: str
    video_mem: str


BOOKS: list[BookSpec] = [
    BookSpec(1, "inSorcerysShadow", "in_sorcerys_shadow", "In Sorcery's Shadow (Paul Stoller & Cheryl Olkes)", "In Sorcerys Shadow A Memoir of Apprenticeship Among the Songhay of Niger (Paul Stoller).pdf", "2026-12-16 00:38", build_in_sorcerys_shadow, 0, "14:00:00", "64G"),
    BookSpec(2, "hungerHamsun", "hunger_hamsun", "Hunger (Knut Hamsun)", "Hunger - Hamsun (Gutenberg).epub", "2026-12-16 00:47", build_hunger, 100, "10:00:00", "64G"),
    BookSpec(3, "weZamyatin", "we_zamyatin", "We (Yevgeny Zamyatin)", "We - Zamyatin (Gutenberg).epub", "2026-12-16 00:47", build_we, 100, "10:00:00", "64G"),
    BookSpec(4, "mamaLola", "mama_lola", "Mama Lola (Karen McCarthy Brown)", "Mama Lola A Vodou Priestess in Brooklyn (Karen McCarthy Brown).pdf", "2026-12-16 00:42", build_mama_lola, 100, "18:00:00", "96G"),
    BookSpec(5, "divineHorsemen", "divine_horsemen", "Divine Horsemen (Maya Deren)", "Divine Horsemen The Living Gods of Haiti (Maya Deren).pdf", "2026-12-16 01:27", build_divine_horsemen, 100, "14:00:00", "64G"),
    BookSpec(6, "boilingEnergy", "boiling_energy", "Boiling Energy (Richard Katz)", "Boiling energy Community Healing among the Kalahari Kung (Richard Katz).pdf", "2026-12-16 00:40", build_boiling_energy, 100, "14:00:00", "64G"),
    BookSpec(7, "serpentAndTheRainbow", "serpent_and_the_rainbow", "The Serpent and the Rainbow (Wade Davis)", "The Serpent and the Rainbow - A Scientists Journey into Hatian Voodoo, Zombis and Magic (1985) (Wade Davis).epub", "2026-12-16 00:39", build_serpent_and_rainbow, 100, "14:00:00", "64G"),
    BookSpec(8, "manWhoSolvedTheMarket", "man_who_solved_the_market", "The Man Who Solved the Market (Gregory Zuckerman)", "The Man Who Solved the Market How Jim Simons Launched the Quant Revolution (Gregory Zuckerman).epub", "2026-12-16 00:33", build_man_who_solved_market, 100, "14:00:00", "64G"),
    BookSpec(9, "alchemyOfFinance", "alchemy_of_finance", "The Alchemy of Finance (George Soros)", "The Alchemy of Finance Reading the Mind of the Market (George Soros, Paul Tudor Jones).pdf", "2026-12-16 00:32", build_alchemy_of_finance, 100, "14:00:00", "64G"),
    BookSpec(10, "blindsight", "blindsight", "Blindsight (Peter Watts)", "Blindsight.mobi", "2026-12-16 00:30", build_blindsight, 100, "14:00:00", "64G"),
    BookSpec(11, "shamanism", "shamanism", "Shamanism (Place & Guiley)", "Shamanism (Robert Michael Place, Rosemary Ellen Guiley).pdf", "2026-12-15 16:08", lambda dl: build_guiley_book(dl, "Shamanism (Robert Michael Place, Rosemary Ellen Guiley).pdf", 7, 99), 200, "08:00:00", "64G"),
    BookSpec(12, "espPsychokinesis", "esp_psychokinesis", "ESP, Psychokinesis, and Psychics (Austin & Guiley)", "ESP, Psychokinesis, and Psychics (Joanne P. Austin, Rosemary Ellen Guiley).pdf", "2026-12-15 16:08", lambda dl: build_guiley_book(dl, "ESP, Psychokinesis, and Psychics (Joanne P. Austin, Rosemary Ellen Guiley).pdf", 8, 107), 200, "08:00:00", "64G"),
    BookSpec(13, "dreamsAndAstralTravel", "dreams_and_astral_travel", "Dreams and Astral Travel (Rosemary Ellen Guiley)", "Dreams and Astral Travel (Rosemary Ellen Guiley).pdf", "2026-12-15 16:08", lambda dl: build_guiley_book(dl, "Dreams and Astral Travel (Rosemary Ellen Guiley).pdf", 7, 113), 200, "08:00:00", "64G"),
]


def qa_text(text: str) -> dict:
    paras = [p for p in text.split("\n\n") if p.strip()]
    heads = [p for p in paras if len(p) <= 95 and re.match(r"^(Part |Chapter |Record |Foreword|Introduction|Prologue|Epilogue|Afterword|Preface|Appendix|A Note|Kung Who)", p, re.I)]
    return {
        "words": len(text.split()),
        "paras": len(paras),
        "heads": len(heads),
        "head_samples": heads[:8],
        "pua": sum(1 for c in text if 0xE000 <= ord(c) <= 0xF8FF),
        "cyrillic": sum(1 for c in text if 0x0400 <= ord(c) <= 0x04FF),
        "neg": text.count("¬"),
        "broken_hyph": len(re.findall(r"[a-z]- [a-z]", text)),
        "split_dropcap": len(re.findall(r"(?m)^(?!(?:A|I|U)\s)[A-Z]\s+[a-z]{2,}", text)),
        "split_cap_word": len(re.findall(r"(?m)^(?!(?:A|I)\s)[A-Z]\s+[A-Z]{2,}", text)),
        "gutenberg": "PROJECT GUTENBERG" in text.upper(),
        "feedbooks": "feedbooks.com" in text.lower() or "loved this book" in text.lower(),
        "first_2": paras[:2],
        "last_2": paras[-2:],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--downloads-dir", type=Path, default=default_downloads_dir())
    parser.add_argument("--only", nargs="*", default=[])
    parser.add_argument("--show-samples", action="store_true")
    args = parser.parse_args()

    selected = BOOKS if not args.only else [b for b in BOOKS if b.stem in args.only]
    for spec in selected:
        src = args.downloads_dir / spec.source_name
        if not src.exists():
            raise FileNotFoundError(f"Missing source: {src}")
        text = spec.builder(args.downloads_dir)
        out = REPO_ROOT / "library" / spec.stem / f"{spec.stem}.txt"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        qa = qa_text(text)
        print(
            f"[{spec.priority:2d}] {spec.stem:24s} words={qa['words']:7,d} paras={qa['paras']:5d} "
            f"heads={qa['heads']:2d} hyph={qa['broken_hyph']:3d} drop={qa['split_dropcap']}/{qa['split_cap_word']} "
            f"pua={qa['pua']} cyr={qa['cyrillic']} neg={qa['neg']} gut={qa['gutenberg']} fb={qa['feedbooks']}"
        )
        if args.show_samples:
            print("    HEADS:", qa["head_samples"])
            print("    START:", [p[:110] for p in qa["first_2"]])
            print("    END  :", [p[:110] for p in qa["last_2"]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
