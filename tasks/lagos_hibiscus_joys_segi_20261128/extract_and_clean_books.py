#!/usr/bin/env python3
"""Extract and clean the 4 new Downloads books into library/<book>/<book>.txt."""

from __future__ import annotations

import re
import sys
import zipfile
from pathlib import Path

import fitz
from bs4 import BeautifulSoup

REPO_ROOT = Path(__file__).resolve().parents[2]
DOWNLOADS = Path("/Users/ruwodda/Downloads")
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import make_autoscroll_video as mav
from textChunkingAdapter import WebTTSChunker

LIGATURE_MAP = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "ft",
    "\ufb06": "st",
}

PART_ORDINAL = {
    1: "Part One",
    2: "Part Two",
    3: "Part Three",
    4: "Part Four",
}


def repair_ligatures_and_ws(text: str) -> str:
    for src, dst in LIGATURE_MAP.items():
        text = text.replace(src, dst)
    return text.replace("\xa0", " ").replace("\u200b", "")


def collapse_ws(text: str) -> str:
    return re.sub(r"\s+", " ", repair_ligatures_and_ws(text)).strip()


def smart_title_case(raw: str) -> str:
    words = raw.strip().split()
    out = []
    for i, w in enumerate(words):
        sub = w.lower()
        # Uppercase first letter of each hyphenated component
        pieces = []
        for j, seg in enumerate(sub.split("-")):
            if seg:
                # Keep trailing 's lowercase
                seg = re.sub(
                    r"^([a-z\u00e0-\u024f])(.*)$",
                    lambda m: m.group(1).upper() + m.group(2),
                    seg,
                )
            pieces.append(seg)
        out.append("-".join(pieces))
    return " ".join(out)


def clean_soup_blocks(html_bytes: bytes) -> list[tuple[str, tuple[str, ...], str]]:
    soup = BeautifulSoup(html_bytes, "html.parser")
    body = soup.body or soup
    for br in body.find_all("br"):
        br.replace_with(" ")
    blocks: list[tuple[str, tuple[str, ...], str]] = []
    target_tags = body.find_all(["h1", "h2", "h3", "p", "blockquote"])
    target_set = set(map(id, target_tags))
    for tag in target_tags:
        # Avoid double-extracting <p> inside <blockquote> or similar nested tags
        if any(id(parent) in target_set for parent in tag.parents):
            continue
        cls = tuple(tag.get("class") or ())
        text = collapse_ws(tag.get_text("", strip=False))
        if text:
            blocks.append((tag.name, cls, text))
    return blocks


def extract_lagos() -> Path:
    ep = DOWNLOADS / "Nearly All the Men in Lagos Are Mad (Damilare Kuku).epub"
    out_path = REPO_ROOT / "library" / "nearlyAllTheMenInLagosAreMad" / "nearlyAllTheMenInLagosAreMad.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    paras: list[str] = []
    with zipfile.ZipFile(ep) as z:
        for story_idx, part_num in enumerate(range(3, 15), start=1):
            fn = f"text/part{part_num:04d}.html"
            for _tag, cls, text in clean_soup_blocks(z.read(fn)):
                if "title" in cls:
                    paras.append(f"Chapter {story_idx}: {text}")
                else:
                    paras.append(text)
    out_path.write_text("\n\n".join(paras) + "\n", encoding="utf-8")
    return out_path


def extract_purple_hibiscus() -> Path:
    ep = DOWNLOADS / "Purple Hibiscus (Chimamanda Ngozi Adichie).epub"
    out_path = REPO_ROOT / "library" / "purpleHibiscus" / "purpleHibiscus.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    part_files = {
        3: 1,
        5: 2,
        15: 3,
        19: 4,
    }
    paras: list[str] = []
    with zipfile.ZipFile(ep) as z:
        for idx in range(3, 21):
            fn = f"index_split_{idx:03d}.html"
            blocks = clean_soup_blocks(z.read(fn))
            if idx in part_files:
                part_no = part_files[idx]
                part_texts = [t for _tag, _cls, t in blocks]
                assert len(part_texts) == 2, f"Unexpected part blocks in {fn}: {part_texts}"
                paras.append(f"{PART_ORDINAL[part_no]}: {smart_title_case(part_texts[0])}")
                paras.append(part_texts[1])
            else:
                for _tag, _cls, text in blocks:
                    paras.append(text)
    out_path.write_text("\n\n".join(paras) + "\n", encoding="utf-8")
    return out_path


def extract_joys_of_motherhood() -> Path:
    ep = DOWNLOADS / "The Joys of Motherhood (Buchi Emecheta).epub"
    out_path = REPO_ROOT / "library" / "joysOfMotherhood" / "joysOfMotherhood.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    paras: list[str] = []
    skip_exact = {"Front matter", "Main text", "To all mothers", "(c) Buchi Emecheta 1979"}
    with zipfile.ZipFile(ep) as z:
        for fn in ["index_split_000.html", "index_split_001.html", "index_split_002.html"]:
            for _tag, cls, text in clean_soup_blocks(z.read(fn)):
                cleaned = re.sub(r"\s*\[Page\s*\d+\s*\]\s*", " ", text)
                cleaned = collapse_ws(cleaned)
                if not cleaned or cleaned in skip_exact:
                    continue
                if "block_3" in cls:
                    m = re.match(r"^(\d+)\s+(.+)$", cleaned)
                    if m:
                        cleaned = f"Chapter {m.group(1)}: {m.group(2)}"
                paras.append(cleaned)
    out_path.write_text("\n\n".join(paras) + "\n", encoding="utf-8")
    return out_path


def extract_baba_segi() -> Path:
    pdf_path = DOWNLOADS / "The Secret Lives Of Baba Segis Wives (Lola Shoneyin, Titilola Alexandrah Shoneyin).pdf"
    out_path = REPO_ROOT / "library" / "secretLivesOfBabaSegisWives" / "secretLivesOfBabaSegisWives.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(pdf_path)
    # Build ordered (is_heading, is_page_first, text) entries across pages 9..195 (0-based 8..194)
    paras: list[tuple[bool, str]] = []
    pending_chapter: str | None = None

    for pno in range(8, 195):
        raw_blocks = sorted(doc[pno].get_text("blocks"), key=lambda b: (round(b[1], 1), round(b[0], 1)))
        page_blocks: list[str] = []
        for b in raw_blocks:
            txt = repair_ligatures_and_ws(b[4]).strip()
            if not txt:
                continue
            # All 11 hyphenated linebreaks in this PDF are real compound words.
            txt = re.sub(r"([A-Za-z0-9])-\s*\n\s*([A-Za-z0-9])", r"\1-\2", txt)
            txt = re.sub(r"\s*\n\s*", " ", txt)
            txt = re.sub(r"\s+", " ", txt).strip()
            # Fix PDF space right after opening curly quote and 1 space before closing quote
            txt = re.sub(r"([“‘])\s+", r"\1", txt)
            txt = re.sub(r"\s+([”’])", r"\1", txt)
            if txt:
                page_blocks.append(txt)

        for idx_on_page, blk in enumerate(page_blocks):
            if pending_chapter is not None:
                paras.append((True, f"{smart_title_case(pending_chapter)}: {smart_title_case(blk)}"))
                pending_chapter = None
                continue
            if re.fullmatch(r"CHAPTER\s+[A-Z-]+", blk):
                pending_chapter = blk
                continue
            # If first block on new page continues an unfinished sentence from previous page, join cleanly
            if (
                idx_on_page == 0
                and paras
                and not paras[-1][0]
                and not re.search(r"[.!?…\"”’:\u2014]$", paras[-1][1])
            ):
                prev_h, prev_t = paras[-1]
                paras[-1] = (prev_h, f"{prev_t} {blk}")
            else:
                paras.append((False, blk))

    if pending_chapter is not None:
        paras.append((True, smart_title_case(pending_chapter)))

    out_path.write_text("\n\n".join(t for _, t in paras) + "\n", encoding="utf-8")
    return out_path


def validate_book(label: str, path: Path, *, expected_chapters: int, forbidden: list[str]) -> None:
    text = path.read_text(encoding="utf-8")
    for bad in forbidden:
        assert not re.search(bad, text, re.IGNORECASE), f"{label}: matched forbidden pattern {bad!r}"

    blocks = mav.parse_blocks(text)
    block_spans = mav.build_block_spans(blocks)
    chapters = mav.build_chapters(block_spans)
    chunker = WebTTSChunker(max_chunk_size=850, min_chunk_size=200)
    chunks = chunker.chunk_text_optimized(text)
    max_len = max(len(c["text"]) for c in chunks)
    words = len(text.split())
    print(
        f"[{label}] path={path.relative_to(REPO_ROOT)} bytes={path.stat().st_size} "
        f"words={words} blocks={len(blocks)} chapters={len(chapters)}/{expected_chapters} "
        f"chunks={len(chunks)} max_chunk={max_len}"
    )
    assert len(chapters) == expected_chapters, (
        f"{label}: expected {expected_chapters} chapters, got {len(chapters)}: {[c.title for c in chapters]}"
    )
    for c in chapters:
        print(f"    ch[{c.index}] = {c.title!r}")


def main() -> None:
    lagos = extract_lagos()
    hibiscus = extract_purple_hibiscus()
    joys = extract_joys_of_motherhood()
    baba_segi = extract_baba_segi()

    validate_book(
        "lagos",
        lagos,
        expected_chapters=12,
        forbidden=[r"MASOBE", r"\bAcknowledgements\b", r"\bO ne night\b", r"About the Author"],
    )
    validate_book(
        "hibiscus",
        hibiscus,
        expected_chapters=4,
        forbidden=[r"\bACKNOWLEDGMENTS\b", r"HarperCollins", r"Half of a Yellow Sun"],
    )
    validate_book(
        "joys",
        joys,
        expected_chapters=18,
        forbidden=[r"\[Page\s*\d+", r"Front matter", r"Main text", r"Buchi Emecheta 1979"],
    )
    validate_book(
        "baba_segi",
        baba_segi,
        expected_chapters=28,
        forbidden=[r"ACKNOWLEDGMENTS", r"HarperCollins", r"[“‘]\s+", r"\s+[”’]"],
    )


if __name__ == "__main__":
    main()
