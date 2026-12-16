#!/usr/bin/env python3
"""Scrub residual OCR running heads, page numbers, and OCR glitches from Talbot text."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from ocr_cleanup import fix_c_to_e_ocr, load_inflected_english  # noqa: E402

RUNNING_HEAD_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat, re.IGNORECASE)
    for pat in (
        r"^(?:\d+|[I|1]{1,3})?[^\w]{0,4}\s*MYSTICISM\s+AN[DO]\s+TH[EF]\.?\s+NEW\s+PH\s*YSICS(?:\s+REVISITED)?(?:\s+[I|1\d$lJQ]{1,4})?$",
        r"^OBSERVER\s+AND\s+PARTICIPANT\s+[0-9IJl$]{1,4}$",
        r"^A\s+HOLOGRAPHIC\s+MOD(?:EL|El|E!)\s+OF\s+CONSCIOUSNESS\s+[0-9IJl$]{1,4}$",
        r"^SUP[EF]RSPAC[EF]\.?\s+[0-9IJl$]{1,4}$",
        r"^BEYOND\s+THE\s+LIGHT\s+CONE\s+[0-9IJl$]{1,4}$",
        r"^THE\s+SHAPE\s+OF\s+(?:TIME|11ME)\s+[0-9IJl$]{1,4}$",
        r"^TANTRA\s+AND\s+QUANTUM\s+THEORY\s+[0-9IJl$]{1,4}$",
        r"^THE\s+INTER[PF\.]+NETRA[1T]\s*ING\s+UNIVERSES\s+[0-9IJl$]{1,4}$",
        r"^THE\s+REA[LH!1][I1T]+Y-?STRUCTUR[EF]\.?R?\s+[0-9IJl$]{1,4}$",
        r"^THE\s+NEW\s+COSMOLOGY\s+(?:r\s+)?[0-9IJl$Q!]{1,5}$",
        r"^AN\s+AFTERNOTE\s+ON\s+LANGUAGE\s+[0-9IJl$]{1,4}$",
        r"^REVISITED\s+[I|1\d$ly]{1,5}$",
        r"^GLOSSARY\s+OF\s+SCIENTIFIC\s+TERMS\s+[0-9IJl$]{1,4}$",
        r"^Fig\.\s*[0-9l]{1,2}\.?[-.]?$",
    )
)

LINE_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("SUPERSPACE VERSUS THE A K AS A", "SUPERSPACE VERSUS THE AKASA"),
    ("QUANTUM INNERCONNECTEDNESS AND", "QUANTUM INTERCONNECTEDNESS AND"),
    ("WHATHASCHANGED TODAY", "WHAT HAS CHANGED TODAY"),
    ("G/1RHGE MECHANICS AT THE EDGE OF A", "GARAGE MECHANICS AT THE EDGE OF A"),
    ("P.4SS/OX/1T/1 DISTANCE", "PASSION AT A DISTANCE"),
    ("NONLOCAL FISH AND THE UNIVERSE .45 .4", "NONLOCAL FISH AND THE UNIVERSE AS A"),
    ("USING QUANTUM INTERCONNECTEDNESS >IS 4N", "USING QUANTUM INTERCONNECTEDNESS AS AN"),
    ("INTERGALACT1C TELEGRAPH SYSTEM", "INTERGALACTIC TELEGRAPH SYSTEM"),
    ("REAL1TY", "REALITY"),
    ("11ME", "TIME"),
)

EXACT_BODY_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("4n intergalactic", "an intergalactic"),
    ("4n ", "an "),
    ("ceeases", "ceases"),
    ("in6nity", "infinity"),
    ("niiniblackholes", "miniblackholes"),
    ("Miniblackltoles", "Miniblackholes"),
    ("Psychocnergctic", "Psychoenergetic"),
    ("psychokinctic", "psychokinetic"),
    ("rctrocausality", "retrocausality"),
    ("omnijcctivc", "omnijective"),
    ("omnijcct", "omniject"),
    ("supcrconscient", "superconscient"),
    ("hypcrplanetary", "hyperplanetary"),
    ("realncss", "realness"),
    ("rcalness", "realness"),
    ("wavelikc", "wavelike"),
    ("foamlikc", "foamlike"),
    ("wavejunction", "wavefunction"),
    ("discov ered", "discovered"),
    ("deter mine", "determine"),
    ("indeter ministic", "indeterministic"),
    ("experi enc", "experienc"),
    ("implica tions", "implications"),
    ("instan taneously", "instantaneously"),
    ("Equilib rium", "Equilibrium"),
    ("faster-than-hght", "faster-than-light"),
    ("expenment", "experiment"),
    ("aquanum", "aquarium"),
    ("panicles", "particles"),
    ("197J", "1973"),
    ("i99i", "1991"),
    ("t9i9jung", "1919 Jung"),
    ("confuse rhe two", "confuse the two"),
    ("can sec ", "can see "),
)

EXACT_WORD_REGEXES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\barc\b"), "are"),
    (re.compile(r"\bArc\b"), "Are"),
    (re.compile(r"\bdocs\b"), "does"),
    (re.compile(r"\bDocs\b"), "Does"),
    (re.compile(r"\bwc\b"), "we"),
    (re.compile(r"\bWc\b"), "We"),
    (re.compile(r"\bsenes\b"), "series"),
    (re.compile(r"\bficld\b"), "field"),
    (re.compile(r"\bBlofcld\b"), "Blofeld"),
    (re.compile(r"\bEvcrctt\b"), "Everett"),
    (re.compile(r"\bWheclcr\b"), "Wheeler"),
    (re.compile(r"\bBirbcck\b"), "Birkbeck"),
    (re.compile(r"\bBcrtalanffy\b"), "Bertalanffy"),
    (re.compile(r"\bLcttres\b"), "Lettres"),
    (re.compile(r"\bBattclle\b"), "Battelle"),
    (re.compile(r"\bSatprcm\b"), "Satprem"),
    (re.compile(r"\bsdence\b"), "science"),
)


def _is_running_head(stripped: str) -> bool:
    if not stripped or len(stripped) > 95:
        return False
    return any(rx.match(stripped) for rx in RUNNING_HEAD_PATTERNS)


def _should_rejoin_paragraph(prev_para: str, next_para: str) -> bool:
    if not prev_para or not next_para:
        return False
    if prev_para.endswith((".", "!", "?", ":", ";", "”", "’", '"', "'")):
        return False
    return next_para[0].islower()


def clean_talbot_text(raw: str) -> tuple[str, dict[str, int]]:
    """Remove Talbot running heads, rejoin interrupted paragraphs, and repair OCR typos."""
    vocab = load_inflected_english()
    paras: list[str] = []
    removed_heads = 0
    rejoined = 0
    join_next = False

    for line in raw.replace("\r\n", "\n").replace("\r", "\n").splitlines():
        s = re.sub(r"\s+", " ", line).strip()
        if not s:
            continue
        for old, new in LINE_REPLACEMENTS:
            s = s.replace(old, new)
        if _is_running_head(s):
            removed_heads += 1
            join_next = True
            continue
        for old, new in EXACT_BODY_REPLACEMENTS:
            s = s.replace(old, new)
        for rx, rep in EXACT_WORD_REGEXES:
            s = rx.sub(rep, s)
        s = fix_c_to_e_ocr(s, vocab)
        if paras and (join_next or _should_rejoin_paragraph(paras[-1], s)):
            paras[-1] = f"{paras[-1]} {s}"
            rejoined += 1
        else:
            paras.append(s)
        join_next = False

    cleaned = "\n\n".join(paras) + "\n"
    return cleaned, {"removed_heads": removed_heads, "rejoined_paras": rejoined, "words": len(cleaned.split())}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=REPO_ROOT / "library" / "mysticismAndNewPhysics" / "mysticismAndNewPhysics.raw_backup.txt",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "library" / "mysticismAndNewPhysics" / "mysticismAndNewPhysics.txt",
    )
    args = parser.parse_args()
    cleaned, stats = clean_talbot_text(args.input.read_text(encoding="utf-8"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(cleaned, encoding="utf-8")
    print(f"[talbot_clean] wrote {args.output} stats={stats}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
