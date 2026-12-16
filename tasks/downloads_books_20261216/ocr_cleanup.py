#!/usr/bin/env python3
"""Shared OCR cleanup helpers (dictionary c->e repair and Alchemy OCR fixes)."""
from __future__ import annotations

from pathlib import Path
import re
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from asr_gap_recovery import english_word_set  # noqa: E402

ALCHEMY_OCR_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    (",ia [2)", "(2)"),
    ("Govcrnmcnt", "Government"),
    ("Governmcnt", "Government"),
    ("Covcrnmcnt", "Government"),
    ("dcnominator", "denominator"),
    ("30-ycnr", "30-year"),
    ("4-ycar", "4-year"),
    ("30-ycar", "30-year"),
    ("convcrsion", "conversion"),
    ("cffcct", "effect"),
    ("givcn", "given"),
    ("yicld", "yield"),
    ("instancc.", "instance,"),
    ("instancc", "instance"),
    ("SlOO", "$100"),
    ("facc", "face"),
    ("vnluc", "value"),
    ("valuc", "value"),
    ("Notcs", "Notes"),
    ("cquivalcnt", "equivalent"),
    ("markct", "market"),
    ("Japancsc", "Japanese"),
    ("japancsc", "Japanese"),
    ("Futurcs", "Futures"),
    ("havc", "have"),
    ("considcrably", "considerably"),
    ("cbnsiderably", "considerably"),
    ("lcss", "less"),
    ("diffcrcncc", "difference"),
    ("differcncc", "difference"),
    ("wcck", "week"),
    ("JANUARY 1 1,1986 t", "JANUARY 11, 1986"),
    ("W87.", "1987."),
    ("stbcks", "stocks"),
    ("assoekted", "associated"),
    ("forcss:", "forces:"),
    ("scie2iists", "scientists"),
    ("pric2s", "prices"),
    ("chgnging", "changing"),
    ("curr6nt", "current"),
    ("boorntbust", "boom-bust"),
    ("vcrhich", "which"),
    ("ecacorny", "economy"),
    ("mechhism", "mechanism"),
    ("alreadysrnder", "already under"),
    ("thc ", "the "),
)


def load_inflected_english(extra_words: set[str] | None = None) -> set[str]:
    words = set(english_word_set())
    dict_path = Path("/usr/share/dict/words")
    if dict_path.exists():
        words.update(w.strip().lower() for w in dict_path.read_text(errors="ignore").splitlines() if w.strip())
    if extra_words:
        words.update(extra_words)
    return words


def is_known_word(word_lower: str, vocab: set[str]) -> bool:
    if word_lower in vocab:
        return True
    for suffix in ("s", "es", "ed", "d", "ing", "er", "est", "ly"):
        if word_lower.endswith(suffix) and len(word_lower) > len(suffix) + 2:
            stem = word_lower[: -len(suffix)]
            if stem in vocab or (suffix in {"ed", "ing", "er"} and f"{stem}e" in vocab):
                return True
    return False


def fix_c_to_e_ocr(text: str, vocab: set[str]) -> str:
    """Repair single-word OCR e->c substitutions when uniquely validated against English vocab."""
    def _replace(match: re.Match[str]) -> str:
        word = match.group(1)
        wl = word.lower()
        if "c" not in wl or len(wl) <= 2 or is_known_word(wl, vocab):
            return word
        c_pos = [idx for idx, ch in enumerate(wl) if ch == "c"]
        if len(c_pos) > 4:
            return word
        hits: list[str] = []
        for mask in range(1, 1 << len(c_pos)):
            chars = list(wl)
            orig = list(word)
            for bit, pos in enumerate(c_pos):
                if mask & (1 << bit):
                    chars[pos] = "e"
                    orig[pos] = "E" if orig[pos].isupper() else "e"
            if is_known_word("".join(chars), vocab):
                hits.append("".join(orig))
        return hits[0] if len(hits) == 1 else word

    return re.sub(r"\b([A-Za-z]+)\b", _replace, text)


def fix_alchemy_ocr(text: str) -> str:
    for old, new in ALCHEMY_OCR_REPLACEMENTS:
        text = text.replace(old, new)
    text = re.sub(r"(?m)(?<=[\s,])\:he\s+", "the ", text)
    text = re.sub(
        r"\barc\b(?=\s+(?:reduced|equivalent|made|not|now|still|also|only|all)\b)",
        "are",
        text,
        flags=re.IGNORECASE,
    )
    text = text.replace("tkie ", "the ").replace("Fre2ch ", "French ")
    return re.sub(
        r"\b1\s+(?=(?:was|am|had|have|can|will|would|could|should|did|do|think|thought|decided|managed|expect|believe|made)\b)",
        "I ",
        text,
    )
