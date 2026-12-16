#!/usr/bin/env python3
"""Shared ASR gap recovery, numeric normalization, and garble-detection helpers."""
from __future__ import annotations

from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
import re
import sys
import tempfile
from typing import Callable

import soundfile as sf

_ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
)
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


def _word_fields(item: object) -> tuple[str, str, float, float]:
    if isinstance(item, dict):
        return (
            str(item.get("text", "")),
            str(item.get("normalized", "")),
            float(item.get("start", 0.0)),
            float(item.get("end", 0.0)),
        )
    return str(item.text), str(item.normalized), float(item.start), float(item.end)


def find_timing_gap_windows(
    words_or_dicts: list[object],
    duration: float,
    *,
    gap_threshold: float = 2.5,
    word_dur_threshold: float = 2.5,
    tail_gap_threshold: float = 3.5,
) -> list[tuple[float, float]]:
    """Return merged (start, end) windows where Whisper skipped or stalled across audio."""
    if not words_or_dicts:
        return []
    raw_windows: list[tuple[float, float]] = []
    prev_end = 0.0
    for item in words_or_dicts:
        _, _, st, en = _word_fields(item)
        if st - prev_end >= gap_threshold:
            raw_windows.append((prev_end, st))
        if en - st >= word_dur_threshold:
            raw_windows.append((st, en))
        prev_end = max(prev_end, en)
    if duration > 0 and duration - prev_end >= tail_gap_threshold:
        raw_windows.append((prev_end, duration))
    if not raw_windows:
        return []
    merged: list[tuple[float, float]] = [raw_windows[0]]
    for w0, w1 in raw_windows[1:]:
        p0, p1 = merged[-1]
        if w0 <= p1 + 1.0:
            merged[-1] = (p0, max(p1, w1))
        else:
            merged.append((w0, w1))
    return merged


def cache_is_usable(
    cached: dict,
    audio_path: Path,
    probe_duration_fn: Callable[[Path], float],
) -> bool:
    """Return True if cached ASR payload already passed gap recovery or has no >=2.5s gaps."""
    words = cached.get("words", [])
    if not words:
        return False
    if cached.get("gap_recovery_v") == 1:
        return True
    try:
        duration = probe_duration_fn(audio_path)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"[asr-cache] failed to probe duration for {audio_path}: {exc}", file=sys.stderr)
        return True
    return not find_timing_gap_windows(words, duration)


def _transcribe_gap_slice(
    model: object,
    samples: object,
    sample_rate: int,
    g0: float,
    g1: float,
    duration: float,
    normalize_fn: Callable[[str], str],
    word_cls: type,
) -> list[object]:
    slice_start = max(0.0, g0 - 1.5)
    slice_end = min(duration if duration > 0 else len(samples) / float(sample_rate), g1 + 1.5)
    s0 = int(round(slice_start * sample_rate))
    s1 = min(len(samples), int(round(slice_end * sample_rate)))
    if s1 <= s0:
        return []
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
        sf.write(tmp.name, samples[s0:s1], sample_rate)
        segs, _ = model.transcribe(
            tmp.name,
            beam_size=5,
            word_timestamps=True,
            condition_on_previous_text=False,
            vad_filter=False,
        )
    recovered: list[object] = []
    for segment in segs:
        for word in getattr(segment, "words", None) or []:
            if word.start is None or word.end is None:
                continue
            normalized = normalize_fn(word.word)
            if not normalized:
                continue
            abs_start = slice_start + float(word.start)
            abs_end = slice_start + float(word.end)
            mid = 0.5 * (abs_start + abs_end)
            if mid < g0 - 0.05 or mid > g1 + 0.05:
                continue
            recovered.append(word_cls(text=word.word.strip(), normalized=normalized, start=abs_start, end=abs_end))
    return recovered


def _merge_recovered_words(
    timed_words: list[object],
    recovered: list[object],
    g0: float,
    g1: float,
    word_dur_threshold: float,
) -> list[object]:
    if not recovered:
        return timed_words
    kept = []
    for word in timed_words:
        overlaps = word.end > g0 - 0.05 and word.start < g1 + 0.05
        is_stretched = (word.end - word.start) >= word_dur_threshold and overlaps
        dup = any(rw.normalized == word.normalized and abs(rw.start - word.start) <= 0.25 for rw in recovered)
        if not is_stretched and not dup:
            kept.append(word)
    combined = kept + recovered
    combined.sort(key=lambda w: (w.start, w.end))
    return combined


def recover_asr_timing_gaps(
    audio_path: Path,
    timed_words: list[object],
    duration: float,
    model: object,
    normalize_fn: Callable[[str], str],
    word_cls: type,
    *,
    gap_threshold: float = 2.5,
    word_dur_threshold: float = 2.5,
    tail_gap_threshold: float = 3.5,
) -> list[object]:
    """Re-transcribe isolated sub-slices for >=2.5s ASR gaps caused by 30s Whisper windowing."""
    windows = find_timing_gap_windows(
        timed_words,
        duration,
        gap_threshold=gap_threshold,
        word_dur_threshold=word_dur_threshold,
        tail_gap_threshold=tail_gap_threshold,
    )
    if not windows or not audio_path.exists():
        return timed_words
    try:
        samples, sample_rate = sf.read(str(audio_path), always_2d=False)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"[asr-gap-recovery] skipping {audio_path}: {exc}", file=sys.stderr)
        return timed_words
    current = list(timed_words)
    for g0, g1 in windows:
        recovered = _transcribe_gap_slice(model, samples, sample_rate, g0, g1, duration, normalize_fn, word_cls)
        current = _merge_recovered_words(current, recovered, g0, g1, word_dur_threshold)
    return current


def expand_integer_token(num: int) -> list[str]:
    """Expand an integer 0..9999 into lowercase English cardinal words."""
    if num < 20:
        return [_ONES[num]]
    if num < 100:
        out = [_TENS[num // 10]]
        if num % 10:
            out.append(_ONES[num % 10])
        return out
    if num < 1000:
        out = [_ONES[num // 100], "hundred"]
        if num % 100:
            out.extend(expand_integer_token(num % 100))
        return out
    out = [*expand_integer_token(num // 1000), "thousand"]
    if num % 1000:
        out.extend(expand_integer_token(num % 1000))
    return out


def expand_numeric_tokens_with_indices(tokens: list[str]) -> tuple[list[str], list[int]]:
    """Expand integer tokens into English words while mapping back to original token indices."""
    expanded: list[str] = []
    index_map: list[int] = []
    for orig_idx, tok in enumerate(tokens):
        if tok.isdigit() and len(tok) <= 4:
            words = expand_integer_token(int(tok))
            expanded.extend(words)
            index_map.extend([orig_idx] * len(words))
        else:
            expanded.append(tok)
            index_map.append(orig_idx)
    return expanded, index_map


@lru_cache(maxsize=1)
def english_word_set() -> frozenset[str]:
    dict_path = Path("/usr/share/dict/words")
    if not dict_path.exists():
        return frozenset()
    return frozenset(
        line.strip().lower()
        for line in dict_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        if line.strip()
    )


def non_english_token_ratio(tokens: list[str]) -> float:
    vocab = english_word_set()
    if not vocab:
        return 0.0
    alpha = [tok for tok in tokens if len(tok) >= 3 and re.fullmatch(r"[a-z']+", tok)]
    if len(alpha) < 5:
        return 0.0
    oov = sum(1 for tok in alpha if tok.strip("'") not in vocab)
    return oov / len(alpha)


def timing_gap_metrics(timed_words: list[object], duration: float) -> tuple[float, float, float]:
    """Return (max_asr_gap_seconds, max_word_duration_seconds, tail_gap_seconds)."""
    if not timed_words:
        return 0.0, 0.0, max(0.0, duration)
    max_gap = 0.0
    max_wdur = 0.0
    prev_end = 0.0
    for item in timed_words:
        _, _, st, en = _word_fields(item)
        max_gap = max(max_gap, st - prev_end)
        max_wdur = max(max_wdur, en - st)
        prev_end = max(prev_end, en)
    tail_gap = max(0.0, duration - prev_end) if duration > 0 else 0.0
    return max_gap, max_wdur, tail_gap


def unmatched_run_metrics(
    expected_tokens: list[str],
    actual_tokens: list[str],
    *,
    is_foreign_passage: bool = False,
) -> tuple[int, int]:
    """Return longest contiguous unmatched English expected/actual run in original token units."""
    exp_ex, exp_map = expand_numeric_tokens_with_indices(expected_tokens)
    act_ex, act_map = expand_numeric_tokens_with_indices(actual_tokens)
    matcher = SequenceMatcher(a=exp_ex, b=act_ex, autojunk=False)
    max_exp = 0
    max_act = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if i2 > i1:
            orig_idxs = sorted(set(exp_map[i1:i2]))
            seg = [expected_tokens[k] for k in orig_idxs]
            if not is_foreign_passage and non_english_token_ratio(seg) < 0.35:
                max_exp = max(max_exp, len(orig_idxs))
        if j2 > j1:
            orig_a = sorted(set(act_map[j1:j2]))
            max_act = max(max_act, len(orig_a))
    return max_exp, max_act
