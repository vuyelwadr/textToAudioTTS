#!/usr/bin/env python3
"""Unit tests for chunk alignment audit, garble detection, and 30s ASR gap recovery."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import soundfile as sf

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import asr_gap_recovery as agr  # noqa: E402
import chunk_alignment_audit as caa  # noqa: E402
import make_autoscroll_video as mav  # noqa: E402


def _make_task(tmp_path: Path, idx: int, text: str) -> tuple[dict[str, object], Path, Path]:
    txt_dir = tmp_path / "chunks_txt"
    wav_dir = tmp_path / "chunks_wav"
    out_dir = tmp_path / "audit"
    txt_dir.mkdir(parents=True, exist_ok=True)
    wav_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    txt_path = txt_dir / f"chunk_{idx:04d}_abcd1234.txt"
    wav_path = wav_dir / f"chunk_{idx:04d}_abcd1234.wav"
    corr_path = out_dir / "corrected" / txt_path.name
    txt_path.write_text(text, encoding="utf-8")
    sf.write(wav_path, np.zeros(24000, dtype=np.float32), 24000)
    spans = caa.tokenize_text_with_spans(text)
    tokens = [s.normalized for s in spans]
    task: dict[str, object] = {
        "chunk_index": idx,
        "audio_path": str(wav_path),
        "text_path": str(txt_path),
        "corrected_text_path": str(corr_path),
        "current_text": text,
        "current_tokens": tokens,
        "current_token_spans": [(s.start, s.end) for s in spans],
        "candidate_token_map": {"current": tokens},
        "previous_chunk_index": idx - 1,
        "previous_tokens": [],
    }
    return task, wav_path, out_dir


def test_empty_asr_runtime_error_marks_blocking_without_crashing(tmp_path: Path):
    task, wav_path, out_dir = _make_task(tmp_path, 523, "She spoke clearly across the village square.")
    with (
        patch.object(caa, "transcribe_audio_words", side_effect=RuntimeError(f"no timed words were produced for {wav_path}")),
        patch.object(caa, "probe_audio_duration", return_value=163.84),
    ):
        res = caa._audit_chunk_task(
            task,
            transcription_model="small.en",
            device="cpu",
            cache_dir=str(out_dir / "cache"),
            previous_tail_tokens=40,
            trim_min_chars=80,
            trim_min_tokens=6,
            candidate_margin=0.08,
            replay_margin=0.05,
            min_current_score=0.70,
            min_expected_ratio=0.80,
            min_actual_ratio_for_truncation=0.85,
            decoder_ceiling_seconds=158.0,
            min_expected_ratio_hard=0.65,
        )
    assert res["status"] == "decoder_ceiling"
    assert res["blocking_reasons"]

    with (
        patch.object(caa, "transcribe_audio_words", side_effect=RuntimeError(f"no timed words were produced for {wav_path}")),
        patch.object(caa, "probe_audio_duration", return_value=18.5),
    ):
        res_short = caa._audit_chunk_task(
            task,
            transcription_model="small.en",
            device="cpu",
            cache_dir=str(out_dir / "cache"),
            previous_tail_tokens=40,
            trim_min_chars=80,
            trim_min_tokens=6,
            candidate_margin=0.08,
            replay_margin=0.05,
            min_current_score=0.70,
            min_expected_ratio=0.80,
            min_actual_ratio_for_truncation=0.85,
            decoder_ceiling_seconds=158.0,
            min_expected_ratio_hard=0.65,
        )
    assert res_short["status"] == "empty_transcript"
    assert res_short["blocking_reasons"]


def test_spelled_out_numbers_match_whisper_digits():
    text = "Maggie referred to the ninety-eight dollars and called it one hundred fifty-seven dollars."
    exp = [s.normalized for s in caa.tokenize_text_with_spans(text)]
    act = [s.normalized for s in caa.tokenize_text_with_spans("Maggie referred to the 98 dollars and called it 157 dollars")]
    score = caa.score_alignment(exp, act, label="current")
    assert score.score >= 0.99
    assert score.first_expected_index == 0
    assert score.last_expected_index == len(exp) - 1


def test_mid_chunk_garble_and_stall_detected_as_blocking(tmp_path: Path):
    words_txt = (
        "In this interpretation a view of the universe postulated by Feynman plays an important part "
        "Feynman suggests that the continuous spacetime world line of an electron weaves through history "
        "further suggests that the spacetime path interpretation beyond the light cone makes perfect sense "
        "when we examine quantum mechanics carefully and trace every single amplitude across time."
    )
    task, _, out_dir = _make_task(tmp_path, 213, words_txt)
    tokens = list(task["current_tokens"])
    timed = []
    t = 0.0
    for i, tok in enumerate(tokens):
        if 20 <= i < 40:
            t += 0.25 if i > 20 else 4.6  # simulate 4.6s garbled silence/static burst
            continue
        timed.append(mav.TimedWord(text=tok, normalized=tok, start=t, end=t + 0.25))
        t += 0.3

    with (
        patch.object(caa, "transcribe_audio_words", return_value=timed),
        patch.object(caa, "probe_audio_duration", return_value=t + 0.2),
    ):
        res = caa._audit_chunk_task(
            task,
            transcription_model="small.en",
            device="cpu",
            cache_dir=str(out_dir / "cache"),
            previous_tail_tokens=40,
            trim_min_chars=80,
            trim_min_tokens=6,
            candidate_margin=0.08,
            replay_margin=0.05,
            min_current_score=0.70,
            min_expected_ratio=0.80,
            min_actual_ratio_for_truncation=0.85,
            decoder_ceiling_seconds=158.0,
            min_expected_ratio_hard=0.65,
        )
    assert res["status"] == "garbled_audio_gap"
    assert res["max_asr_gap_seconds"] >= 4.0
    assert res["blocking_reasons"]


def test_foreign_language_passage_under_en_whisper_passes_without_gaps(tmp_path: Path):
    kreyol = (
        "It fuels the hardworking single mother. "
        "Di ye set kou kouto set kou ponya prete m terinn nan al vomi san ye. "
        "Men san make pou li mwen di ye set kou kouto set kou ponya."
    )
    task, _, out_dir = _make_task(tmp_path, 781, kreyol)
    tokens = list(task["current_tokens"])
    timed = []
    t = 0.0
    for i, tok in enumerate(tokens):
        spoken = "say" if tok in {"kouto", "ponya", "terinn"} else tok
        timed.append(mav.TimedWord(text=spoken, normalized=spoken, start=t, end=t + 0.25))
        t += 0.28
    with (
        patch.object(caa, "transcribe_audio_words", return_value=timed),
        patch.object(caa, "probe_audio_duration", return_value=t + 0.2),
    ):
        res = caa._audit_chunk_task(
            task,
            transcription_model="small.en",
            device="cpu",
            cache_dir=str(out_dir / "cache"),
            previous_tail_tokens=40,
            trim_min_chars=80,
            trim_min_tokens=6,
            candidate_margin=0.08,
            replay_margin=0.05,
            min_current_score=0.70,
            min_expected_ratio=0.80,
            min_actual_ratio_for_truncation=0.85,
            decoder_ceiling_seconds=158.0,
            min_expected_ratio_hard=0.65,
        )
    assert res["status"] == "ok"
    assert not res["blocking_reasons"]


def test_recover_asr_timing_gaps_splices_clean_slice_speech(tmp_path: Path):
    wav_path = tmp_path / "chunk_0452.wav"
    sr = 24000
    sf.write(wav_path, np.zeros(int(30.5 * sr), dtype=np.float32), sr)
    initial_words = [
        mav.TimedWord(f"w{i}", f"w{i}", i * 0.5, i * 0.5 + 0.4) for i in range(44)
    ] + [
        mav.TimedWord("world", "world", 22.0, 29.0),  # 7.0s stretched placeholder over 30s boundary
        mav.TimedWord("after", "after", 29.8, 30.2),
    ]

    class FakeModel:
        def transcribe(self, path, **_kwargs):
            # Slice covers [20.5, 30.5]; relative words land inside [22.0, 29.0].
            segs = [
                SimpleNamespace(
                    words=[
                        SimpleNamespace(word=" world", start=1.6, end=1.9),
                        SimpleNamespace(word=" young", start=2.5, end=2.9),
                        SimpleNamespace(word=" healers", start=3.5, end=4.0),
                        SimpleNamespace(word=" speak", start=5.0, end=5.5),
                    ]
                )
            ]
            return segs, None

    fixed = agr.recover_asr_timing_gaps(wav_path, initial_words, 30.5, FakeModel(), mav.normalize_alignment_token, mav.TimedWord)
    norms = [w.normalized for w in fixed[-6:]]
    assert norms == ["w43", "world", "young", "healers", "speak", "after"]
    assert all(b.start >= a.start for a, b in zip(fixed, fixed[1:]))
