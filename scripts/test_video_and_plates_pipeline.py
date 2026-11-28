#!/usr/bin/env python3
"""Unit tests for the autoscroll video timing sync and illustration plates pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
from PIL import Image

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_plates_manifest as bpm
import make_autoscroll_video as mav


def test_parse_illustration_markers_collects_multi_paragraph_context_for_short_lines():
    text = (
        'He asked whether the surfaces stayed level.\n\n'
        '"Yes."\n\n'
        '[Illustration: Fig. 18. E, water surface.]\n\n'
        'Next paragraph begins here.'
    )
    markers = bpm.parse_illustration_markers(text)
    assert len(markers) == 1
    assert markers[0]["caption"] == "Fig. 18. E, water surface."
    assert "surfaces stayed level" in markers[0]["after_text_snippet"]
    assert markers[0]["after_text_snippet"].endswith('"Yes."')


def test_list_plate_images_sorts_mixed_prefixes_numerically(tmp_path: Path):
    names = ["gs1000.jpg", "gs1010.jpg", "m1011.png", "gs1012.jpg", "m1020.png", "gs1025a.png", "gs1025b.png"]
    for name in names:
        (tmp_path / name).write_bytes(b"img")

    ordered = [path.name for path in bpm.list_plate_images_from_dir(tmp_path)]
    assert ordered == ["gs1000.jpg", "gs1010.jpg", "m1011.png", "gs1012.jpg", "m1020.png", "gs1025a.png", "gs1025b.png"]


def test_extract_fig_keys_handles_lists_and_ranges():
    keys = bpm.expand_fig_keys(bpm.extract_fig_keys("FIGS. 4-7, 18 and 19. FORMS"))
    for num in ("4", "5", "6", "7", "18", "19"):
        assert num in keys


def test_inject_image_blocks_is_monotonic_and_keeps_trailing_unmatched_at_end(tmp_path: Path):
    plates = []
    for name in ("p0.png", "p1.png", "p2.png", "p3_extra.png"):
        path = tmp_path / name
        Image.new("RGB", (200, 120), (100, 100, 100)).save(path)
        plates.append(path)

    clean_text = (
        'Chapter 1\n\n'
        'He said "Yes." at the doorway.\n\n'
        'Many chapters later they stood at the brine tube.\n\n'
        '"Yes."\n\n'
        'Closing words of the book.'
    )
    blocks = mav.parse_blocks(clean_text)
    specs = [
        mav.PlateSpec(path=plates[0], caption="Intro", after_text_snippet="Chapter 1"),
        mav.PlateSpec(
            path=plates[1],
            caption="Brine tube",
            after_text_snippet="Many chapters later they stood at the brine tube.",
        ),
        mav.PlateSpec(path=plates[2], caption="Second Yes", after_text_snippet='"Yes."'),
        mav.PlateSpec(path=plates[3], caption="", after_text_snippet=""),
    ]
    merged = mav.inject_image_blocks(blocks, specs, clean_text)
    image_indices = [(b.index, Path(b.text).name) for b in merged if b.kind == "image"]
    # p2 ("Yes.") must land AFTER p1 (not rewind to Chapter 1's "Yes."),
    # and p3_extra (empty snippet) must stay after p2 rather than jumping to index 0.
    assert [idx for idx, _ in image_indices] == sorted(idx for idx, _ in image_indices)
    assert image_indices[1][0] > 1
    assert image_indices[2][0] > image_indices[1][0]
    assert image_indices[3][0] >= image_indices[2][0]


def test_expand_image_line_timing_and_scroll_anchors_never_overlap_or_lag():
    blocks = [
        mav.Block(index=0, kind="paragraph", text="Before image", source_text="Before image", word_count=2, top_y=100, height=60),
        mav.Block(index=1, kind="image", text="img1.png", source_text="", word_count=16, top_y=200, height=700, caption="Fig 1"),
        mav.Block(index=2, kind="image", text="img2.png", source_text="", word_count=16, top_y=940, height=700, caption="Fig 2"),
        mav.Block(index=3, kind="paragraph", text="After image immediately", source_text="After image immediately", word_count=3, top_y=1680, height=60),
        mav.Block(index=4, kind="paragraph", text="With real pause before", source_text="With real pause before", word_count=4, top_y=1800, height=60),
        mav.Block(index=5, kind="image", text="img3.png", source_text="", word_count=16, top_y=1900, height=600, caption="Fig 3"),
        mav.Block(index=6, kind="paragraph", text="Resuming speech", source_text="Resuming speech", word_count=2, top_y=2540, height=60),
    ]
    lines = [
        mav.LineLayout(index=0, block_index=0, line_index=0, text="Before image", top_y=100, height=50, width=300, word_count=2, start=0.0, end=2.0),
        mav.LineLayout(index=1, block_index=1, line_index=0, text="", top_y=200, height=700, width=800, word_count=16, start=2.0, end=2.0),
        mav.LineLayout(index=2, block_index=2, line_index=0, text="", top_y=940, height=700, width=800, word_count=16, start=2.0, end=2.0),
        mav.LineLayout(index=3, block_index=3, line_index=0, text="After image immediately", top_y=1680, height=50, width=400, word_count=3, start=2.0, end=4.0),
        mav.LineLayout(index=4, block_index=4, line_index=0, text="With real pause before", top_y=1800, height=50, width=420, word_count=4, start=4.0, end=6.0),
        mav.LineLayout(index=5, block_index=5, line_index=0, text="", top_y=1900, height=600, width=800, word_count=16, start=6.0, end=7.0),
        mav.LineLayout(index=6, block_index=6, line_index=0, text="Resuming speech", top_y=2540, height=50, width=350, word_count=2, start=7.0, end=9.0),
    ]

    updated = mav.expand_image_line_timing(lines, blocks)
    # Zero-gap images (1, 2) must stay at 2.0..2.0 instead of overlapping line 3 (2.0..4.0)
    assert updated[1].start == 2.0 and updated[1].end == 2.0
    assert updated[2].start == 2.0 and updated[2].end == 2.0
    # Real 1.0s gap image (5) uses available gap [6.0, 7.0] without passing 7.0
    assert updated[5].start == 6.0 and updated[5].end == 7.0
    # All lines remain monotonic non-overlapping in start/end
    for prev, nxt in zip(updated, updated[1:]):
        assert prev.end <= nxt.start + 1e-9

    anchors = mav.build_line_scroll_anchors(updated, viewport_height=1080, focus_line_ratio=0.62, document_height=3200, blocks=blocks)
    times = [t for t, _ in anchors]
    assert times == sorted(times)


def test_fill_missing_word_timings_never_overflows_right_anchor_on_zero_gap():
    expected = ["first", "unmatched1", "unmatched2", "second", "third"]
    # Known words: index 0 ends at 1.0, index 3 starts at 1.0 (zero interior gap!)
    starts = [0.2, None, None, 1.0, 1.5]
    ends = [1.0, None, None, 1.4, 2.0]
    resolved_s, resolved_e = mav.fill_missing_word_timings(starts, ends, expected, duration=2.5)
    assert resolved_e[2] <= resolved_s[3]
    assert resolved_e[4] <= 2.5


def test_assign_line_timing_from_chunk_asr_splits_cross_chunk_lines(tmp_path: Path):
    source_text = "alpha beta gamma delta epsilon zeta eta theta"
    blocks = mav.parse_blocks(source_text)
    block_spans = mav.build_block_spans(blocks)
    # Simulate 2 wrapped lines inside a single block where line 0 crosses chunk boundary after "beta".
    lines = [
        mav.LineLayout(index=0, block_index=0, line_index=0, text="alpha beta gamma delta", top_y=100, height=50, width=400, word_count=4),
        mav.LineLayout(index=1, block_index=0, line_index=1, text="epsilon zeta eta theta", top_y=160, height=50, width=400, word_count=4),
    ]
    c0_text = "alpha beta"
    c1_text = "gamma delta epsilon zeta eta theta"
    chunk_spans = [
        (0, len(c0_text)),
        (len("alpha beta "), len(source_text)),
    ]
    chunk_timings = [
        mav.ChunkTiming(chunk_index=0, start_offset=0, end_offset=len(c0_text), chapter_index=0, start_time=0.0, end_time=1.0),
        mav.ChunkTiming(chunk_index=1, start_offset=chunk_spans[1][0], end_offset=chunk_spans[1][1], chapter_index=0, start_time=1.0, end_time=4.0),
    ]
    wav0 = tmp_path / "chunk_0000.wav"
    wav1 = tmp_path / "chunk_0001.wav"
    wav0.write_bytes(b"0")
    wav1.write_bytes(b"1")

    def fake_transcribe(audio_path: Path, **_kwargs):
        if audio_path == wav0:
            return [
                mav.TimedWord("alpha", "alpha", 0.0, 0.4),
                mav.TimedWord("beta", "beta", 0.4, 0.9),
            ]
        return [
            mav.TimedWord("gamma", "gamma", 0.1, 0.6),
            mav.TimedWord("delta", "delta", 0.6, 1.1),
            mav.TimedWord("epsilon", "epsilon", 1.1, 1.6),
            mav.TimedWord("zeta", "zeta", 1.6, 2.0),
            mav.TimedWord("eta", "eta", 2.0, 2.5),
            mav.TimedWord("theta", "theta", 2.5, 2.9),
        ]

    with patch.object(mav, "transcribe_audio_words", side_effect=fake_transcribe):
        resolved, match_ratio = mav.assign_line_timing_from_chunk_asr(
            lines,
            block_spans,
            chunk_spans,
            chunk_timings,
            {0: wav0, 1: wav1},
            model_name="tiny.en",
            device="cpu",
            workers="1",
        )

    assert match_ratio > 0.99
    # Line 0 ("alpha beta gamma delta") spans chunk 0 [0.0..1.0] into chunk 1 (+1.0s => delta ends at 2.1s)!
    assert resolved[0].start == 0.0
    assert abs(resolved[0].end - 2.1) < 1e-6
    assert abs(resolved[1].start - 2.1) < 1e-6
    assert abs(resolved[1].end - 4.0) < 1e-6


def test_build_chapter_pause_audio_is_sample_exact(tmp_path: Path):
    sr = 24000
    w0 = tmp_path / "c0.wav"
    w1 = tmp_path / "c1.wav"
    w2 = tmp_path / "c2.wav"
    sf.write(w0, np.zeros(int(1.234 * sr), dtype=np.float32), sr)
    sf.write(w1, np.zeros(int(2.345 * sr), dtype=np.float32), sr)
    sf.write(w2, np.zeros(int(1.500 * sr), dtype=np.float32), sr)

    spans = [(0, 10), (12, 22), (24, 34)]
    durations = [mav.probe_audio_duration(w) for w in (w0, w1, w2)]
    chapters = [
        mav.Chapter(index=0, title="Ch1", start_offset=0, end_offset=22, start_block_index=0, end_block_index=1),
        mav.Chapter(index=1, title="Ch2", start_offset=24, end_offset=34, start_block_index=2, end_block_index=2),
    ]
    timings, pauses, total = mav.build_chunk_timeline(
        [0, 1, 2],
        spans,
        durations,
        chapters,
        chapter_end_hold=3.0,
        chapter_transition=0.6,
        chapter_start_hold=2.0,
        paragraph_pause_after={0: True, 1: True, 2: False},
        paragraph_pause_seconds=0.6,
    )
    out = tmp_path / "joined.wav"
    mav.build_chapter_pause_audio({0: [w0], 1: [w1], 2: [w2]}, timings, pauses, out)
    actual_duration = mav.probe_audio_duration(out)
    assert abs(actual_duration - total) < 0.001


def test_locate_snippet_offset_handles_emphasis_and_rebuilds_real_manifests():
    txt = "Foreword section.\n\nFirst printed by Percy Lund Humprhies Bradford."
    offset = mav.locate_snippet_offset(txt, "_First printed by_ Percy Lund Humprhies Bradford.")
    assert offset == len(mav.normalize_text(txt))

    tf_manifest = bpm.build_plates_manifest(
        SCRIPTS_DIR.parent / "library" / "thoughtForms" / "plates",
        markers_path=SCRIPTS_DIR.parent / "library" / "thoughtForms" / "thoughtForms_with_illustration_markers.txt",
        book_dir=SCRIPTS_DIR.parent / "library" / "thoughtForms",
    )
    assert len(tf_manifest["plates"]) == 52

    et_manifest = bpm.build_plates_manifest(
        SCRIPTS_DIR.parent / "library" / "etidorhpa" / "plates",
        markers_path=SCRIPTS_DIR.parent / "library" / "etidorhpa" / "etidorhpa_with_illustration_markers.txt",
        book_dir=SCRIPTS_DIR.parent / "library" / "etidorhpa",
    )
    assert len(et_manifest["plates"]) == 67
    names = [Path(item["path"]).name for item in et_manifest["plates"]]
    assert names.index("gs1010.jpg") < names.index("m1011.png") < names.index("gs1012.jpg")
    # Ambiguous short "Yes." markers now carry preceding sentence context.
    m1026b = next(item for item in et_manifest["plates"] if Path(item["path"]).name == "m1026b.png")
    assert len(m1026b["after_text_snippet"]) > 80

