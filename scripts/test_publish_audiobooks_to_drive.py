#!/usr/bin/env python3
"""Unit tests for Drive audiobook publishing readiness gates and idempotent uploads."""
from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from publish_audiobooks_to_drive import (  # noqa: E402
    _should_skip_existing,
    _target_ready,
    parse_extra_book,
)


def _base_state(**overrides) -> dict:
    state = {
        "active_jobs": [],
        "audit": {"audit_version": 2, "blocking_issue_count": 0},
        "mp4_size": 1000,
        "mp4_mtime": 200.0,
        "timing_size": 50,
        "timing_mtime": 201.0,
        "wav_size": 500,
        "wav_mtime": 150.0,
    }
    state.update(overrides)
    return state


def test_parse_extra_book_with_obsolete() -> None:
    target = parse_extra_book(
        "stem=mysticismAndNewPhysics,slug=mysticism_and_new_physics,"
        "title=Mysticism and the New Physics (Michael Talbot),run_label=healed_v1,"
        "remote_source=/scratch/book.pdf,trash_obsolete=old_cleaned.mp4;old2.mp4"
    )
    assert target.stem == "mysticismAndNewPhysics"
    assert target.remote_source == "/scratch/book.pdf"
    assert target.trash_obsolete == ("old_cleaned.mp4", "old2.mp4")


def test_target_ready_rejects_active_or_stale_states() -> None:
    assert _target_ready(_base_state()) == (True, "ready")
    assert _target_ready(_base_state(active_jobs=["video_job:123"]))[0] is False
    assert _target_ready(_base_state(audit={"audit_version": 1, "blocking_issue_count": 0}))[0] is False
    assert _target_ready(_base_state(audit={"audit_version": 2, "blocking_issue_count": 1}))[0] is False
    assert _target_ready(_base_state(timing_size=0))[0] is False
    assert _target_ready(_base_state(timing_mtime=100.0, mp4_mtime=200.0))[0] is False
    assert _target_ready(_base_state(wav_mtime=250.0, mp4_mtime=200.0))[0] is False


def test_should_skip_existing_respects_mtime_and_immutable() -> None:
    same_older = {"size": "500", "modifiedTime": "2026-12-16T00:00:00Z"}
    assert _should_skip_existing(same_older, 500, 1e12, replace=True, is_immutable=False) is False
    assert _should_skip_existing(same_older, 500, 1e12, replace=True, is_immutable=True) is True
    assert _should_skip_existing(same_older, 500, 1e12, replace=False, is_immutable=False) is True
    same_newer = {"size": "500", "modifiedTime": "2099-01-01T00:00:00Z"}
    assert _should_skip_existing(same_newer, 500, 1_700_000_000.0, replace=True, is_immutable=False) is True
