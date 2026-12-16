#!/usr/bin/env python3
"""Unit tests for Drive audiobook publishing readiness gates and idempotent uploads."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
for path_str in (str(SCRIPTS_DIR), str(REPO_ROOT)):
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from publish_audiobooks_to_drive import (  # noqa: E402
    PublishTarget,
    _already_verified,
    _prune_remote_media,
    _publish_one_book,
    _remote_probe_script,
    _should_skip_existing,
    _target_ready,
    _upload_local_asset,
    load_targets_from_module,
    parse_extra_book,
    parse_run_label_overrides,
)
from seed_verified_chunks import main as seed_chunks_main, seed_verified_chunks  # noqa: E402
from tasks.downloads_books_20261216.text_extract_helpers import strip_ocr_diagram_blocks  # noqa: E402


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
    assert _target_ready(_base_state(audit={"audit_version": 2, "blocking_issue_count": 0, "has_publish_manifest": True})) == (True, "ready")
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


def test_upload_local_asset_preserves_target_filename(tmp_path: Path, monkeypatch) -> None:
    src = tmp_path / "Original Title (Author).pdf"
    src.write_bytes(b"pdfbytes")
    seen_names: list[str] = []

    def fake_upload_local(_drive, staged: Path, _folder_id: str, replace: bool) -> dict:
        assert replace is True
        seen_names.append(staged.name)
        return {"id": "f1", "name": staged.name, "size": str(staged.stat().st_size)}

    monkeypatch.setattr("publish_audiobooks_to_drive.upload_local", fake_upload_local)
    drive = MagicMock()
    drive.find_file_in_folder.return_value = None
    res = _upload_local_asset(drive, src, "folder1", "book_source.pdf", replace=True, is_immutable=True)
    assert seen_names == ["book_source.pdf"]
    assert res["name"] == "book_source.pdf"
    assert "_qwen3_faster_clone.wav" in _remote_probe_script()


def test_already_verified_handles_pruned_and_rebuilt_states() -> None:
    receipt_pruned = {
        "mp4_mtime": 200.0,
        "files": {k: {"size": 10} for k in ("mp4", "wav", "txt", "source")},
        "scratch_prune": {"pruned": True},
    }
    assert _already_verified(receipt_pruned, {"mp4_mtime": 0.0, "active_jobs": []}) is True
    assert _already_verified(receipt_pruned, {"mp4_mtime": 0.0, "active_jobs": ["video_job:999"]}) is False

    receipt_unpruned = {**receipt_pruned, "scratch_prune": {"pruned": False}}
    assert _already_verified(receipt_unpruned, {"mp4_mtime": 0.0, "active_jobs": []}) is False
    assert _already_verified(receipt_unpruned, {"mp4_mtime": 200.0, "active_jobs": []}) is True
    assert _already_verified(receipt_unpruned, {"mp4_mtime": 300.0, "active_jobs": []}) is False

    receipt_incomplete = {**receipt_pruned, "files": {k: {"size": 10} for k in ("mp4", "wav", "txt")}}
    assert _already_verified(receipt_incomplete, {"mp4_mtime": 0.0, "active_jobs": []}) is False


def test_run_label_overrides_apply_to_matching_stem(tmp_path: Path) -> None:
    overrides = parse_run_label_overrides(["divineHorsemen=full_20261216_v2"])
    assert overrides == {"divineHorsemen": "full_20261216_v2"}
    targets = load_targets_from_module(
        "tasks.downloads_books_20261216.build_texts",
        "full_20261216_v1",
        tmp_path,
        overrides,
    )
    by_stem = {t.stem: t.run_label for t in targets}
    assert by_stem["divineHorsemen"] == "full_20261216_v2"
    assert by_stem["shamanism"] == "full_20261216_v1"


def test_seed_verified_chunks_links_only_passing_chunks(tmp_path: Path) -> None:
    old_w = tmp_path / "old"
    new_w = tmp_path / "new"
    for p in (
        old_w / "chunks",
        old_w / "qwen3_faster_clone" / "chunks",
        old_w / "qwen3_faster_clone" / "chunk_audit" / "chunks",
        old_w / "qwen3_faster_clone" / "chunk_audit" / "asr_cache",
        new_w / "chunks",
    ):
        p.mkdir(parents=True, exist_ok=True)

    good_bytes = b"Hello world paragraph one."
    bad_bytes = b"FOVLES garble map."
    good_old = f"chunk_0010_{hashlib.sha256(good_bytes).hexdigest()[:8]}"
    bad_old = f"chunk_0011_{hashlib.sha256(bad_bytes).hexdigest()[:8]}"
    good_new = f"chunk_0009_{hashlib.sha256(good_bytes).hexdigest()[:8]}"

    (old_w / "chunks" / f"{good_old}.txt").write_bytes(good_bytes)
    (old_w / "chunks" / f"{bad_old}.txt").write_bytes(bad_bytes)
    (new_w / "chunks" / f"{good_new}.txt").write_bytes(good_bytes)
    (new_w / "chunks" / "chunk_0010_newonly.txt").write_bytes(b"Brand new merged sentence.")

    payload = b"RIFF" + b"0" * 2000
    (old_w / "qwen3_faster_clone" / "chunks" / f"{good_old}.wav").write_bytes(payload)
    (old_w / "qwen3_faster_clone" / "chunks" / f"{bad_old}.wav").write_bytes(payload)
    (old_w / "qwen3_faster_clone" / "chunk_audit" / "chunks" / f"{good_old}.audit_result.json").write_text(
        json.dumps({"status": "ok", "blocking_reasons": [], "duration_seconds": 12.5}), encoding="utf-8"
    )
    (old_w / "qwen3_faster_clone" / "chunk_audit" / "chunks" / f"{bad_old}.audit_result.json").write_text(
        json.dumps({"status": "low_match", "blocking_reasons": ["low"], "duration_seconds": 12.5}), encoding="utf-8"
    )
    (old_w / "qwen3_faster_clone" / "chunk_audit" / "asr_cache" / f"{good_old}.active_line_asr.small.en.json").write_text(
        "{}", encoding="utf-8"
    )

    seeded, total, caches = seed_verified_chunks(old_w, new_w)
    assert (seeded, total, caches) == (1, 2, 1)
    assert (new_w / "qwen3_faster_clone" / "chunks" / f"{good_new}.wav").is_file()
    assert (new_w / "qwen3_faster_clone" / "chunk_audit" / "asr_cache" / f"{good_new}.active_line_asr.small.en.json").is_file()


def test_seed_verified_chunks_reads_audit_summary_and_enforces_min_seeded(tmp_path: Path) -> None:
    import pytest

    old_w = tmp_path / "old"
    new_w = tmp_path / "new"
    for p in (
        old_w / "chunks",
        old_w / "qwen3_faster_clone" / "chunks",
        old_w / "qwen3_faster_clone" / "chunk_audit",
        new_w / "chunks",
    ):
        p.mkdir(parents=True, exist_ok=True)

    good_bytes = b"Summary format passing chunk."
    good_old = f"chunk_0000_{hashlib.sha256(good_bytes).hexdigest()[:8]}"
    good_new = f"chunk_0001_{hashlib.sha256(good_bytes).hexdigest()[:8]}"
    bad_bytes = b"Failing map diagram chunk."
    bad_old = f"chunk_0001_{hashlib.sha256(bad_bytes).hexdigest()[:8]}"

    (old_w / "chunks" / f"{good_old}.txt").write_bytes(good_bytes)
    (old_w / "chunks" / f"{bad_old}.txt").write_bytes(bad_bytes)
    (new_w / "chunks" / f"{good_new}.txt").write_bytes(good_bytes)
    (new_w / "chunks" / f"{bad_old}.txt").write_bytes(bad_bytes)

    payload = b"RIFF" + b"0" * 2000
    (old_w / "qwen3_faster_clone" / "chunks" / f"{good_old}.wav").write_bytes(payload)
    (old_w / "qwen3_faster_clone" / "chunks" / f"{bad_old}.wav").write_bytes(payload)
    (old_w / "qwen3_faster_clone" / "chunk_audit" / "audit_summary.json").write_text(
        json.dumps(
            {
                "chunks": [
                    {
                        "text_path": str(old_w / "chunks" / f"{good_old}.txt"),
                        "status": "ok",
                        "blocking_reasons": [],
                        "duration_seconds": 15.0,
                    },
                    {
                        "text_path": str(old_w / "chunks" / f"{bad_old}.txt"),
                        "status": "low_match",
                        "blocking_reasons": ["low"],
                        "duration_seconds": 15.0,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    assert seed_chunks_main(["--old-work-dir", str(old_w), "--new-work-dir", str(new_w), "--min-seeded", "1"]) == 0
    assert (new_w / "qwen3_faster_clone" / "chunks" / f"{good_new}.wav").is_file()
    assert not (new_w / "qwen3_faster_clone" / "chunks" / f"{bad_old}.wav").exists()
    with pytest.raises(SystemExit):
        seed_chunks_main(["--old-work-dir", str(old_w), "--new-work-dir", str(new_w), "--min-seeded", "2"])


def test_strip_ocr_diagram_blocks_drops_map_labels_only() -> None:
    lines = [
        {"y0": 60.0, "x0": 61.0, "sz": 10.5, "avg_sz": 10.4, "text": "Header 59"},
        {"y0": 97.7, "x0": 91.4, "sz": 7.0, "avg_sz": 6.5, "text": "FUL A EMPIRE"},
        {"y0": 105.7, "x0": 91.7, "sz": 7.2, "avg_sz": 7.0, "text": "MANOINEGO EMPRE"},
        {"y0": 134.1, "x0": 84.3, "sz": 7.0, "avg_sz": 6.0, "text": "FOVLES EMMRE EMmPin"},
        {"y0": 151.5, "x0": 85.5, "sz": 8.1, "avg_sz": 7.3, "text": "$OSOS AGOQUAS COTOCOLIS"},
        {"y0": 200.0, "x0": 60.7, "avg_sz": 10.3, "sz": 10.3, "text": "Normal body separator line."},
        {"y0": 250.0, "x0": 85.0, "avg_sz": 8.5, "sz": 8.5, "text": "Real quoted block first line"},
        {"y0": 262.0, "x0": 85.0, "avg_sz": 8.5, "sz": 8.5, "text": "that has normal English words"},
        {"y0": 274.0, "x0": 85.0, "avg_sz": 8.5, "sz": 8.5, "text": "about the Haitian people and"},
        {"y0": 286.0, "x0": 85.0, "avg_sz": 8.5, "sz": 8.5, "text": "their shared religious life."},
        {"y0": 434.9, "x0": 60.7, "sz": 10.3, "avg_sz": 10.3, "text": "of what they had in common"},
    ]
    kept = strip_ocr_diagram_blocks(lines)
    texts = [item["text"] for item in kept]
    assert "FOVLES EMMRE EMmPin" not in texts
    assert "Real quoted block first line" in texts
    assert "of what they had in common" in texts


def test_prune_remote_media_targets_model_chunk_wavs(monkeypatch) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd, check=False):
        calls.append(cmd)
        return None

    monkeypatch.setattr("publish_audiobooks_to_drive.subprocess.run", fake_run)
    res = _prune_remote_media("roihu", "/scratch/out dir", "shamanism")
    assert res["pruned"] is True
    assert len(calls) == 1
    remote_cmd = calls[0][-1]
    assert "shamanism/qwen3_faster_clone/chunks/*.wav" in remote_cmd
    assert "original_failed_chunks/*/*.wav" in remote_cmd
    assert "autoscroll_video_*" in remote_cmd


def test_publish_one_book_gates_prune_on_all_four_verified_uploads(monkeypatch) -> None:
    import threading
    import pytest

    target = PublishTarget(
        stem="shamanism",
        slug="shamanism",
        title="Shamanism",
        run_label="20261216",
    )
    state = {
        "mp4_path": "/scratch/out/shamanism_qwen3_faster_clone_active_line.mp4",
        "mp4_size": 1000,
        "mp4_mtime": 1.0,
        "wav_path": "/scratch/out/shamanism_qwen3_faster_clone_chapter_gaps.wav",
        "wav_size": 500,
        "wav_mtime": 1.0,
        "out_dir": "/scratch/out",
        "audit": {"audit_version": 2, "blocking_issue_count": 0},
    }

    def run_case(
        fail_stage: str | None = None,
        zero_source: bool = False,
        prune_calls_out: list[tuple[str, str, str]] | None = None,
    ):
        events: list[str] = []
        prune_calls = prune_calls_out if prune_calls_out is not None else []

        monkeypatch.setattr("publish_audiobooks_to_drive.DriveClient", lambda authuser=0: object())
        monkeypatch.setattr("publish_audiobooks_to_drive.ensure_folder", lambda drive, title, parent: "folder-123")
        monkeypatch.setattr("publish_audiobooks_to_drive.trash_existing", lambda *a, **kw: None)

        def fake_upload_remote(drive, remote_path, folder_id, name, expected_size, *, source_mtime=0.0, replace=False):
            kind = "mp4" if name.endswith(".mp4") else "wav"
            events.append(kind)
            if fail_stage == kind:
                raise RuntimeError(f"upload failed at {kind}")
            return {"id": f"id-{kind}", "name": name, "size": str(expected_size)}

        def fake_upload_txt_and_source(drive, tgt, st, folder_id, host, *, replace=False):
            events.append("txt_and_source")
            if fail_stage == "txt_and_source":
                raise RuntimeError("upload failed at txt_and_source")
            source_size = "0" if zero_source else "250"
            return (
                {"id": "id-txt", "name": f"{tgt.stem}_cleaned.txt", "size": "120"},
                {"id": "id-src", "name": f"{tgt.stem}.pdf", "size": source_size},
            )

        def fake_prune(host, out_dir, stem):
            events.append("prune")
            prune_calls.append((host, out_dir, stem))
            return {"pruned": True, "out_dir": out_dir}

        monkeypatch.setattr("publish_audiobooks_to_drive._upload_remote_asset", fake_upload_remote)
        monkeypatch.setattr("publish_audiobooks_to_drive._upload_txt_and_source", fake_upload_txt_and_source)
        monkeypatch.setattr("publish_audiobooks_to_drive._prune_remote_media", fake_prune)

        return (
            _publish_one_book(
                target,
                state,
                host="roihu",
                books_folder_id="books-root",
                replace=False,
                prune_scratch=True,
                authuser=0,
                thread_local=threading.local(),
            ),
            events,
            prune_calls,
        )

    receipt, events, prune_calls = run_case()
    assert events == ["mp4", "wav", "txt_and_source", "prune"]
    assert prune_calls == [("roihu", "/scratch/out", "shamanism")]
    assert receipt["scratch_prune"]["pruned"] is True

    for stage in ("mp4", "wav", "txt_and_source"):
        failed_prune_calls: list[tuple[str, str, str]] = []
        with pytest.raises(RuntimeError):
            run_case(fail_stage=stage, prune_calls_out=failed_prune_calls)
        assert failed_prune_calls == []

    zero_prune_calls: list[tuple[str, str, str]] = []
    with pytest.raises(RuntimeError, match="Incomplete Drive receipt"):
        run_case(zero_source=True, prune_calls_out=zero_prune_calls)
    assert zero_prune_calls == []
