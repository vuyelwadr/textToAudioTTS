#!/usr/bin/env python3
"""Seed verified passing chunk WAVs and ASR caches into a fresh audiobook build tree by exact chunk SHA-256."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

DEFAULT_MIN_DURATION_SECONDS = 1.0
DEFAULT_DECODER_CEILING_SECONDS = 158.0
DEFAULT_MIN_WAV_BYTES = 1000
PASSING_STATUSES = frozenset({"ok", "trimmed_prefix_replay"})


def _iter_audit_records(old_work_dir: Path, model: str) -> list[dict]:
    """Load per-chunk audit records from audit_summary.json, or per-chunk JSON fallback."""
    audit_root = old_work_dir / model / "chunk_audit"
    summary_path = audit_root / "audit_summary.json"
    if summary_path.is_file():
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        return list(data.get("chunks") or [])
    records: list[dict] = []
    for audit_path in sorted((audit_root / "chunks").glob("*.audit_result.json")):
        rec = json.loads(audit_path.read_text(encoding="utf-8"))
        rec.setdefault("text_path", str(old_work_dir / "chunks" / f"{audit_path.stem.split('.')[0]}.txt"))
        records.append(rec)
    return records


def _index_verified_chunks(
    old_work_dir: Path,
    model: str,
    *,
    min_duration: float = DEFAULT_MIN_DURATION_SECONDS,
    max_duration: float = DEFAULT_DECODER_CEILING_SECONDS,
) -> dict[str, tuple[Path, str]]:
    """Map exact chunk-text SHA-256 -> (wav_path, old_stem) for audit-verified passing chunks."""
    old_chunks_dir = old_work_dir / "chunks"
    old_wavs_dir = old_work_dir / model / "chunks"
    verified: dict[str, tuple[Path, str]] = {}
    for rec in _iter_audit_records(old_work_dir, model):
        text_path_val = rec.get("text_path")
        if not text_path_val:
            continue
        stem = Path(text_path_val).stem
        txt_path = old_chunks_dir / f"{stem}.txt"
        wav_path = old_wavs_dir / f"{stem}.wav"
        if not txt_path.is_file() or not wav_path.is_file():
            continue
        if wav_path.stat().st_size <= DEFAULT_MIN_WAV_BYTES:
            continue
        dur = float(rec.get("duration_seconds") or 0.0)
        if rec.get("blocking_reasons") or rec.get("status") not in PASSING_STATUSES or not (min_duration <= dur < max_duration):
            continue
        digest = hashlib.sha256(txt_path.read_bytes()).hexdigest()
        verified.setdefault(digest, (wav_path, stem))
    return verified


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _copy_matching_asr_caches(old_cache_dir: Path, new_cache_dir: Path, old_stem: str, new_stem: str) -> int:
    if not old_cache_dir.is_dir():
        return 0
    copied = 0
    for cache_file in old_cache_dir.glob(f"{old_stem}.active_line_asr.*.json"):
        suffix = cache_file.name[len(old_stem) :]
        target = new_cache_dir / f"{new_stem}{suffix}"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cache_file, target)
        copied += 1
    return copied


def seed_verified_chunks(
    old_work_dir: Path,
    new_work_dir: Path,
    *,
    model: str = "qwen3_faster_clone",
) -> tuple[int, int, int]:
    """Seed audit-verified WAVs and ASR caches into new_work_dir. Returns (seeded, total, cache_files)."""
    verified = _index_verified_chunks(old_work_dir, model)
    old_cache_dir = old_work_dir / model / "chunk_audit" / "asr_cache"
    new_chunks_dir = new_work_dir / "chunks"
    new_wavs_dir = new_work_dir / model / "chunks"
    new_cache_dir = new_work_dir / model / "chunk_audit" / "asr_cache"

    new_txts = sorted(new_chunks_dir.glob("chunk_*.txt"))
    seeded = 0
    cache_files = 0
    for txt_path in new_txts:
        digest = hashlib.sha256(txt_path.read_bytes()).hexdigest()
        hit = verified.get(digest)
        if hit is None:
            continue
        old_wav, old_stem = hit
        new_stem = txt_path.stem
        _link_or_copy(old_wav, new_wavs_dir / f"{new_stem}.wav")
        cache_files += _copy_matching_asr_caches(old_cache_dir, new_cache_dir, old_stem, new_stem)
        seeded += 1
    return seeded, len(new_txts), cache_files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-work-dir", type=Path, required=True)
    parser.add_argument("--new-work-dir", type=Path, required=True)
    parser.add_argument("--model", default="qwen3_faster_clone")
    parser.add_argument("--min-seeded", type=int, default=0)
    args = parser.parse_args(argv)
    seeded, total, cache_files = seed_verified_chunks(
        args.old_work_dir, args.new_work_dir, model=args.model
    )
    print(f"seeded={seeded}/{total} missing={total - seeded} asr_caches={cache_files}")
    if seeded < args.min_seeded:
        raise SystemExit(f"Seeded {seeded}/{total} verified chunks, below --min-seeded {args.min_seeded}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
