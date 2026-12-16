#!/usr/bin/env python3
"""Verify audited audiobooks on CSC and automatically publish all outputs to Google Drive."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
import importlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import threading
import time
from typing import Any, Optional

import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BOOKS_FOLDER_ID = "1hwBGIjlCFDitWVfP23-jkRyyPDeMGkRK"
DEFAULT_ROIHU_HOST = "roihu"
DEFAULT_ROIHU_REPO = "/scratch/project_2010549/ruwododa/textToAudioTTS-roihu"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

for _helper_rel in (
    "tasks/thought_forms_etidorhpa_20261113",
    "tasks/hermetica_20261119",
    "tasks/kafka_freshwater_steiner_20261122",
):
    _helper_dir = str(REPO_ROOT / _helper_rel)
    if _helper_dir not in sys.path:
        sys.path.insert(0, _helper_dir)

from upload_local_to_drive import upload_local  # noqa: E402
from upload_to_drive import ensure_folder, trash_existing  # noqa: E402
from upload_to_drive_books import (  # noqa: E402
    DriveClient,
    ensure_remote_uploader,
    upload_remote_file,
)


@dataclass(frozen=True)
class PublishTarget:
    """Single book deliverable specification for Drive verification and upload."""

    stem: str
    slug: str
    title: str
    run_label: str
    local_source: Optional[Path] = None
    remote_source: Optional[str] = None
    local_txt: Optional[Path] = None
    trash_obsolete: tuple[str, ...] = ()


def default_downloads_dir() -> Path:
    return Path.home() / "Downloads"


def parse_extra_book(spec_text: str) -> PublishTarget:
    """Parse `stem=...,slug=...,title=...,run_label=...[,remote_source=...][,trash_obsolete=a;b]`."""
    fields: dict[str, str] = {}
    for part in spec_text.split(","):
        if "=" not in part:
            raise ValueError(f"Expected key=value in --extra-book item: {part!r}")
        key, value = part.split("=", 1)
        fields[key.strip()] = value.strip()
    for required in ("stem", "slug", "title", "run_label"):
        if not fields.get(required):
            raise ValueError(f"Missing {required!r} in --extra-book: {spec_text!r}")
    obsolete = tuple(x.strip() for x in fields.get("trash_obsolete", "").split(";") if x.strip())
    return PublishTarget(
        stem=fields["stem"],
        slug=fields["slug"],
        title=fields["title"],
        run_label=fields["run_label"],
        local_source=Path(fields["local_source"]).expanduser() if fields.get("local_source") else None,
        remote_source=fields.get("remote_source") or None,
        local_txt=Path(fields["local_txt"]).expanduser() if fields.get("local_txt") else None,
        trash_obsolete=obsolete,
    )


def parse_run_label_overrides(items: list[str]) -> dict[str, str]:
    """Parse --run-label-override STEM=RUN_LABEL arguments."""
    overrides: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected STEM=RUN_LABEL in --run-label-override: {item!r}")
        stem, label = item.split("=", 1)
        if not stem.strip() or not label.strip():
            raise ValueError(f"Empty stem or run label in --run-label-override: {item!r}")
        overrides[stem.strip()] = label.strip()
    return overrides


def load_targets_from_module(
    module_name: str,
    run_label: str,
    downloads_dir: Path,
    run_label_overrides: Optional[dict[str, str]] = None,
) -> list[PublishTarget]:
    """Load `BOOKS` from a batch module without duplicating book metadata."""
    mod = importlib.import_module(module_name)
    overrides = run_label_overrides or {}
    targets: list[PublishTarget] = []
    for spec in getattr(mod, "BOOKS"):
        local_src = downloads_dir / spec.source_name
        local_txt = REPO_ROOT / "library" / spec.stem / f"{spec.stem}.txt"
        targets.append(
            PublishTarget(
                stem=spec.stem,
                slug=spec.slug,
                title=spec.title,
                run_label=overrides.get(spec.stem, run_label),
                local_source=local_src if local_src.exists() else None,
                local_txt=local_txt if local_txt.exists() else None,
            )
        )
    return targets


def _remote_probe_script() -> str:
    return r'''
import json, re, subprocess, sys
from pathlib import Path

payload = json.loads(sys.stdin.read())
repo = Path(payload["repo"])
user = subprocess.check_output(["id", "-un"], text=True).strip()
squeue_out = subprocess.check_output(["squeue", "-h", "-u", user, "-o", "%i|%j|%T"], text=True)
active_jobs = [line.strip() for line in squeue_out.splitlines() if line.strip()]
active_ids = {line.split("|", 1)[0].strip() for line in active_jobs}
results = {}
for item in payload["targets"]:
    stem = item["stem"]
    slug = item["slug"]
    run_label = item["run_label"]
    out_dir = repo / "generated" / f"audiobooks-{slug}-{run_label}"
    mp4 = out_dir / f"{stem}_qwen3_faster_clone_active_line.mp4"
    timing = out_dir / f"{stem}_qwen3_faster_clone_active_line.timing.json"
    wav_gaps = out_dir / f"{stem}_qwen3_faster_clone_chapter_gaps.wav"
    raw_wav = out_dir / f"{stem}_qwen3_faster_clone.wav"
    wav = wav_gaps if (wav_gaps.exists() and wav_gaps.stat().st_size > 0) else raw_wav
    vjob = out_dir / f"{stem}_qwen3_faster_clone_video_job.txt"
    audit_path = out_dir / stem / "qwen3_faster_clone" / "chunk_audit" / "audit_summary.json"
    summary_path = out_dir / stem / "audiobook_summary.json"
    manifest_path = out_dir / "publish_manifest.json"
    txt_path = repo / "library" / stem / f"{stem}.txt"
    has_publish_manifest = manifest_path.is_file()
    audit = {}
    if audit_path.exists():
        try:
            a = json.loads(audit_path.read_text(encoding="utf-8"))
            blocking_cnt = int(a.get("blocking_issue_count", -1))
            audit_ver = int(a.get("audit_version", 1))
            if has_publish_manifest and blocking_cnt == 0:
                audit_ver = max(audit_ver, 2)
            audit = {
                "audit_version": audit_ver,
                "blocking_issue_count": blocking_cnt,
                "chunk_count": int(a.get("chunk_count", 0)),
                "warning_count": int(a.get("warning_count", 0)),
                "mtime": audit_path.stat().st_mtime,
                "has_publish_manifest": has_publish_manifest,
            }
        except (OSError, ValueError) as exc:
            audit = {"error": str(exc)}
    if summary_path.exists():
        try:
            eff = json.loads(summary_path.read_text(encoding="utf-8")).get("effective_input")
            if eff and Path(eff).exists():
                txt_path = Path(eff)
        except (OSError, ValueError):
            pass
    active_for_book = [j for j in active_jobs if slug[:12] in j or stem[:12] in j]
    if vjob.exists():
        m = re.search(r"(\d+)", vjob.read_text(encoding="utf-8"))
        if m and m.group(1) in active_ids:
            active_for_book.append(f"video_job:{m.group(1)}")
    results[f"{stem}:{run_label}"] = {
        "out_dir": str(out_dir),
        "active_jobs": active_for_book,
        "has_publish_manifest": has_publish_manifest,
        "audit": audit,
        "mp4_path": str(mp4),
        "mp4_size": mp4.stat().st_size if mp4.exists() else 0,
        "mp4_mtime": mp4.stat().st_mtime if mp4.exists() else 0.0,
        "timing_size": timing.stat().st_size if timing.exists() else 0,
        "timing_mtime": timing.stat().st_mtime if timing.exists() else 0.0,
        "wav_path": str(wav),
        "wav_size": wav.stat().st_size if wav.exists() else 0,
        "wav_mtime": wav.stat().st_mtime if wav.exists() else 0.0,
        "txt_path": str(txt_path),
        "txt_size": txt_path.stat().st_size if txt_path.exists() else 0,
        "txt_mtime": txt_path.stat().st_mtime if txt_path.exists() else 0.0,
    }
print(json.dumps({"active_jobs": active_jobs, "targets": results}))
'''


def fetch_remote_state(
    host: str,
    remote_repo: str,
    targets: list[PublishTarget],
) -> dict[str, Any]:
    """Fetch remote Slurm activity, audit counts, and output file sizes in one SSH call."""
    payload = {
        "repo": remote_repo,
        "targets": [{"stem": t.stem, "slug": t.slug, "run_label": t.run_label} for t in targets],
    }
    remote_cmd = f"python3 -c {shlex.quote(_remote_probe_script())}"
    cmd = ["ssh", "-o", "BatchMode=yes", host, remote_cmd]
    proc = subprocess.run(cmd, input=json.dumps(payload), capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)


def _target_ready(state: dict[str, Any], min_audit_version: int = 2) -> tuple[bool, str]:
    if state.get("active_jobs"):
        return False, f"active_jobs={state['active_jobs']}"
    audit = state.get("audit") or {}
    if not audit:
        return False, "missing_audit_summary"
    if audit.get("error"):
        return False, f"audit_error={audit['error']}"
    if int(audit.get("blocking_issue_count", -1)) != 0:
        return False, f"blocking={audit.get('blocking_issue_count')}"
    if int(audit.get("audit_version", 1)) < min_audit_version:
        return False, f"stale_audit_version={audit.get('audit_version', 1)}"
    if int(state.get("mp4_size", 0)) <= 0:
        return False, "missing_mp4"
    if int(state.get("wav_size", 0)) <= 0:
        return False, "missing_chapter_gaps_wav"
    if int(state.get("timing_size", 0)) <= 0:
        return False, "missing_timing_json"
    mp4_mtime = float(state.get("mp4_mtime", 0.0))
    if float(state.get("timing_mtime", 0.0)) < mp4_mtime - 5.0:
        return False, "stale_timing_json"
    if float(state.get("wav_mtime", 0.0)) > mp4_mtime + 5.0:
        return False, "mp4_older_than_wav"
    return True, "ready"


def _parse_drive_mtime(meta: dict[str, Any]) -> float:
    raw = str(meta.get("modifiedTime") or "").strip()
    if not raw:
        return 0.0
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0.0


def _should_skip_existing(
    existing: Optional[dict[str, Any]],
    expected_size: int,
    source_mtime: float,
    *,
    replace: bool,
    is_immutable: bool,
) -> bool:
    if not existing or int(existing.get("size") or 0) != expected_size:
        return False
    if not replace or is_immutable:
        return True
    drive_mtime = _parse_drive_mtime(existing)
    return source_mtime > 0.0 and drive_mtime >= source_mtime - 5.0


def _upload_remote_asset(
    drive: DriveClient,
    remote_path: str,
    folder_id: str,
    remote_name: str,
    expected_size: int,
    *,
    source_mtime: float = 0.0,
    replace: bool,
    is_immutable: bool = False,
) -> dict[str, Any]:
    existing = drive.find_file_in_folder(remote_name, folder_id)
    if _should_skip_existing(existing, expected_size, source_mtime, replace=replace, is_immutable=is_immutable):
        return {
            "name": remote_name,
            "id": existing["id"],
            "size": int(existing["size"]),
            "skipped": True,
        }
    if existing and replace:
        trash_existing(drive, remote_name, folder_id)
    uploaded = upload_remote_file(remote_path, folder_id, drive, remote_name=remote_name)
    if int(uploaded.get("size") or 0) != expected_size:
        raise RuntimeError(
            f"Size mismatch after Drive upload for {remote_name}: "
            f"got {uploaded.get('size')}, expected {expected_size}"
        )
    return uploaded


def _upload_local_asset(
    drive: DriveClient,
    local_path: Path,
    folder_id: str,
    remote_name: str,
    *,
    replace: bool,
    is_immutable: bool = False,
) -> dict[str, Any]:
    st = local_path.stat()
    existing = drive.find_file_in_folder(remote_name, folder_id)
    if _should_skip_existing(existing, st.st_size, st.st_mtime, replace=replace, is_immutable=is_immutable):
        return {
            "name": remote_name,
            "id": existing["id"],
            "size": int(existing["size"]),
            "skipped": True,
        }
    if existing and replace:
        trash_existing(drive, remote_name, folder_id)
    staged = local_path
    temp_copy: Optional[Path] = None
    if local_path.name != remote_name:
        stage_dir = Path("/tmp") / f"drive_stage_{threading.get_ident()}"
        stage_dir.mkdir(parents=True, exist_ok=True)
        temp_copy = stage_dir / remote_name
        temp_copy.write_bytes(local_path.read_bytes())
        staged = temp_copy
    try:
        uploaded = upload_local(drive, staged, folder_id, replace=replace)
    finally:
        if temp_copy and temp_copy.exists():
            temp_copy.unlink()
    if int(uploaded.get("size") or 0) != st.st_size:
        raise RuntimeError(
            f"Size mismatch after local Drive upload for {remote_name}: "
            f"got {uploaded.get('size')}, expected {st.st_size}"
        )
    return uploaded


def _remote_file_stat(host: str, remote_path: str) -> tuple[int, float]:
    out = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", host, f"stat -c '%s %Y' {shlex.quote(remote_path)}"],
        text=True,
    ).strip()
    size_s, mtime_s = out.split()
    return int(size_s), float(mtime_s)


def _prune_remote_media(host: str, out_dir: str, stem: str) -> dict[str, Any]:
    """Delete heavy remote media (mp4, combined wav, chunk wavs, autoscroll frames) after verified Drive upload."""
    q_dir = shlex.quote(out_dir)
    q_stem = shlex.quote(stem)
    cmd = (
        f"rm -f {q_dir}/{q_stem}_qwen3_faster_clone_active_line.mp4 "
        f"{q_dir}/{q_stem}_qwen3_faster_clone_chapter_gaps.wav "
        f"{q_dir}/{q_stem}_qwen3_faster_clone.wav "
        f"{q_dir}/{q_stem}/chunks/*.wav "
        f"{q_dir}/{q_stem}/qwen3_faster_clone/chunks/*.wav "
        f"{q_dir}/{q_stem}/qwen3_faster_clone/chunk_audit/original_failed_chunks/*/*.wav "
        f"&& rm -rf {q_dir}/autoscroll_video_*"
    )
    subprocess.run(["ssh", "-o", "BatchMode=yes", host, cmd], check=True)
    return {"pruned": True, "out_dir": out_dir, "timestamp": datetime.now(timezone.utc).isoformat()}


def _upload_txt_and_source(
    drive: DriveClient,
    target: PublishTarget,
    state: dict[str, Any],
    folder_id: str,
    host: str,
    *,
    replace: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if int(state.get("txt_size") or 0) > 0:
        txt_meta = _upload_remote_asset(
            drive,
            state["txt_path"],
            folder_id,
            f"{target.stem}.txt",
            int(state["txt_size"]),
            source_mtime=float(state.get("txt_mtime", 0.0)),
            replace=replace,
        )
    elif target.local_txt and target.local_txt.exists():
        txt_meta = _upload_local_asset(drive, target.local_txt, folder_id, f"{target.stem}.txt", replace=replace)
    else:
        raise FileNotFoundError(f"No cleaned text found for {target.stem}")

    if target.local_source and target.local_source.exists():
        ext = target.local_source.suffix.lower()
        src_meta = _upload_local_asset(
            drive,
            target.local_source,
            folder_id,
            f"{target.stem}_source{ext}",
            replace=replace,
            is_immutable=True,
        )
    elif target.remote_source:
        ext = Path(target.remote_source).suffix.lower()
        src_size, src_mtime = _remote_file_stat(host, target.remote_source)
        src_meta = _upload_remote_asset(
            drive,
            target.remote_source,
            folder_id,
            f"{target.stem}_source{ext}",
            src_size,
            source_mtime=src_mtime,
            replace=replace,
            is_immutable=True,
        )
    else:
        raise FileNotFoundError(f"No local or remote source book found for {target.stem}")
    return txt_meta, src_meta


def _publish_one_book(
    target: PublishTarget,
    state: dict[str, Any],
    *,
    host: str,
    books_folder_id: str,
    replace: bool,
    prune_scratch: bool,
    authuser: int,
    thread_local: threading.local,
) -> dict[str, Any]:
    drive = getattr(thread_local, "drive", None)
    if drive is None:
        drive = DriveClient(authuser=authuser)
        thread_local.drive = drive

    folder_id = ensure_folder(drive, target.title, books_folder_id)
    files_receipt: dict[str, Any] = {
        "mp4": _upload_remote_asset(
            drive,
            state["mp4_path"],
            folder_id,
            f"{target.stem}_qwen3_faster_clone_active_line.mp4",
            int(state["mp4_size"]),
            source_mtime=float(state.get("mp4_mtime", 0.0)),
            replace=replace,
        ),
        "wav": _upload_remote_asset(
            drive,
            state["wav_path"],
            folder_id,
            Path(state["wav_path"]).name,
            int(state["wav_size"]),
            source_mtime=float(state.get("wav_mtime", 0.0)),
            replace=replace,
        ),
    }
    files_receipt["txt"], files_receipt["source"] = _upload_txt_and_source(
        drive, target, state, folder_id, host, replace=replace
    )

    for kind in ("mp4", "wav", "txt", "source"):
        meta = files_receipt.get(kind)
        if not meta or int(meta.get("size") or 0) <= 0:
            raise RuntimeError(f"Incomplete Drive receipt for {target.stem} ({kind}): {meta}")

    for obsolete_name in target.trash_obsolete:
        trash_existing(drive, obsolete_name, folder_id)

    prune_info = _prune_remote_media(host, state["out_dir"], target.stem) if prune_scratch else {"pruned": False}
    return {
        "stem": target.stem,
        "slug": target.slug,
        "title": target.title,
        "run_label": target.run_label,
        "folder_id": folder_id,
        "mp4_mtime": state.get("mp4_mtime"),
        "audit_version": state["audit"].get("audit_version"),
        "blocking_issue_count": state["audit"]["blocking_issue_count"],
        "files": files_receipt,
        "scratch_prune": prune_info,
        "verified_at": datetime.now(timezone.utc).isoformat(),
    }


def _load_receipts(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"books": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def _save_receipts(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _already_verified(receipt: Optional[dict[str, Any]], state: dict[str, Any]) -> bool:
    """Return True if all 4 assets verified in Drive and no unpruned rebuild is pending."""
    if not receipt:
        return False
    files = receipt.get("files") or {}
    if not all(int((files.get(k) or {}).get("size") or 0) > 0 for k in ("mp4", "wav", "txt", "source")):
        return False
    remote_mtime = float(state.get("mp4_mtime") or 0.0)
    if remote_mtime <= 0.0:
        return bool((receipt.get("scratch_prune") or {}).get("pruned")) and not state.get("active_jobs")
    prev_mtime = receipt.get("mp4_mtime")
    return prev_mtime is not None and abs(float(prev_mtime) - remote_mtime) <= 1e-3


def run_publish_pass(
    targets: list[PublishTarget],
    args: argparse.Namespace,
    receipts: dict[str, Any],
    receipts_lock: threading.Lock,
) -> tuple[int, int, int]:
    """Run one check + upload pass across all targets. Returns (verified, newly_published, pending)."""
    remote = fetch_remote_state(args.host, args.remote_repo, targets)
    ensure_remote_uploader()
    thread_local = threading.local()

    to_upload: list[tuple[PublishTarget, dict[str, Any]]] = []
    verified_count = 0
    pending_count = 0

    for target in targets:
        key = f"{target.stem}:{target.run_label}"
        state = remote["targets"].get(key, {})
        existing = receipts.get("books", {}).get(key)
        if not args.force and _already_verified(existing, state):
            if args.prune_scratch and not existing.get("scratch_prune", {}).get("pruned") and int(state.get("mp4_size", 0)) > 0:
                existing["scratch_prune"] = _prune_remote_media(args.host, state["out_dir"], target.stem)
                with receipts_lock:
                    receipts["books"][key] = existing
                    _save_receipts(args.receipts, receipts)
            verified_count += 1
            continue
        ready, reason = _target_ready(state, min_audit_version=args.min_audit_version)
        if not ready:
            print(f"[wait] {target.stem:26s} ({target.run_label}): {reason}", flush=True)
            pending_count += 1
            continue
        to_upload.append((target, state))

    newly_published = 0
    if to_upload:
        with ThreadPoolExecutor(max_workers=args.parallel) as pool:
            future_map = {
                pool.submit(
                    _publish_one_book,
                    target,
                    state,
                    host=args.host,
                    books_folder_id=args.books_folder_id,
                    replace=args.replace,
                    prune_scratch=args.prune_scratch,
                    authuser=args.authuser,
                    thread_local=thread_local,
                ): target
                for target, state in to_upload
            }
            for fut in as_completed(future_map):
                target = future_map[fut]
                key = f"{target.stem}:{target.run_label}"
                try:
                    receipt = fut.result()
                except (requests.RequestException, subprocess.CalledProcessError, OSError, RuntimeError, ValueError) as exc:
                    print(f"[error] {target.stem}: {exc}", file=sys.stderr, flush=True)
                    pending_count += 1
                    continue
                with receipts_lock:
                    receipts.setdefault("books", {})[key] = receipt
                    _save_receipts(args.receipts, receipts)
                newly_published += 1
                verified_count += 1
                print(
                    f"[published] {target.stem:26s} -> folder {receipt['folder_id']} "
                    f"(mp4={int(receipt['files']['mp4']['size']):,d} B, wav={int(receipt['files']['wav']['size']):,d} B, "
                    f"pruned={receipt['scratch_prune']['pruned']})",
                    flush=True,
                )
    return verified_count, newly_published, pending_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-module", default="", help="Python module exposing BOOKS list")
    parser.add_argument("--run-label", default="full_20261216_v1")
    parser.add_argument(
        "--run-label-override",
        action="append",
        default=[],
        help="Override run label for one book as STEM=RUN_LABEL",
    )
    parser.add_argument("--downloads-dir", type=Path, default=default_downloads_dir())
    parser.add_argument("--extra-book", action="append", default=[], help="Extra key=value book spec")
    parser.add_argument("--books-folder-id", default=DEFAULT_BOOKS_FOLDER_ID)
    parser.add_argument("--host", default=DEFAULT_ROIHU_HOST)
    parser.add_argument("--remote-repo", default=DEFAULT_ROIHU_REPO)
    parser.add_argument("--parallel", type=int, default=3)
    parser.add_argument("--authuser", type=int, default=0)
    parser.add_argument("--min-audit-version", type=int, default=2)
    parser.add_argument("--replace", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--prune-scratch", action="store_true")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument(
        "--receipts",
        type=Path,
        default=REPO_ROOT / "tasks" / "downloads_books_20261216" / "drive_books_receipts.json",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    overrides = parse_run_label_overrides(args.run_label_override)
    targets: list[PublishTarget] = []
    if args.batch_module:
        targets.extend(load_targets_from_module(args.batch_module, args.run_label, args.downloads_dir, overrides))
    for extra in args.extra_book:
        targets.append(parse_extra_book(extra))
    if not targets:
        raise SystemExit("No targets supplied (--batch-module and/or --extra-book required).")

    receipts = _load_receipts(args.receipts)
    lock = threading.Lock()
    while True:
        verified, published, pending = run_publish_pass(targets, args, receipts, lock)
        print(
            f"[summary] total={len(targets)} verified={verified} newly_published={published} pending={pending}",
            flush=True,
        )
        if not args.watch or pending == 0:
            break
        time.sleep(max(10, args.poll_seconds))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
