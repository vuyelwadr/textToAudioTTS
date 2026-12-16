#!/usr/bin/env python3
"""Move old Roihu audio/video generations to Google Drive/Junk, verify byte sizes, then delete originals."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tasks" / "thought_forms_etidorhpa_20261113"))
sys.path.insert(0, str(REPO_ROOT / "tasks" / "hermetica_20261119"))

from upload_to_drive import ensure_folder  # noqa: E402
from upload_to_drive_books import (  # noqa: E402
    DriveClient,
    ensure_remote_uploader,
    remote_size,
    upload_remote_file,
)

OLD_MEDIA_FILES = [
    "/scratch/project_2010549/ruwododa/hindu-render/final/v01-ocean-of-brahman.mp4",
    "/scratch/project_2010549/ruwododa/hindu-render/final/v04-time-is-a-god.mp4",
    "/scratch/project_2010549/ruwododa/hindu-render/final/v04-time-is-a-god_v1.mp4",
    "/scratch/project_2010549/ruwododa/hindu-render/final/v06-case-files.mp4",
    "/scratch/project_2010549/ruwododa/hindu-render/final/v07-shadow-theatre.mp4",
    "/scratch/project_2010549/ruwododa/hindu-render/final/v07-shadow-theatre_v1.mp4",
    "/scratch/project_2010549/ruwododa/hindu-render/final/m01-eleusis-to-hopkins.mp4",
    "/scratch/project_2010549/ruwododa/hindu-render/v02-word-made-light/final/v02-word-made-light.mp4",
    "/scratch/project_2010549/ruwododa/hindu-render/v02-word-made-light/final/v02-word-made-light_crf26.mp4",
    "/scratch/project_2010549/ruwododa/hindu-render/out/v05c01/v05c01.mp4",
    "/scratch/project_2010549/ruwododa/hindu-render/out/v05c03/v05c03.mp4",
    "/scratch/project_2010549/ruwododa/hindu-render/out/v05c05/v05c05.mp4",
    "/scratch/project_2010549/ruwododa/hindu-render/out/v05c07/v05c07.mp4",
    "/scratch/project_2010549/ruwododa/hindu-render/out/v05c08/v05c08.mp4",
    "/scratch/project_2010549/ruwododa/hindu-render/out/v05cine-c08/v05cine-c08.mp4",
    "/scratch/project_2010549/ruwododa/textToAudioTTS-roihu/library/thoughtForms/soul_architect/thoughtForms_soulArchitect.wav",
]

DELETE_ORIGINALS_DIRS = [
    "/scratch/project_2010549/ruwododa/hindu-render",
    "/scratch/project_2010549/ruwododa/hindu-csc",
]
DELETE_ORIGINALS_FILES = [
    "/scratch/project_2010549/ruwododa/textToAudioTTS-roihu/library/thoughtForms/soul_architect/thoughtForms_soulArchitect.wav",
]


def remote_exists(path: str) -> bool:
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "roihu", f"test -e {path}"],
        capture_output=True,
    )
    return proc.returncode == 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--delete-after-verify", action="store_true")
    parser.add_argument("--authuser", type=int, default=0)
    args = parser.parse_args()

    drive = DriveClient(authuser=args.authuser)
    junk_id = ensure_folder(drive, "Junk", "root")
    batch_id = ensure_folder(drive, "roihu_old_audio_video_20261216", junk_id)
    print(f"Target Drive folder: Drive/Junk ({junk_id}) / roihu_old_audio_video_20261216 ({batch_id})")

    existing_remote = []
    for path in OLD_MEDIA_FILES:
        if remote_exists(path):
            sz = remote_size(path)
            existing_remote.append((path, sz))
            print(f"  [found] {sz:12d} B  {path}")
        else:
            print(f"  [missing] {path}")

    if args.dry_run:
        return 0

    ensure_remote_uploader()
    receipts = []
    for path, expected_sz in existing_remote:
        got = upload_remote_file(path, batch_id, drive)
        actual_sz = int(got.get("size") or 0)
        if actual_sz != expected_sz:
            raise RuntimeError(f"Size mismatch for {path}: expected {expected_sz}, got {actual_sz}")
        receipts.append(
            {
                "remote_path": path,
                "name": got.get("name"),
                "drive_id": got.get("id"),
                "size": actual_sz,
                "md5Checksum": got.get("md5Checksum"),
            }
        )

    # Re-verify every receipt in Drive folder before deleting anything!
    drive.refresh_cookies()
    for rec in receipts:
        got = drive.find_file_in_folder(rec["name"], batch_id)
        if not got or int(got.get("size") or 0) != rec["size"]:
            raise RuntimeError(f"Final pre-delete Drive verification failed for {rec['name']}: {got}")

    receipt_path = Path(__file__).resolve().parent / "drive_junk_receipts.json"
    receipt_path.write_text(
        json.dumps(
            {
                "junk_folder_id": junk_id,
                "batch_folder_id": batch_id,
                "files": receipts,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {receipt_path} ({len(receipts)} files verified)")

    if args.delete_after_verify:
        cmd = "rm -rf " + " ".join(DELETE_ORIGINALS_DIRS) + " && rm -f " + " ".join(DELETE_ORIGINALS_FILES)
        print(f"Deleting verified originals on Roihu: {cmd}")
        subprocess.run(["ssh", "-o", "BatchMode=yes", "roihu", cmd], check=True)
        print("Verified originals removed from Roihu.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
