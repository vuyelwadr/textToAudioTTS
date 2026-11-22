#!/usr/bin/env python3
"""Upload local files into a Google Drive folder using Firefox cookies."""
from __future__ import annotations

import argparse
import mimetypes
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tasks" / "thought_forms_etidorhpa_20261113"))

from upload_to_drive_books import DriveClient  # noqa: E402


def upload_local(drive: DriveClient, path: Path, folder_id: str, replace: bool) -> dict:
    name = path.name
    size = path.stat().st_size
    existing = drive.find_file_in_folder(name, folder_id)
    if existing and int(existing.get("size") or 0) == size:
        print(f"[skip] {name} already on Drive id={existing['id']} size={size}")
        return existing
    if existing and replace:
        url = f"https://clients6.google.com/drive/v3/files/{existing['id']}"
        resp = drive.session.patch(
            url,
            params={"key": drive.key, "supportsAllDrives": "true"},
            headers={**drive.api_headers(), "Content-Type": "application/json; charset=UTF-8"},
            data='{"trashed": true}',
            timeout=60,
        )
        resp.raise_for_status()
        print(f"[trash] old {name} id={existing['id']}")
    mime = mimetypes.guess_type(name)[0] or "application/octet-stream"
    print(f"[init] {name} ({size / 1e6:.1f} MB) -> {folder_id}")
    upload_url = drive.initiate_resumable_upload(name, folder_id, mime_type=mime)
    with path.open("rb") as handle:
        resp = drive.session.put(
            upload_url,
            data=handle,
            headers={"Content-Type": mime, "Content-Length": str(size)},
            timeout=600,
        )
    resp.raise_for_status()
    got = drive.find_file_in_folder(name, folder_id)
    if not got or int(got.get("size") or 0) != size:
        raise RuntimeError(f"verify failed for {name}: {got}")
    print(f"[ok] {name} id={got['id']} size={got['size']}")
    return got


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder-id", required=True)
    parser.add_argument("--file", action="append", required=True)
    parser.add_argument("--replace", action="store_true")
    parser.add_argument("--authuser", type=int, default=0)
    args = parser.parse_args()
    drive = DriveClient(authuser=args.authuser)
    for raw in args.file:
        upload_local(drive, Path(raw), args.folder_id, args.replace)
    print(f"folder_id={args.folder_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
