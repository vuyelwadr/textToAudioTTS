#!/usr/bin/env python3
"""Upload Roihu audiobook mp4s into Google Drive Books folders via Firefox cookies.

Mac initiates the resumable session; Roihu streams the bytes (no full local copy).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional

import requests

DRIVE_PUBLIC_KEY = "AIzaSyD_InbmSFufIEps5UAt2NmB_3LvBH3Sz_8"
USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10.15; rv:140.0) Gecko/20100101 Firefox/140.0"
DRIVE_ORIGIN = "https://drive.google.com"
UPLOADER_REMOTE = (
    "/scratch/project_2010549/ruwododa/textToAudioTTS-roihu/"
    "tasks/thought_forms_etidorhpa_20261113/drive_uploader.py"
)
UPLOADER_LOCAL = Path("/Users/ruwodda/Personal/Repos/scripts/lenovo_uploader.py")


def find_active_firefox_profile() -> Path:
    home = Path.home()
    roots = [
        home / "Library" / "Application Support" / "Firefox" / "Profiles",
        home / ".mozilla" / "firefox",
    ]
    profiles = []
    for root in roots:
        if not root.exists():
            continue
        for entry in root.iterdir():
            cookie_db = entry / "cookies.sqlite"
            if entry.is_dir() and cookie_db.exists():
                profiles.append((cookie_db.stat().st_mtime, entry))
    if not profiles:
        raise RuntimeError("No Firefox profiles with cookies.sqlite found.")
    profiles.sort(reverse=True)
    return profiles[0][1]


def load_firefox_google_cookies(profile_dir: Optional[Path] = None) -> requests.cookies.RequestsCookieJar:
    profile = profile_dir or find_active_firefox_profile()
    src = profile / "cookies.sqlite"
    jar = requests.cookies.RequestsCookieJar()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_db = Path(tmp) / "cookies.sqlite"
        tmp_db.write_bytes(src.read_bytes())
        wal = Path(str(src) + "-wal")
        if wal.exists():
            Path(str(tmp_db) + "-wal").write_bytes(wal.read_bytes())
        shm = Path(str(src) + "-shm")
        if shm.exists():
            Path(str(tmp_db) + "-shm").write_bytes(shm.read_bytes())
        conn = sqlite3.connect(str(tmp_db))
        try:
            rows = conn.execute(
                "SELECT name, value, host FROM moz_cookies "
                "WHERE host LIKE '%google.%' OR host LIKE '%.google.%'"
            ).fetchall()
        finally:
            conn.close()
    for name, value, host in rows:
        jar.set(name, value, domain=host.lstrip("."), path="/")
    return jar


def generate_sapisid_hash(jar: requests.cookies.RequestsCookieJar, origin: str) -> str:
    import hashlib as _hashlib

    ts = str(int(time.time()))
    parts = []
    for label, cookie_name in (
        ("SAPISIDHASH", "SAPISID"),
        ("SAPISID1PHASH", "__Secure-1PAPISID"),
        ("SAPISID3PHASH", "__Secure-3PAPISID"),
    ):
        value = jar.get(cookie_name, domain=".google.com")
        if not value:
            value = next((c.value for c in jar if c.name == cookie_name and c.value), None)
        if not value:
            continue
        digest = _hashlib.sha1(f"{ts} {value} {origin}".encode()).hexdigest()
        parts.append(f"{label} {ts}_{digest}")
    if not parts:
        raise RuntimeError("No SAPISID cookie found in Firefox profile. Is Google logged in?")
    return " ".join(parts)


class DriveClient:
    def __init__(self, authuser: int = 0):
        self.origin = DRIVE_ORIGIN
        self.key = DRIVE_PUBLIC_KEY
        self.authuser = authuser
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT})
        self.refresh_cookies()

    def refresh_cookies(self) -> None:
        self.session.cookies = load_firefox_google_cookies()

    def api_headers(self) -> Dict[str, str]:
        return {
            "Authorization": generate_sapisid_hash(self.session.cookies, self.origin),
            "X-Goog-AuthUser": str(self.authuser),
            "Origin": self.origin,
            "Referer": f"{self.origin}/",
        }

    def drive_meta(self, file_id: str, fields: str = "id,name") -> Dict[str, Any]:
        url = f"https://clients6.google.com/drive/v3/files/{file_id}"
        params = {"key": self.key, "fields": fields, "supportsAllDrives": "true"}
        for attempt in range(2):
            r = self.session.get(url, params=params, headers=self.api_headers(), timeout=60)
            if r.status_code == 401 and attempt == 0:
                self.refresh_cookies()
                continue
            r.raise_for_status()
            return r.json()
        raise RuntimeError("drive_meta failed")

    def find_file_in_folder(self, name: str, parent_folder_id: str) -> Optional[Dict[str, Any]]:
        self.refresh_cookies()
        url = "https://clients6.google.com/drive/v3/files"
        escaped_name = name.replace("\\", "\\\\").replace("'", "\\'")
        q = f"'{parent_folder_id}' in parents and name = '{escaped_name}' and trashed = false"
        params = {
            "q": q,
            "fields": "files(id,name,mimeType,size,md5Checksum,modifiedTime)",
            "key": self.key,
            "supportsAllDrives": "true",
            "includeItemsFromAllDrives": "true",
        }
        for attempt in range(2):
            r = self.session.get(url, params=params, headers=self.api_headers(), timeout=60)
            if r.status_code == 401 and attempt == 0:
                self.refresh_cookies()
                continue
            r.raise_for_status()
            files = r.json().get("files", [])
            return files[0] if files else None
        return None

    def initiate_resumable_upload(self, name: str, parent_folder_id: str, mime_type: str) -> str:
        self.refresh_cookies()
        url = f"https://clients6.google.com/upload/drive/v3/files?uploadType=resumable&key={self.key}&supportsAllDrives=true"
        headers = self.api_headers()
        headers["Content-Type"] = "application/json; charset=UTF-8"
        headers["X-Upload-Content-Type"] = mime_type
        body = json.dumps({"name": name, "parents": [parent_folder_id]})
        for attempt in range(2):
            resp = self.session.post(url, headers=headers, data=body, timeout=60)
            if resp.status_code == 401 and attempt == 0:
                self.refresh_cookies()
                headers = self.api_headers()
                headers["Content-Type"] = "application/json; charset=UTF-8"
                headers["X-Upload-Content-Type"] = mime_type
                continue
            resp.raise_for_status()
            upload_url = resp.headers.get("Location")
            if not upload_url:
                raise RuntimeError(f"missing Location header: {resp.text[:300]}")
            return upload_url
        raise RuntimeError("initiate_resumable_upload failed")


def ensure_remote_uploader() -> None:
    subprocess.run(
        ["scp", "-o", "BatchMode=yes", str(UPLOADER_LOCAL), f"roihu:{UPLOADER_REMOTE}"],
        check=True,
    )


def remote_size(path: str) -> int:
    out = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "roihu", f"stat -c%s {path}"],
        text=True,
    ).strip()
    return int(out)


def upload_remote_file(
    remote_path: str,
    folder_id: str,
    drive: DriveClient,
    *,
    remote_name: Optional[str] = None,
) -> Dict[str, Any]:
    name = remote_name or Path(remote_path).name
    size = remote_size(remote_path)
    existing = drive.find_file_in_folder(name, folder_id)
    if existing and int(existing.get("size") or 0) == size:
        print(f"[skip] {name} already on Drive id={existing['id']} size={size}")
        return existing
    mime = "video/mp4" if name.endswith(".mp4") else "audio/wav" if name.endswith(".wav") else "application/octet-stream"
    print(f"[init] {name} ({size / 1e9:.2f} GB) → folder {folder_id}")
    upload_url = drive.initiate_resumable_upload(name, folder_id, mime_type=mime)
    cmd = (
        f"python3 {UPLOADER_REMOTE} --file {remote_path} "
        f"--url {json.dumps(upload_url)} --type {mime}"
    )
    print(f"[stream] Roihu → Drive …")
    proc = subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ServerAliveInterval=30",
            "-o",
            "ServerAliveCountMax=120",
            "roihu",
            cmd,
        ],
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"remote upload failed for {name} exit={proc.returncode}")
    time.sleep(2)
    drive.refresh_cookies()
    got = drive.find_file_in_folder(name, folder_id)
    if not got or int(got.get("size") or 0) != size:
        raise RuntimeError(f"verify failed for {name}: {got}")
    print(f"[ok] {name} id={got['id']} size={got.get('size')}")
    return got


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", required=True, help="Drive folder id")
    parser.add_argument("--remote", action="append", required=True, help="Absolute Roihu file path")
    parser.add_argument("--authuser", type=int, default=0)
    args = parser.parse_args()

    ensure_remote_uploader()
    drive = DriveClient(authuser=args.authuser)
    print("folder", drive.drive_meta(args.folder))
    for remote in args.remote:
        upload_remote_file(remote, args.folder, drive)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
