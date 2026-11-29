#!/usr/bin/env python3
"""High-throughput multi-connection Drive file downloader using Firefox cookies."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import html
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import urlencode, urlparse

import requests
from requests.adapters import HTTPAdapter

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tasks" / "thought_forms_etidorhpa_20261113"))
from upload_to_drive_books import DriveClient  # noqa: E402


def build_tuned_session(base_session: requests.Session, pool_size: int) -> requests.Session:
    """Create a thread-local Session with copied Google cookies and sized connection pool."""
    s = requests.Session()
    s.cookies.update(base_session.cookies)
    s.headers.update(base_session.headers)
    s.headers.setdefault("Accept-Encoding", "identity")
    s.headers.setdefault("Connection", "keep-alive")
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size, max_retries=0)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s


def _parse_download_form(page_html: str) -> tuple[str, dict[str, str]]:
    """Extract target action URL and hidden parameters from Drive virus-scan warning HTML."""
    form_m = re.search(r"<form[^>]*id=[\"']download-form[\"'][^>]*>|<form[^>]*>", page_html, re.I)
    if not form_m:
        raise RuntimeError("Drive returned HTML without a download form")
    action_m = re.search(r"action=[\"']([^\"']+)[\"']", form_m.group(0), re.I)
    action = html.unescape(action_m.group(1)) if action_m else "https://drive.usercontent.google.com/download"
    params: dict[str, str] = {}
    for inp in re.findall(r"<input[^>]+>", page_html, re.I):
        if re.search(r"type=[\"']submit[\"']", inp, re.I):
            continue
        name_m = re.search(r"name=[\"']([^\"']+)[\"']", inp, re.I)
        if not name_m:
            continue
        val_m = re.search(r"value=[\"']([^\"']*)[\"']", inp, re.I)
        params[name_m.group(1)] = html.unescape(val_m.group(1)) if val_m else ""
    if "id" not in params:
        raise RuntimeError(f"Drive download form missing id param: {params}")
    return action, params


def resolve_direct_download(session: requests.Session, file_id: str) -> tuple[str, dict[str, str], bool]:
    """Resolve direct download URL/params and probe HTTP 206 byte-range support."""
    base_url = "https://drive.usercontent.google.com/download"
    params = {"id": file_id, "export": "download", "confirm": "t"}
    with session.get(base_url, params=params, headers={"Range": "bytes=0-1023"}, stream=True, timeout=(15, 30)) as r:
        ct = (r.headers.get("Content-Type") or "").lower()
        if "text/html" not in ct and r.status_code in (200, 206):
            return base_url, params, r.status_code == 206
        body = r.text

    action, form_params = _parse_download_form(body)
    with session.get(action, params=form_params, headers={"Range": "bytes=0-1023"}, stream=True, timeout=(15, 30)) as probe:
        ct = (probe.headers.get("Content-Type") or "").lower()
        if "text/html" in ct:
            raise RuntimeError(f"Drive returned HTML after form resolution (status={probe.status_code})")
        probe.raise_for_status()
        return action, form_params, probe.status_code == 206


def _cookie_header(session: requests.Session) -> str:
    pairs: dict[str, str] = {}
    for c in session.cookies:
        if c.value and "google." in (c.domain or ""):
            if c.domain == ".google.com" or c.name not in pairs:
                pairs[c.name] = c.value
    return "; ".join(f"{k}={v}" for k, v in pairs.items())


def _verify_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(blk)
    return h.hexdigest()


def pick_fastest_edge_ip(hostname: str) -> str | None:
    """Probe local DNS + 1.1.1.1 A records on TCP/443 and pick the lowest-RTT edge IP."""
    candidates: list[str] = []
    seen: set[str] = set()
    try:
        for info in socket.getaddrinfo(hostname, 443, socket.AF_INET, socket.SOCK_STREAM):
            ip = info[4][0]
            if ip not in seen:
                seen.add(ip)
                candidates.append(ip)
    except OSError:
        pass
    if shutil.which("dig"):
        try:
            out = subprocess.check_output(
                ["dig", "+short", "+time=2", "+tries=1", hostname, "@1.1.1.1"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=4,
            )
            for line in out.splitlines():
                ip = line.strip()
                if re.fullmatch(r"\d+\.\d+\.\d+\.\d+", ip) and ip not in seen:
                    seen.add(ip)
                    candidates.append(ip)
        except Exception:
            pass
    if not candidates:
        return None

    def probe_ip(ip: str) -> tuple[float, str]:
        rtts: list[float] = []
        for _ in range(2):
            t0 = time.monotonic()
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(1.2)
            try:
                s.connect((ip, 443))
                rtts.append(time.monotonic() - t0)
            except OSError:
                rtts.append(99.0)
            finally:
                s.close()
        return min(rtts), ip

    with ThreadPoolExecutor(max_workers=min(8, len(candidates))) as ex:
        results = sorted(ex.map(probe_ip, candidates))
    best_rtt, best_ip = results[0]
    if best_rtt >= 10.0:
        return None
    print(f"[edge] {hostname} lowest TCP/443 RTT: {best_ip} ({best_rtt*1000:.1f} ms) from {len(candidates)} IPs", flush=True)
    return best_ip


def download_drive_file(
    file_id: str,
    dest_path: Path,
    *,
    connections: int = 8,
    chunk_bytes: int = 16 * 1024 * 1024,
    max_retries: int = 20,
    use_curl: bool = True,
) -> Path:
    dc = DriveClient()
    meta = dc.drive_meta(file_id, fields="id,name,size,md5Checksum,mimeType")
    total_size = int(meta["size"])
    expected_md5 = meta.get("md5Checksum")
    print(f"[meta] id={file_id} name={meta['name']!r} size={total_size} ({total_size/1e9:.2f} GB) md5={expected_md5}", flush=True)

    if dest_path.exists() and dest_path.stat().st_size == total_size:
        if not expected_md5 or _verify_md5(dest_path) == expected_md5:
            print(f"[skip] {dest_path} already complete and verified", flush=True)
            return dest_path

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = Path(str(dest_path) + ".part")
    state_path = Path(str(dest_path) + ".part.state.json")

    action_url, dl_params, supports_range = resolve_direct_download(dc.session, file_id)
    curl_enabled = use_curl and shutil.which("curl") is not None
    action_host = urlparse(action_url).hostname or ""
    pinned_ip = pick_fastest_edge_ip(action_host) if (curl_enabled and action_host) else None
    print(f"[resolved] url={action_url} params={list(dl_params)} supports_range={supports_range} curl_http1_1={curl_enabled} pinned_ip={pinned_ip}", flush=True)

    if not supports_range:
        connections = 1
        chunk_bytes = total_size

    ranges: list[tuple[int, int, int]] = []
    pos = 0
    idx = 0
    while pos < total_size:
        end = min(total_size - 1, pos + chunk_bytes - 1)
        ranges.append((idx, pos, end))
        pos = end + 1
        idx += 1

    done_chunks: set[int] = set()
    if part_path.exists() and part_path.stat().st_size == total_size and state_path.exists() and supports_range:
        try:
            saved = json.loads(state_path.read_text(encoding="utf-8"))
            if (
                saved.get("file_id") == file_id
                and saved.get("total_size") == total_size
                and saved.get("expected_md5") == expected_md5
                and saved.get("chunk_bytes") == chunk_bytes
            ):
                done_chunks = {int(i) for i in saved.get("done_chunks", [])}
        except Exception:
            done_chunks = set()

    if not done_chunks:
        fd = os.open(str(part_path), os.O_CREAT | os.O_RDWR, 0o644)
        try:
            os.ftruncate(fd, total_size)
        finally:
            os.close(fd)

    pending = [r for r in ranges if r[0] not in done_chunks]
    already_bytes = sum(ranges[i][2] - ranges[i][1] + 1 for i in done_chunks if i < len(ranges))
    print(
        f"[start] {len(pending)}/{len(ranges)} chunks ({chunk_bytes // (1024*1024)} MiB each) "
        f"across {connections} connections (resumed {already_bytes/1e6:.1f} MB) -> {dest_path}",
        flush=True,
    )

    lock = threading.Lock()
    resolve_lock = threading.Lock()
    done_bytes = already_bytes
    session_bytes = 0
    t0 = time.monotonic()
    last_print = t0
    last_bytes = 0
    session_local = threading.local()
    token_epoch = 0

    header_dir = Path(tempfile.mkdtemp(prefix="drive_dl_"))
    cookie_hdr_file = header_dir / "cookie_header.txt"

    def write_cookie_header_locked() -> None:
        hdr = _cookie_header(dc.session).replace("\\", "\\\\").replace('"', '\\"')
        cookie_hdr_file.write_text(f'header = "Cookie: {hdr}"\n', encoding="utf-8")

    write_cookie_header_locked()

    def persist_state_locked() -> None:
        tmp = state_path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {
                    "file_id": file_id,
                    "total_size": total_size,
                    "expected_md5": expected_md5,
                    "chunk_bytes": chunk_bytes,
                    "done_chunks": sorted(done_chunks),
                }
            ),
            encoding="utf-8",
        )
        tmp.replace(state_path)

    def record_bytes_locked(n: int) -> None:
        nonlocal done_bytes, session_bytes, last_print, last_bytes
        done_bytes += n
        session_bytes += n
        now = time.monotonic()
        if now - last_print >= 5.0:
            pct = done_bytes / total_size * 100.0
            dt_win = max(0.1, now - last_print)
            win_mbps = (session_bytes - last_bytes) / dt_win / 1e6
            avg_mbps = session_bytes / max(0.1, now - t0) / 1e6
            eta_s = (total_size - done_bytes) / max(1.0, avg_mbps * 1e6)
            print(
                f"[progress] {done_bytes}/{total_size} ({pct:.1f}%) "
                f"now {win_mbps:.2f} MB/s ({win_mbps*8:.1f} Mbps) | "
                f"avg {avg_mbps:.2f} MB/s ETA {eta_s:.0f}s",
                flush=True,
            )
            last_print = now
            last_bytes = session_bytes

    def rollback_bytes_locked(n: int) -> None:
        nonlocal done_bytes, session_bytes, last_bytes
        if n:
            done_bytes = max(already_bytes, done_bytes - n)
            session_bytes = max(0, session_bytes - n)
            last_bytes = min(last_bytes, session_bytes)

    def get_session() -> requests.Session:
        sess = getattr(session_local, "sess", None)
        ep = getattr(session_local, "epoch", -1)
        if sess is None or ep != token_epoch:
            sess = build_tuned_session(dc.session, connections + 4)
            session_local.sess = sess
            session_local.epoch = token_epoch
        return sess

    def refresh_resolved(failed_epoch: int) -> None:
        nonlocal action_url, dl_params, token_epoch, pinned_ip
        with resolve_lock:
            if token_epoch != failed_epoch:
                return
            dc.refresh_cookies()
            action_url, dl_params, _ = resolve_direct_download(dc.session, file_id)
            host = urlparse(action_url).hostname or ""
            if curl_enabled and host:
                pinned_ip = pick_fastest_edge_ip(host) or pinned_ip
            write_cookie_header_locked()
            token_epoch += 1
            print(f"[refresh] renewed Drive download token (epoch={token_epoch})", flush=True)

    def stream_with_curl(start: int, end: int, cur_action: str, cur_params: dict[str, str]) -> int:
        full_url = f"{cur_action}?{urlencode(cur_params)}"
        host = urlparse(cur_action).hostname or ""
        cmd = [
            "curl",
            "-sS",
            "-f",
            "--http1.1",
            "--connect-timeout",
            "15",
            "--speed-limit",
            "16384",
            "--speed-time",
            "20",
            "-K",
            str(cookie_hdr_file),
        ]
        if pinned_ip and host:
            cmd.extend(["--resolve", f"{host}:443:{pinned_ip}"])
        if supports_range:
            cmd.extend(["-r", f"{start}-{end}"])
        cmd.append(full_url)

        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=1024 * 1024)
        assert proc.stdout is not None and proc.stderr is not None
        written = 0
        offset = start
        head_probe = b""
        out_fd = os.open(str(part_path), os.O_WRONLY)
        try:
            while True:
                data = proc.stdout.read(1024 * 1024)
                if not data:
                    break
                if len(head_probe) < 128:
                    head_probe += data[: 128 - len(head_probe)]
                    if b"<!doctype html" in head_probe.lower() or b"<html" in head_probe.lower():
                        proc.kill()
                        raise RuntimeError("curl received HTML page instead of binary media")
                mv = memoryview(data)
                while mv:
                    n = os.pwrite(out_fd, mv, offset)
                    mv = mv[n:]
                    offset += n
                    written += n
                    with lock:
                        record_bytes_locked(n)
        except Exception:
            with lock:
                rollback_bytes_locked(written)
            raise
        finally:
            os.close(out_fd)
            err = proc.stderr.read().decode("utf-8", "replace").strip()
            rc = proc.wait()
        if rc != 0:
            with lock:
                rollback_bytes_locked(written)
            raise RuntimeError(f"curl failed (rc={rc}): {err}")
        return written

    def stream_with_requests(start: int, end: int, cur_action: str, cur_params: dict[str, str], cur_epoch: int) -> int:
        sess = get_session()
        headers = {"Range": f"bytes={start}-{end}"} if supports_range else {}
        written = 0
        with sess.get(cur_action, params=cur_params, headers=headers, stream=True, timeout=(15, 30)) as resp:
            ct = (resp.headers.get("Content-Type") or "").lower()
            if resp.status_code in (401, 403) or "text/html" in ct:
                refresh_resolved(cur_epoch)
                raise RuntimeError(f"auth/html response status={resp.status_code} ct={ct}")
            resp.raise_for_status()
            if supports_range and resp.status_code != 206:
                raise RuntimeError(f"expected 206 Partial Content, got {resp.status_code}")

            offset = start
            out_fd = os.open(str(part_path), os.O_WRONLY)
            try:
                for data in resp.iter_content(chunk_size=1024 * 1024):
                    if not data:
                        continue
                    mv = memoryview(data)
                    while mv:
                        n = os.pwrite(out_fd, mv, offset)
                        mv = mv[n:]
                        offset += n
                        written += n
                        with lock:
                            record_bytes_locked(n)
            except Exception:
                with lock:
                    rollback_bytes_locked(written)
                raise
            finally:
                os.close(out_fd)
        return written

    def fetch_range(item: tuple[int, int, int]) -> None:
        nonlocal done_bytes, session_bytes, last_bytes
        c_idx, start, end = item
        expected_len = end - start + 1
        for attempt in range(max_retries):
            cur_epoch = token_epoch
            cur_action = action_url
            cur_params = dict(dl_params)
            written = 0
            try:
                if curl_enabled:
                    try:
                        written = stream_with_curl(start, end, cur_action, cur_params)
                    except RuntimeError as exc:
                        if "HTML" in str(exc) or "HTTP" in str(exc) or "22" in str(exc):
                            refresh_resolved(cur_epoch)
                        raise
                else:
                    written = stream_with_requests(start, end, cur_action, cur_params, cur_epoch)

                if written != expected_len:
                    with lock:
                        rollback_bytes_locked(written)
                    if written == 0:
                        refresh_resolved(cur_epoch)
                    raise IOError(f"short chunk {c_idx}: {written} != {expected_len}")

                with lock:
                    done_chunks.add(c_idx)
                    persist_state_locked()
                return
            except Exception as exc:
                if attempt + 1 >= max_retries:
                    raise RuntimeError(f"chunk {c_idx} ({start}-{end}) failed after {max_retries} attempts: {exc}") from exc
                wait_s = min(10.0, 0.5 * (1.5 ** attempt))
                print(f"[retry] chunk {c_idx} attempt {attempt+1}/{max_retries} after {wait_s:.1f}s: {exc}", flush=True)
                time.sleep(wait_s)

    try:
        if pending:
            with ThreadPoolExecutor(max_workers=connections) as pool:
                futs = [pool.submit(fetch_range, item) for item in pending]
                for fut in as_completed(futs):
                    fut.result()
    finally:
        shutil.rmtree(header_dir, ignore_errors=True)

    elapsed = time.monotonic() - t0
    avg_mbps = session_bytes / max(0.1, elapsed) / 1e6
    print(f"[verify] hashing {part_path} ({elapsed:.1f}s, avg {avg_mbps:.2f} MB/s)...", flush=True)
    actual_md5 = _verify_md5(part_path)
    if expected_md5 and actual_md5 != expected_md5:
        raise RuntimeError(f"MD5 mismatch: got {actual_md5}, expected {expected_md5}")
    part_path.replace(dest_path)
    state_path.unlink(missing_ok=True)
    print(f"[done] saved {dest_path} size={dest_path.stat().st_size} md5={actual_md5}", flush=True)
    return dest_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file-id", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--connections", type=int, default=8)
    ap.add_argument("--chunk-mb", type=int, default=16)
    ap.add_argument("--no-curl", action="store_true")
    args = ap.parse_args()
    download_drive_file(
        args.file_id,
        Path(args.out),
        connections=args.connections,
        chunk_bytes=args.chunk_mb * 1024 * 1024,
        use_curl=not args.no_curl,
    )


if __name__ == "__main__":
    main()
