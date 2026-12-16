#!/usr/bin/env python3
"""Dry-run chunker QA, compute exact BU estimates, generate Slurm scripts, and submit to Roihu."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
sys.path.insert(0, str(THIS_DIR))

from build_texts import BOOKS, BookSpec  # noqa: E402

ROIHU_REPO = "/scratch/project_2010549/ruwododa/textToAudioTTS-roihu"
GPU1_BU_PER_1K_WORDS = 10.91
GPU2_BU_PER_1K_WORDS = 11.86
CPU_BU_PER_1K_WORDS = 0.25


def dry_run_book(spec: BookSpec) -> dict:
    txt_path = REPO_ROOT / "library" / spec.stem / f"{spec.stem}.txt"
    if not txt_path.exists():
        raise FileNotFoundError(f"Missing cleaned text: {txt_path}")
    text = txt_path.read_text(encoding="utf-8")
    words = len(text.split())
    work_dir = Path("/tmp") / f"dryrun_{spec.stem}"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "build_chunked_audiobook.py"),
        "--input", str(txt_path),
        "--models", "qwen3_faster_clone",
        "--output-dir", str(work_dir),
        "--work-dir", str(work_dir),
        "--chunk-size", "850",
        "--min-chunk-size", "200",
        "--dry-run",
        "--no-audit-chunks",
        "--force",
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    manifest = json.loads((work_dir / spec.stem / "chunks" / f"{spec.stem}_manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((work_dir / spec.stem / "audiobook_summary.json").read_text(encoding="utf-8"))
    lengths = [int(c["character_count"]) for c in manifest["chunks"]]
    sanitized_changed = bool(summary.get("input_sanitization", {}).get("changed"))
    return {
        "priority": spec.priority,
        "stem": spec.stem,
        "slug": spec.slug,
        "title": spec.title,
        "downloaded_at": spec.downloaded_at,
        "words": words,
        "chunks": len(lengths),
        "max_chunk_chars": max(lengths) if lengths else 0,
        "min_chunk_chars": min(lengths) if lengths else 0,
        "sanitized_changed": sanitized_changed,
        "gpu1_bu": round(words / 1000.0 * GPU1_BU_PER_1K_WORDS),
        "gpu2_bu": round(words / 1000.0 * GPU2_BU_PER_1K_WORDS),
        "cpu_bu": max(1, round(words / 1000.0 * CPU_BU_PER_1K_WORDS)),
        "est_hours_1gpu": round(words / 1000.0 * GPU1_BU_PER_1K_WORDS / 200.0, 2),
    }


def slurm_script_text(spec: BookSpec) -> str:
    return f"""#!/bin/bash
#SBATCH --job-name={spec.slug[:18]}
#SBATCH --account=project_2010549
#SBATCH --partition=gpumedium
#SBATCH --time={spec.time_limit}
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:gh200:1
#SBATCH --nice={spec.nice}
#SBATCH --output={ROIHU_REPO}/tasks/downloads_books_20261216/slurm-{spec.slug}-%j.out
set -euo pipefail
export CSC_CLUSTER_NAME=roihu
REPO={ROIHU_REPO}
cd "$REPO"
source scripts/mahti/common.sh
ensure_python310_plus
python -c "import torch; v=torch.__version__; print(v); raise SystemExit(0 if v.startswith('2.9.1') else 1)" \\
  || python -m pip install --break-system-packages --upgrade "torch==2.9.1" "torchaudio==2.9.1" --index-url https://download.pytorch.org/whl/cu128

REF_DIR=$REPO/outputs/video_downloads/LhKBK6s_lMw
INPUT_FILE=$REPO/library/{spec.stem}/{spec.stem}.txt \\
BOOK_STEM={spec.stem} \\
BOOK_SLUG={spec.slug} \\
BOOK_TITLE={json.dumps(spec.title)} \\
SOURCE_BOOK_FILE={json.dumps(spec.source_name)} \\
TARGET_AUDIO_SECONDS=0 \\
GENERATE_VIDEO=1 \\
VIDEO_RENDER_MODE=submit_cpu \\
VIDEO_SUBMIT_CLUSTER=roihu \\
VIDEO_SUBMIT_RESOURCE_MODE=cpu \\
VIDEO_SUBMIT_ACCOUNT=project_2010549 \\
VIDEO_SUBMIT_MEM={spec.video_mem} \\
RUN_LABEL=full_20261216_v1 \\
CHUNK_SIZE=850 \\
MIN_CHUNK_SIZE=200 \\
QWEN_MAX_NEW_TOKENS=2048 \\
QWEN_MAX_SEQ_LEN=8192 \\
QWEN_BATCH_WORKERS=1 \\
AUDIT_CHUNKS=1 \\
FORCE=1 \\
REFERENCE_AUDIO=$REF_DIR/LhKBK6s_lMw_reference_10s.wav \\
REFERENCE_TEXT_FILE=$REF_DIR/LhKBK6s_lMw_reference_10s.txt \\
bash scripts/mahti/run_qwen_audiobook_video.sh
"""


def write_slurm_scripts() -> list[tuple[BookSpec, Path]]:
    scripts: list[tuple[BookSpec, Path]] = []
    for spec in BOOKS:
        path = THIS_DIR / f"submit_{spec.priority:02d}_{spec.stem}.slurm"
        path.write_text(slurm_script_text(spec), encoding="utf-8")
        scripts.append((spec, path))
    return scripts


def sync_to_roihu(scripts: list[tuple[BookSpec, Path]]) -> None:
    remote_task_dir = f"{ROIHU_REPO}/tasks/downloads_books_20261216"
    mkdirs = " ".join([remote_task_dir] + [f"{ROIHU_REPO}/library/{spec.stem}" for spec, _ in scripts])
    subprocess.run(["ssh", "-o", "BatchMode=yes", "roihu", f"mkdir -p {mkdirs}"], check=True)
    # Batch sync library texts + task scripts over rsync (2 fast SSH transfers instead of 39).
    include_args = []
    for spec, _ in scripts:
        include_args.extend(["--include", f"{spec.stem}/", "--include", f"{spec.stem}/{spec.stem}.txt"])
    subprocess.run(
        ["rsync", "-az", *include_args, "--exclude", "*", f"{REPO_ROOT / 'library'}/", f"roihu:{ROIHU_REPO}/library/"],
        check=True,
    )
    subprocess.run(
        ["rsync", "-az", *[str(p) for _, p in scripts], f"roihu:{remote_task_dir}/"],
        check=True,
    )


def submit_all(scripts: list[tuple[BookSpec, Path]]) -> list[dict]:
    remote_task_dir = f"{ROIHU_REPO}/tasks/downloads_books_20261216"
    submitted = []
    for spec, slurm_path in scripts:
        out = subprocess.check_output(
            ["ssh", "-o", "BatchMode=yes", "roihu", f"sbatch {remote_task_dir}/{slurm_path.name}"],
            text=True,
        ).strip()
        job_id = out.split()[-1]
        print(f"[submitted] #{spec.priority:02d} {spec.stem:24s} -> Job {job_id} (nice={spec.nice})")
        submitted.append({"priority": spec.priority, "stem": spec.stem, "job_id": job_id, "nice": spec.nice})
    return submitted


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sync", action="store_true")
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--auto-publish", action="store_true")
    args = parser.parse_args()

    rows = [dry_run_book(spec) for spec in BOOKS]
    tot_w = sum(r["words"] for r in rows)
    tot_c = sum(r["chunks"] for r in rows)
    tot_g1 = sum(r["gpu1_bu"] for r in rows)
    tot_g2 = sum(r["gpu2_bu"] for r in rows)
    tot_cpu = sum(r["cpu_bu"] for r in rows)

    for r in rows:
        print(
            f"[{r['priority']:2d}] {r['stem']:24s} words={r['words']:7,d} chunks={r['chunks']:4d} "
            f"max={r['max_chunk_chars']:3d} san={r['sanitized_changed']} "
            f"1GPU={r['gpu1_bu']:4d} BU (~{r['est_hours_1gpu']:4.1f}h) | 2GPU={r['gpu2_bu']:4d} BU | CPU={r['cpu_bu']:2d} BU"
        )
    print(f"TOTAL: words={tot_w:,d} chunks={tot_c:,d} 1GPU={tot_g1:,d} BU | 2GPU={tot_g2:,d} BU | CPU={tot_cpu:,d} BU")
    (THIS_DIR / "estimates.json").write_text(
        json.dumps(
            {
                "books": rows,
                "totals": {
                    "words": tot_w,
                    "chunks": tot_c,
                    "gpu1_bu": tot_g1,
                    "gpu2_bu": tot_g2,
                    "cpu_bu": tot_cpu,
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    scripts = write_slurm_scripts()
    print(f"Generated {len(scripts)} Slurm scripts in {THIS_DIR}")
    if args.sync or args.submit:
        sync_to_roihu(scripts)
        print("Synced all 13 texts & Slurm scripts to Roihu.")
    if args.submit:
        subs = submit_all(scripts)
        (THIS_DIR / "submitted_jobs.json").write_text(json.dumps(subs, indent=2) + "\n", encoding="utf-8")
        if args.auto_publish:
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "publish_audiobooks_to_drive.py"),
                    "--batch-module",
                    "tasks.downloads_books_20261216.build_texts",
                    "--run-label",
                    "full_20261216_v1",
                    "--watch",
                    "--prune-scratch",
                    "--parallel",
                    "3",
                    "--replace",
                ],
                check=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
