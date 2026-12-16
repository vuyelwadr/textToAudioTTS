#!/bin/bash
#SBATCH --job-name=rep_divine_horse
#SBATCH --account=project_2010549
#SBATCH --partition=gpumedium
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:gh200:1
#SBATCH --nice=0
#SBATCH --output=/scratch/project_2010549/ruwododa/textToAudioTTS-roihu/tasks/downloads_books_20261216/slurm-repair-divine_horsemen-%j.out
set -euo pipefail
export CSC_CLUSTER_NAME=roihu
REPO=/scratch/project_2010549/ruwododa/textToAudioTTS-roihu
cd "$REPO"
source scripts/mahti/common.sh
export MAHTI_ENV_ROOT="${MAHTI_ENV_ROOT:-$MAHTI_WORK_ROOT/venvs}"
export CSC_ENV_ROOT="$MAHTI_ENV_ROOT"
export MAHTI_EXTERNAL_ROOT="${MAHTI_EXTERNAL_ROOT:-$MAHTI_WORK_ROOT/external}"
export MAHTI_MODEL_ROOT="${MAHTI_MODEL_ROOT:-$MAHTI_WORK_ROOT/models}"
export MAHTI_CACHE_ROOT="${MAHTI_CACHE_ROOT:-$MAHTI_WORK_ROOT/cache}"
source scripts/mahti/bootstrap_audiobook_video.sh
python -c "import torch, soundfile; v=torch.__version__; print(v); raise SystemExit(0 if v.startswith('2.9.1') else 1)" \
  || python -m pip install --break-system-packages --upgrade "torch==2.9.1" "torchaudio==2.9.1" --index-url https://download.pytorch.org/whl/cu128

REF_DIR=$REPO/outputs/video_downloads/LhKBK6s_lMw
OLD_BOOK_WORK="$REPO/generated/audiobooks-divine_horsemen-full_20261216_v1/divineHorsemen"
NEW_OUT="$REPO/generated/audiobooks-divine_horsemen-full_20261216_v2"
NEW_BOOK_WORK="$NEW_OUT/divineHorsemen"
rm -rf "$NEW_OUT"
python "$REPO/scripts/build_chunked_audiobook.py" \
  --input "$REPO/library/divineHorsemen/divineHorsemen.txt" \
  --output-dir "$NEW_OUT" \
  --work-dir "$NEW_OUT" \
  --models qwen3_faster_clone \
  --chunk-size 850 \
  --min-chunk-size 200 \
  --reference-audio "$REF_DIR/LhKBK6s_lMw_reference_10s.wav" \
  --reference-text-file "$REF_DIR/LhKBK6s_lMw_reference_10s.txt" \
  --dry-run --no-audit-chunks
python "$REPO/scripts/seed_verified_chunks.py" \
  --old-work-dir "$OLD_BOOK_WORK" \
  --new-work-dir "$NEW_BOOK_WORK" \
  --model qwen3_faster_clone \
  --min-seeded 700

INPUT_FILE=$REPO/library/divineHorsemen/divineHorsemen.txt \
BOOK_STEM=divineHorsemen \
BOOK_SLUG=divine_horsemen \
BOOK_TITLE="Divine Horsemen (Maya Deren)" \
SOURCE_BOOK_FILE="Divine Horsemen The Living Gods of Haiti (Maya Deren).pdf" \
TARGET_AUDIO_SECONDS=0 \
GENERATE_VIDEO=1 \
VIDEO_RENDER_MODE=submit_cpu \
VIDEO_SUBMIT_CLUSTER=roihu \
VIDEO_SUBMIT_RESOURCE_MODE=cpu \
VIDEO_SUBMIT_ACCOUNT=project_2010549 \
VIDEO_SUBMIT_MEM=64G \
RUN_LABEL=full_20261216_v2 \
CHUNK_SIZE=850 \
MIN_CHUNK_SIZE=200 \
QWEN_MAX_NEW_TOKENS=2048 \
QWEN_MAX_SEQ_LEN=8192 \
QWEN_BATCH_WORKERS=1 \
AUDIT_CHUNKS=1 \
FORCE=0 \
REFERENCE_AUDIO=$REF_DIR/LhKBK6s_lMw_reference_10s.wav \
REFERENCE_TEXT_FILE=$REF_DIR/LhKBK6s_lMw_reference_10s.txt \
bash scripts/mahti/run_qwen_audiobook_video.sh
