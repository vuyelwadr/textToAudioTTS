#!/bin/bash
#SBATCH --job-name=reaudit_9_done
#SBATCH --account=project_2010549
#SBATCH --partition=gpumedium
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:gh200:1
#SBATCH --nice=0
#SBATCH --output=/scratch/project_2010549/ruwododa/textToAudioTTS-roihu/tasks/downloads_books_20261216/slurm-reaudit_9_done-%j.out
set -euo pipefail
export CSC_CLUSTER_NAME=roihu
REPO=/scratch/project_2010549/ruwododa/textToAudioTTS-roihu
cd "$REPO"
source scripts/mahti/common.sh
ensure_python310_plus
python -c "import torch; v=torch.__version__; print(v); raise SystemExit(0 if v.startswith('2.9.1') else 1)" \
  || python -m pip install --break-system-packages --upgrade "torch==2.9.1" "torchaudio==2.9.1" --index-url https://download.pytorch.org/whl/cu128

REF_DIR=$REPO/outputs/video_downloads/LhKBK6s_lMw
RUN_LABEL=full_20261216_v1

BOOKS=(
  "hungerHamsun|hunger_hamsun|Hunger (Knut Hamsun)|64G"
  "weZamyatin|we_zamyatin|We (Yevgeny Zamyatin)|64G"
  "boilingEnergy|boiling_energy|Boiling Energy (Richard Katz)|64G"
  "serpentAndTheRainbow|serpent_and_the_rainbow|The Serpent and the Rainbow (Wade Davis)|64G"
  "manWhoSolvedTheMarket|man_who_solved_the_market|The Man Who Solved the Market (Gregory Zuckerman)|64G"
  "blindsight|blindsight|Blindsight (Peter Watts)|64G"
  "shamanism|shamanism|Shamanism (Place & Guiley)|64G"
  "espPsychokinesis|esp_psychokinesis|ESP, Psychokinesis, and Psychics (Austin & Guiley)|64G"
  "dreamsAndAstralTravel|dreams_and_astral_travel|Dreams and Astral Travel (Rosemary Ellen Guiley)|64G"
  "mamaLola|mama_lola|Mama Lola (Karen McCarthy Brown)|128G"
  "inSorcerysShadow|in_sorcerys_shadow|In Sorcery's Shadow (Paul Stoller & Cheryl Olkes)|64G"
  "divineHorsemen|divine_horsemen|Divine Horsemen (Maya Deren)|64G"
  "alchemyOfFinance|alchemy_of_finance|The Alchemy of Finance (George Soros)|64G"
)

max_cache_mtime() {
  python3 - "$1" <<'PY'
import sys
from pathlib import Path
d = Path(sys.argv[1])
print(max((p.stat().st_mtime for p in d.glob("*.json")), default=0.0))
PY
}

cache_mtime_gt() {
  python3 - "$1" "$2" <<'PY'
import sys
raise SystemExit(0 if float(sys.argv[2]) > float(sys.argv[1]) + 1e-6 else 1)
PY
}

for entry in "${BOOKS[@]}"; do
  IFS='|' read -r STEM SLUG TITLE VMEM <<<"$entry"
  OUT_DIR="$REPO/generated/audiobooks-${SLUG}-${RUN_LABEL}"
  WORK_DIR="$OUT_DIR/$STEM"
  AUDIT_JSON="$WORK_DIR/qwen3_faster_clone/chunk_audit/audit_summary.json"
  if python3 - "$AUDIT_JSON" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
if not p.exists():
    print("missing")
    raise SystemExit(2)
d = json.loads(p.read_text(encoding="utf-8"))
if int(d.get("audit_version", 1)) >= 2 and int(d.get("blocking_issue_count", -1)) == 0:
    print("v2_clean")
    raise SystemExit(0)
if int(d.get("blocking_issue_count", -1)) != 0:
    print("still_blocking")
    raise SystemExit(3)
print("needs_v2")
raise SystemExit(1)
PY
  then
    echo "[reaudit->already_v2] $STEM: skipping (already audit_version>=2 and blocking=0)."
    continue
  else
    CHK_RC=$?
    if [[ "$CHK_RC" -ne 1 ]]; then
      echo "[reaudit->defer] $STEM: skipping (repair job still active or missing audit, rc=$CHK_RC)."
      continue
    fi
  fi
  CACHE_DIR="$WORK_DIR/qwen3_faster_clone/chunk_audit/asr_cache"
  PRE_MTIME="$(max_cache_mtime "$CACHE_DIR")"
  echo "=== [reaudit] $STEM ($SLUG) pre_cache_mtime=$PRE_MTIME ==="

  set +e
  (
    source "$REPO/scripts/mahti/bootstrap_audiobook_video.sh" >/dev/null
    python "$REPO/scripts/chunk_alignment_audit.py" \
      --chunk-text-dir "$WORK_DIR/chunks" \
      --chunk-audio-dir "$WORK_DIR/qwen3_faster_clone/chunks" \
      --output-dir "$WORK_DIR/qwen3_faster_clone/chunk_audit" \
      --asr-model small.en \
      --asr-device cuda \
      --asr-cache-dir "$CACHE_DIR"
  )
  AUDIT_RC=$?
  set -e

  POST_MTIME="$(max_cache_mtime "$CACHE_DIR")"
  if [[ "$AUDIT_RC" -ne 0 ]]; then
    echo "[reaudit->heal] $STEM detected blocking chunks (rc=$AUDIT_RC); healing & re-rendering video..."
    INPUT_FILE="$REPO/library/$STEM/${STEM}.txt" \
    BOOK_STEM="$STEM" \
    BOOK_SLUG="$SLUG" \
    BOOK_TITLE="$TITLE" \
    TARGET_AUDIO_SECONDS=0 \
    GENERATE_VIDEO=1 \
    VIDEO_RENDER_MODE=submit_cpu \
    VIDEO_SUBMIT_CLUSTER=roihu \
    VIDEO_SUBMIT_RESOURCE_MODE=cpu \
    VIDEO_SUBMIT_ACCOUNT=project_2010549 \
    VIDEO_SUBMIT_MEM="$VMEM" \
    RUN_LABEL="$RUN_LABEL" \
    CHUNK_SIZE=850 \
    MIN_CHUNK_SIZE=200 \
    QWEN_MAX_NEW_TOKENS=2048 \
    QWEN_MAX_SEQ_LEN=8192 \
    QWEN_BATCH_WORKERS=1 \
    AUDIT_CHUNKS=1 \
    FORCE=0 \
    REFERENCE_AUDIO="$REF_DIR/LhKBK6s_lMw_reference_10s.wav" \
    REFERENCE_TEXT_FILE="$REF_DIR/LhKBK6s_lMw_reference_10s.txt" \
    bash "$REPO/scripts/mahti/run_qwen_audiobook_video.sh"
  elif cache_mtime_gt "$PRE_MTIME" "$POST_MTIME"; then
    echo "[reaudit->resubmit_video] $STEM ASR cache gaps patched ($PRE_MTIME -> $POST_MTIME); submitting CPU video render..."
    SUBMIT_OUT="$(bash "$REPO/scripts/mahti/submit_audiobook_video.sh" \
      --cluster roihu --mode full --resource-mode cpu --account project_2010549 --mem "$VMEM" -- \
      --summary "$WORK_DIR/audiobook_summary.json" \
      --model qwen3_faster_clone \
      --output "$OUT_DIR/${STEM}_qwen3_faster_clone_active_line.mp4" \
      --timing-output "$OUT_DIR/${STEM}_qwen3_faster_clone_active_line.timing.json" \
      --show-active-line \
      --active-line-timing asr \
      --active-line-asr-model small.en \
      --active-line-asr-workers auto \
      --active-line-asr-cache-dir "$CACHE_DIR" \
      --active-line-asr-device cpu)"
    printf '%s\n' "$SUBMIT_OUT" > "$OUT_DIR/${STEM}_qwen3_faster_clone_video_job.txt"
    echo "[reaudit->resubmit_video] $STEM: $SUBMIT_OUT"
  else
    echo "[reaudit->clean] $STEM: 0 blocking, 0 cache updates, audit_version=2 verified."
  fi
done
echo "=== [reaudit_9_done] ALL 9 BOOKS FINISHED ==="
