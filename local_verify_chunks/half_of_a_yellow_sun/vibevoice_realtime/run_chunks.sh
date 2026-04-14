#!/usr/bin/env bash
set -euo pipefail
cd /scratch/project_2010549/ruwododa/textToAudioTTS-puhti
export PATH="/usr/bin:/bin:/usr/local/bin:$PATH"
source scripts/mahti/common.sh
export MAHTI_ENV_ROOT="$MAHTI_WORK_ROOT/venvs"
export CSC_ENV_ROOT="$MAHTI_ENV_ROOT"
export MAHTI_EXTERNAL_ROOT="$MAHTI_WORK_ROOT/external"
export MAHTI_MODEL_ROOT="$MAHTI_WORK_ROOT/models"
export MAHTI_CACHE_ROOT="$MAHTI_WORK_ROOT/cache"
export MAHTI_EXTERNAL_ROOT="/projappl/project_2010549/textToAudioTTS-puhti/external"
source scripts/mahti/bootstrap_vibevoice.sh
runner_script=scripts/mahti/run_vibevoice.py
runner_args=(
  --mode
  realtime
  --speaker-name
  Mike
)
force_flag=1
chunk_texts=(
  generated/local_verify_chunks_remote_single/half_of_a_yellow_sun/chunks/chunk_0000_962035f2.txt
)
chunk_outputs=(
  generated/local_verify_chunks_remote_single/half_of_a_yellow_sun/vibevoice_realtime/chunks/chunk_0000_962035f2.wav
)
chunk_logs=(
  generated/local_verify_chunks_remote_single/half_of_a_yellow_sun/vibevoice_realtime/logs/chunk_0000_962035f2.log
)
for i in "${!chunk_texts[@]}"; do
  chunk_text="${chunk_texts[$i]}"
  chunk_output="${chunk_outputs[$i]}"
  chunk_log="${chunk_logs[$i]}"
  if [[ "$force_flag" -eq 0 && -s "$chunk_output" ]]; then
    echo "[skip] chunk ${i}: $(basename "$chunk_output")"
    continue
  fi
  echo "[run] chunk ${i}: $(basename "$chunk_text")"
  python "$runner_script" --input "$chunk_text" --output "$chunk_output" "${runner_args[@]}" >"$chunk_log" 2>&1
done
