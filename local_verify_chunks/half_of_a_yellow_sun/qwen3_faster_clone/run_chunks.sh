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
source scripts/mahti/bootstrap_faster_qwen3_tts.sh
runner_script=scripts/mahti/run_faster_qwen3_tts.py
runner_args=(
  --generation-mode
  clone
  --xvec-only
  --temperature
  0.88
  --top-k
  55
  --reference-audio
  outputs/video_downloads/haCxgJSFmFc/haCxgJSFmFc_reference_8s.wav
)
force_flag=0
chunk_texts=(
  /scratch/project_2010549/ruwododa/textToAudioTTS-puhti/generated/local_verify_chunks_remote/half_of_a_yellow_sun/chunks/chunk_0000_962035f2.txt
  /scratch/project_2010549/ruwododa/textToAudioTTS-puhti/generated/local_verify_chunks_remote/half_of_a_yellow_sun/chunks/chunk_0001_6deeaec9.txt
)
chunk_outputs=(
  /scratch/project_2010549/ruwododa/textToAudioTTS-puhti/generated/local_verify_chunks_remote/half_of_a_yellow_sun/qwen3_faster_clone/chunks/chunk_0000_962035f2.wav
  /scratch/project_2010549/ruwododa/textToAudioTTS-puhti/generated/local_verify_chunks_remote/half_of_a_yellow_sun/qwen3_faster_clone/chunks/chunk_0001_6deeaec9.wav
)
chunk_logs=(
  /scratch/project_2010549/ruwododa/textToAudioTTS-puhti/generated/local_verify_chunks_remote/half_of_a_yellow_sun/qwen3_faster_clone/logs/chunk_0000_962035f2.log
  /scratch/project_2010549/ruwododa/textToAudioTTS-puhti/generated/local_verify_chunks_remote/half_of_a_yellow_sun/qwen3_faster_clone/logs/chunk_0001_6deeaec9.log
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
