#!/bin/bash
#SBATCH --job-name=qwen3batchopt
#SBATCH --output=%j.out
#SBATCH --error=%j.err
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
set -euo pipefail

export PATH="/usr/bin:/bin:/usr/local/bin:$PATH"

REPO_ROOT="/scratch/project_2010549/ruwododa/textToAudioTTS-puhti"
export REPO_ROOT
MAHTI_WORK_ROOT="$REPO_ROOT"
MAHTI_ENV_ROOT="$MAHTI_WORK_ROOT/venvs"
MAHTI_EXTERNAL_ROOT="$REPO_ROOT/external"
export MAHTI_EXTERNAL_ROOT
MAHTI_CACHE_ROOT="$REPO_ROOT/cache"
export REPO_ROOT MAHTI_WORK_ROOT MAHTI_ENV_ROOT MAHTI_EXTERNAL_ROOT MAHTI_CACHE_ROOT

cd "$REPO_ROOT"
source scripts/mahti/bootstrap_faster_qwen3_tts.sh 2>&1 | tail -3
source venvs/faster-qwen3-tts/bin/activate

INPUT_DIR="/scratch/project_2010549/ruwododa/textToAudioTTS-puhti/generated/audiobooks-half_of_a_yellow_sun-full/chunks"
OUTPUT_DIR="/scratch/project_2010549/ruwododa/textToAudioTTS-puhti/generated/audiobooks-half_of_a_yellow_sun-full/qwen3_faster_clone/chunks"

python scripts/mahti/run_qwen3_batch_optimized.py \
    --input-dir "$INPUT_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --prefix "chunk_" \
    --generation-mode "clone" \
    --xvec-only \
    --language "English" \
    --max-new-tokens 2048 \
    --temperature 0.88 \
    --top-k 55 \
    --top-p 1.0 \
    --repetition-penalty 1.05 \
    --resume

echo "=== QWEN3 BATCH PROCESSING DONE ==="
