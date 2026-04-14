#!/bin/bash
#SBATCH --job-name=vibebatchopt
#SBATCH --output=%j.out
#SBATCH --error=%j.err
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
set -euo pipefail

REPO_ROOT="/scratch/project_2010549/ruwododa/textToAudioTTS-puhti"
export REPO_ROOT
MAHTI_WORK_ROOT="$REPO_ROOT"
MAHTI_ENV_ROOT="$MAHTI_WORK_ROOT/venvs"
MAHTI_EXTERNAL_ROOT="$REPO_ROOT/external"
export MAHTI_EXTERNAL_ROOT
MAHTI_CACHE_ROOT="$REPO_ROOT/cache"
export REPO_ROOT MAHTI_WORK_ROOT MAHTI_ENV_ROOT MAHTI_EXTERNAL_ROOT MAHTI_CACHE_ROOT

cd "$REPO_ROOT"
source scripts/mahti/bootstrap_vibevoice.sh 2>&1 | tail -3
source venvs/vibevoice/bin/activate
source scripts/mahti/common.sh
load_pytorch_module 2.9
source "$MAHTI_ENV_ROOT/vibevoice/bin/activate"

INPUT_DIR="/scratch/project_2010549/ruwododa/textToAudioTTS-puhti/generated/audiobooks-half_of_a_yellow_sun-full/chunks"
OUTPUT_DIR="/scratch/project_2010549/ruwododa/textToAudioTTS-puhti/generated/audiobooks-half_of_a_yellow_sun-full/vibevoice_realtime/chunks"

python scripts/mahti/run_vibevoice_batch_optimized.py \
    --input-dir "$INPUT_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --prefix "chunk_" \
    --speaker "Mike" \
    --cfg-scale 1.5 \
    --ddpm-steps 4 \
    --resume

echo "=== VIBEVOICE BATCH PROCESSING DONE ==="
