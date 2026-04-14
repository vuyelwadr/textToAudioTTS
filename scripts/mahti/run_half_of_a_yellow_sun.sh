#!/bin/bash
#
# Half of a Yellow Sun audiobook runner.
#
# Usage:
#   MODE=preflight MODELS=vibevoice_realtime srun --pty --account <project> \
#     --partition gpu --gres gpu:v100:1 --cpus-per-task 10 --time 00:45:00 \
#     scripts/mahti/run_half_of_a_yellow_sun.sh
#
#   MODE=full PARALLEL_MODELS=1 FORCE=0 sbatch --account <project> \
#     --partition gpusmall --gres gpu:a100:2,nvme:900 --cpus-per-task 32 \
#     scripts/mahti/run_half_of_a_yellow_sun.sh
#

set -euo pipefail

if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/scripts/mahti/common.sh" ]]; then
    SCRIPT_DIR="${SLURM_SUBMIT_DIR}/scripts/mahti"
else
    SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
fi

# shellcheck disable=SC1091
source "$SCRIPT_DIR/common.sh"
load_pytorch_module 2.9

export MAHTI_ENV_ROOT="$MAHTI_WORK_ROOT/venvs"
export CSC_ENV_ROOT="$MAHTI_ENV_ROOT"
export MAHTI_EXTERNAL_ROOT="$MAHTI_WORK_ROOT/external"
export MAHTI_MODEL_ROOT="$MAHTI_WORK_ROOT/models"
export MAHTI_CACHE_ROOT="$MAHTI_WORK_ROOT/cache"

MODE="${MODE:-preflight}"
MODELS=(${MODELS:-qwen3_faster_clone vibevoice_realtime})
CHUNK_LIMIT="${CHUNK_LIMIT:-1}"
PARALLEL_MODELS="${PARALLEL_MODELS:-}"
FORCE="${FORCE:-0}"
INPUT_FILE="${INPUT_FILE:-$REPO_ROOT/library/halfOfAYellowSun/half_of_a_yellow_sun.txt}"
REFERENCE_AUDIO="${REFERENCE_AUDIO:-$REPO_ROOT/outputs/video_downloads/haCxgJSFmFc/haCxgJSFmFc_reference_8s.wav}"
OUTPUT_DIR="${OUTPUT_DIR:-$MAHTI_WORK_ROOT/generated/audiobooks-half_of_a_yellow_sun-${MODE}}"
WORK_DIR="${WORK_DIR:-$MAHTI_WORK_ROOT/generated/audiobooks-half_of_a_yellow_sun-${MODE}}"

args=(
    --input "$INPUT_FILE"
    --models "${MODELS[@]}"
    --output-dir "$OUTPUT_DIR"
    --work-dir "$WORK_DIR"
    --reference-audio "$REFERENCE_AUDIO"
)

case "$MODE" in
    preflight)
        if [[ -z "$PARALLEL_MODELS" ]]; then
            PARALLEL_MODELS=0
        fi
        args+=(--max-chunks "$CHUNK_LIMIT")
        ;;
    full)
        if [[ -z "$PARALLEL_MODELS" ]]; then
            PARALLEL_MODELS=1
        fi
        ;;
    *)
        die "unknown MODE: $MODE"
        ;;
esac

if [[ "$PARALLEL_MODELS" == "1" ]]; then
    args+=(--parallel-models)
fi

if [[ "$FORCE" == "1" ]]; then
    args+=(--force)
fi

python "$SCRIPT_DIR/../build_chunked_audiobook.py" "${args[@]}"
