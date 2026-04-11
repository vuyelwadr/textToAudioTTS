#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck disable=SC1091
source "$SCRIPT_DIR/common.sh"

load_pytorch_module 2.9

bootstrap_voxcpm2() {
    ensure_python_venv "voxcpm2"
    activate_python_venv "voxcpm2"

    python -m pip install voxcpm soundfile faster-whisper
    python_hf_download "openbmb/VoxCPM2" "$MAHTI_MODEL_ROOT/voxcpm/openbmb__VoxCPM2"
}

run_bootstrap_once "voxcpm2" bootstrap_voxcpm2
activate_python_venv "voxcpm2"

log "VoxCPM2 bootstrap completed"
