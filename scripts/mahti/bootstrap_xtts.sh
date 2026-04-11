#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck disable=SC1091
source "$SCRIPT_DIR/common.sh"

load_pytorch_module 2.9
ensure_python_venv "xtts-v2"
activate_python_venv "xtts-v2"

python -m pip install "TTS>=0.22.0"
python - <<'PY'
from TTS.api import TTS

TTS("tts_models/multilingual/multi-dataset/xtts_v2")
PY

log "XTTS v2 bootstrap completed"