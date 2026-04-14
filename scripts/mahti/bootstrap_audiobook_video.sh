#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck disable=SC1091
source "$SCRIPT_DIR/common.sh"

load_pytorch_module 2.9

bootstrap_audiobook_video() {
    ensure_python_venv "audiobook-video"
    activate_python_venv "audiobook-video"

    python -m pip install faster-whisper pillow numpy soundfile imageio-ffmpeg

    python - <<'PY'
import os
import shlex
from pathlib import Path

import imageio_ffmpeg

venv_bin = Path(os.environ["VIRTUAL_ENV"]) / "bin"
ffmpeg_binary = Path(imageio_ffmpeg.get_ffmpeg_exe())
wrapper_path = venv_bin / "ffmpeg"
wrapper_path.write_text(
    "#!/usr/bin/env bash\n"
    f"exec {shlex.quote(str(ffmpeg_binary))} \"$@\"\n",
    encoding="utf-8",
)
wrapper_path.chmod(0o755)
print(f"[csc] bundled ffmpeg wrapper: {wrapper_path}")
PY
}

run_bootstrap_once "audiobook-video" bootstrap_audiobook_video
activate_python_venv "audiobook-video"

log "Audiobook video bootstrap completed"
