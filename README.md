# textToAudioTTS

Audiobook and TTS pipeline for CSC Puhti and Mahti. This repo is set up to chunk long text, render each chunk with one or more TTS models, join the chunk WAVs into final audiobook files, and keep the result reproducible across clusters.

For live run status, see `RUNNING_STATUS.md`.

## What this repo is for

- Generate and compare audiobook-quality speech from long text.
- Run the heavy model stacks on CSC GPU nodes instead of locally.
- Keep verification outputs separate from full audiobook runs.
- Join chunked WAVs into a single final audio file once a model finishes.

## Main paths

- `library/` - source text, including `library/halfOfAYellowSun/half_of_a_yellow_sun.txt`
- `scripts/build_chunked_audiobook.py` - core chunker, batch runner, and WAV joiner
- `scripts/mahti/` - CSC bootstrap scripts, runners, and cluster-specific helpers
- `monitor_tts_progress.sh` - live Puhti/Mahti progress monitor
- `local_verify_chunks/` - accepted 2-chunk verification outputs
- `outputs/` - locally synced final outputs
- `RUNNING_STATUS.md` - current run notes and operator log

## Fastest way to run the audiobook

Use the Mahti full-run wrapper with two A100s and parallel model rendering:

```bash
PARALLEL_MODELS=1 FORCE=0 sbatch \
  --account project_2010549 \
  --partition gpusmall \
  --gres gpu:a100:2,nvme:900 \
  --cpus-per-task 32 \
  scripts/mahti/run_half_of_a_yellow_sun.sh
```

That path loads each model once, keeps Qwen3 and VibeVoice isolated, and is the preferred route for the full audiobook.

## Quick validation run

For a short smoke test, use one chunk:

```bash
MODE=preflight MODELS=vibevoice_realtime srun --pty \
  --account project_2010549 \
  --partition gpu \
  --gres gpu:v100:1 \
  --cpus-per-task 10 \
  --time 00:45:00 \
  scripts/mahti/run_half_of_a_yellow_sun.sh
```

You can switch `MODELS` to `qwen3_faster_clone` or pass both models if you want a small end-to-end pass.

## Direct model runners

These are the lower-level resume/debug entrypoints:

- `scripts/mahti/run_qwen3_batch_optimized.sh`
- `scripts/mahti/run_vibevoice_batch_optimized.sh`

They expect the audiobook work tree at:

`generated/audiobooks-half_of_a_yellow_sun-full/half_of_a_yellow_sun/chunks`

Use them when you need to resume a single model or inspect one runner in isolation.

## Monitoring

```bash
REMOTE_CLUSTERS=puhti,mahti ./monitor_tts_progress.sh
```

The monitor shows:

- active jobs on both clusters
- per-model chunk counts
- average sec/chunk and chunks/hr
- ETA
- GPU util and memory for running jobs

### Speed caveat

The reported speed is a live estimate, not a lab benchmark.

It is computed from the chunk files currently present in the output tree divided by the job elapsed time. On a resumed run, that means chunks that already existed before the current job started are still counted, so the average can look faster than the true incremental throughput. The model-specific line is usually more meaningful than the cluster summary; the cluster summary also aggregates all visible completed chunks on that cluster.

## What works

- 2-chunk verification outputs for both `qwen3_faster_clone` and `vibevoice_realtime`
- Qwen3 full audiobook generation and local sync
- VibeVoice resume on Mahti A100
- WAV joining through `scripts/build_chunked_audiobook.py`
- GPU usage, ETA, and per-model progress reporting in `monitor_tts_progress.sh`

## What does not work well

- Old hard-coded Puhti paths in ad hoc launchers
- Treating ETA as a precise prediction on resumed jobs
- Relying on the legacy direct runner paths without checking the current work tree

## Current outputs

- Final synced Qwen output: `outputs/audiobooks-half_of_a_yellow_sun-full/qwen3_faster_clone.wav`
- Synced summary: `outputs/audiobooks-half_of_a_yellow_sun-full/audiobook_summary.json`
- Synced Qwen render manifest: `outputs/audiobooks-half_of_a_yellow_sun-full/qwen_render_manifest.json`
- Verification artifacts: `local_verify_chunks/`

## Video generation

The verified local video renderer is `scripts/make_autoscroll_video.py`.

Working verification inputs:

- audio: `local_verify_chunks/qwen3_faster_clone.wav`
- chunk text dir: `local_verify_chunks/chunk_source/`
- matching chunk audio dir: `local_verify_chunks/half_of_a_yellow_sun/qwen3_faster_clone/chunks/`

Verified outputs:

- plain autoscroll: `local_verify_chunks/videos/qwen3_faster_clone_autoscroll.mp4`
- active line: `local_verify_chunks/videos/qwen3_faster_clone_active_line.mp4`

### Plain autoscroll

Use chunk text plus matching chunk audio when you want the scroll timing to follow the real chunk durations:

```bash
python scripts/make_autoscroll_video.py \
  --audio local_verify_chunks/qwen3_faster_clone.wav \
  --chunk-text-dir local_verify_chunks/chunk_source \
  --chunk-audio-dir local_verify_chunks/half_of_a_yellow_sun/qwen3_faster_clone/chunks \
  --output local_verify_chunks/videos/qwen3_faster_clone_autoscroll.mp4
```

### Active line video

Use this when you want the muted red underline that grows left-to-right under only the current line.

For proper sync, do not rely on `--text` alone. Use:

- `--chunk-text-dir` so the renderer knows the exact source text that produced the audio
- `--chunk-audio-dir` so it can match the real chunk boundaries
- `--active-line-timing asr` so the underline is aligned from `faster-whisper` word timestamps instead of coarse weighted line timing
- `--active-line-asr-cache-dir` so reruns reuse the alignment cache

```bash
python scripts/make_autoscroll_video.py \
  --audio local_verify_chunks/qwen3_faster_clone.wav \
  --chunk-text-dir local_verify_chunks/chunk_source \
  --chunk-audio-dir local_verify_chunks/half_of_a_yellow_sun/qwen3_faster_clone/chunks \
  --output local_verify_chunks/videos/qwen3_faster_clone_active_line.mp4 \
  --show-active-line \
  --active-line-timing asr \
  --active-line-asr-cache-dir local_verify_chunks/videos/asr_cache
```

### Notes

- `ffmpeg` must be installed and available on `PATH`.
- The active-line render uses `faster-whisper`. An easy way to run it without editing the repo environment is:

```bash
/Users/ruwodda/.local/bin/uv run --python 3.11 \
  --with faster-whisper \
  --with pillow \
  --with numpy \
  --with soundfile \
  python scripts/make_autoscroll_video.py ...
```

- The renderer matches chunk files by chunk id, so the chunk text directory can contain more chunks than the local verification audio directory. Only overlapping chunk ids are used.
- The red underline is only as accurate as the text/audio pair. If the WAV was generated from different text than the chunk text files, the underline will drift.

## More detail

- `scripts/mahti/README.md` - CSC cluster bootstrap and model-specific notes
- `docs/ModelChat.md` - long troubleshooting trail and previous run notes
