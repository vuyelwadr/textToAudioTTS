# Repo Agent Notes

Canonical global workflow: `/Users/ruwodda/.codex/instructions.md`

Project-specific rules for this repo:

- For long audiobook runs on CSC, keep GPU jobs focused on text chunking, TTS, and chunk audit. Do not render the final MP4 inline on a GPU job unless the user explicitly asks for that. Use `VIDEO_RENDER_MODE=submit_cpu`.
- Keep `AUDIT_CHUNKS=1` for production audiobook runs. Do not mark a run complete if the chunk audit reports blocking chunks.
- The chunk audit now also treats any take at/above 158 s (Qwen3-TTS's 2048-token / 163.84 s decoder ceiling) or below 65% expected-word coverage as blocking, and `build_chunked_audiobook.py` re-synthesizes only those chunk indices automatically (up to `--max-heal-attempts`, default 2) before failing the run.
- Keep `--sanitize-prechapter-note-blocks` enabled. It is the default guardrail against note/endnote walls being turned into audiobook chunks.
- Before chunking a PDF-derived book, scrub PDF page furniture with `scripts/pdf_to_book_text.py` (PyMuPDF block extraction, ligature repair, page-number drop) and/or `scripts/scrub_running_heads.py` (remove repeated running heads and rejoin the sentence they interrupted). No page title or page number may remain mid-sentence; only real chapter/section breaks should break the text.
- For Qwen full-book runs, keep chunks small enough to avoid the model's fixed output ceiling. The production wrapper default is `CHUNK_SIZE=2200` and refuses values above `2600` unless `ALLOW_LARGE_QWEN_CHUNKS=1`; do not raise it without proving the chunk audit still passes.
- When generating or rerendering active-line video, reuse the chunk ASR cache with `--active-line-asr-cache-dir` whenever it exists.
- Prefer the cleaned `effective_input` and any `corrected_chunk_text_dir` over the raw source text when rendering video or debugging sync.
- The chunk alignment audit also recovers Whisper 30s-window timing dropouts via `scripts/asr_gap_recovery.py`, detects garbled audio gaps (`>= 3.2 s`) or unmatched spans (`>= 18` words), and retries healing with varied temperatures up to `--max-heal-attempts 4`.
- After any text-cleaning or chunking-rule change, use a fresh output root instead of resuming on top of a known-bad run tree.
- For automated verification, Google Drive `Books/` delivery (`.mp4`, `_chapter_gaps.wav`, source book PDF/EPUB/MOBI, and cleaned `.txt`), and heavy `/scratch` cleanup, run `scripts/publish_audiobooks_to_drive.py --watch --prune-scratch` so only `blocking_issue_count == 0` and `audit_version >= 2` builds are uploaded and verified before pruning.
- Never call an audiobook run done until you have checked the actual artifact, the chunk audit summary, and the Slurm job state yourself.
