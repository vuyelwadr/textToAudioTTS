# Reality Switch Technologies — 2026-11-22

Source: `Reality Switch Technologies ... (Andrew R. Gallimore).pdf`, 336 pages,
copied out of `~/Downloads` with Finder (sandbox cannot read Downloads).

Text preparation: `scripts/pdf_to_book_text.py` pages 7–299, `--min-font-size
9.5` (keeps 10 pt chapter heads, drops 8 pt running heads/quotes and 9 pt
figure captions), Japanese-only lines and `<XXXXXX_...>` watermarks dropped,
page numbers dropped, ligatures/hyphenation repaired.

- Clean text: `library/realitySwitch/realitySwitch.txt`, 55,491 words
- Run: `full_20261122_v1`, `CHUNK_SIZE=850`, `AUDIT_CHUNKS=1`, `FORCE=1`,
  Roihu `gpumedium` 2× GH200, `VIDEO_RENDER_MODE=submit_cpu`
- Initial job: 3327129 (failed audit on chunk 274)
- Resume job: 3329176
- Video: 3,547,433,955 B, Drive id `1Bz7DIaU_UHko37PRfhK1hj3NFePEH2Hc`

Chunk 274 was a figure caption/label soup (`5HT2AR K-channel`, `Depolarisation`,
`IP3 DAG`, …) that Qwen could not read back consistently. Removed the label
lines from `chunk_0274_4f92339b.txt`, deleted its WAV and ASR cache, and
resumed with `FORCE=0` so only that chunk is resynthesized.

- Drive folder: `1wdfpi8RfjDTyzl71iuQyoySYPLJ8lu4w`
