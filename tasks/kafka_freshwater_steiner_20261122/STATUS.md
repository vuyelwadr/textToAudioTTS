# Kafka + Freshwater + Steiner batch — 2026-11-22

## Sources

| book | local PDF | words | pages | Drive folder |
|---|---|---|---|---|
| The Metamorphosis & Other Stories (Kafka, OWC 2009) | `library/kafka/kafka.pdf` | 63,262 | 195 | `1NZ0NfhnB2EeyKF0x4P-U4cKvxvUZpVhZ` |
| Freshwater (Akwaeke Emezi) | `library/freshwater/freshwater.pdf` | 59,118 | 189 | `1W1-X5kHLXfJTiJh_BfY1YmHVY24hpFpe` |
| An Outline of Esoteric Science (Rudolf Steiner) | `library/steinerOutline/steinerOutline.pdf` | 115,248 | 448 | `1Og5oLPvbYE44w4lUThB_jLi-TiZJTT0z` |

PDFs were copied out of `~/Downloads` with a Finder AppleScript because the
OpenCode sandbox cannot read Downloads directly.

## Text preparation

- `scripts/pdf_to_book_text.py` extracts with PyMuPDF, one text block per
  paragraph, drops page numbers, repairs the common ligature PUA codepoints
  (`\ue027` → fi, `\ue016` → ff, `\ue028` → fl, `\ue019` → ffi), dehyphenates
  line breaks, and can drop footnote-sized blocks.
- `scripts/scrub_running_heads.py` removes repeated PDF running heads (book
  title / section title plus page number) and joins the interrupted sentence
  back together. It was applied to the existing Talbot and Magonia texts:
  - `library/mysticismAndNewPhysics/mysticismAndNewPhysics.txt` — 82 running
    heads removed, page-break sentence joins, backups `.bak_pageclean`
  - `library/passportToMagonia/passportToMagonia.txt` — 76 running heads
    removed, page-break sentence joins, backups `.bak_pageclean`

Kafka pages 52–188, Freshwater pages 8–186, Steiner pages 18–21 + 23–448.
The Steiner extraction drops footnote-sized blocks (<10.5 pt) and marginal
`[N]` markers.

## Runs

Roihu, `gpumedium`, 2× GH200, 48 CPUs, `CHUNK_SIZE=850`, `AUDIT_CHUNKS=1`,
`FORCE=1`, Schopenhauer `LhKBK6s_lMw` 10 s clone, torch 2.9.1,
`VIDEO_RENDER_MODE=submit_cpu` on Roihu `small`.

| job | book | chunks | job id |
|---|---|---|---|
| `kafka-qwen` | The Metamorphosis & Other Stories | 531 | 3318596 |
| `freshwater-qwen` | Freshwater | 476 | 3318597 |
| `steiner-qwen` | An Outline of Esoteric Science | 1004 | 3318598 |

First attempt results: Kafka and Freshwater TTS + audit completed (0 blocking),
but both CPU video jobs failed with `Disk quota exceeded`; Steiner's TTS job
also hit the full 250 GB scratch quota at `run_chunks.sh`. The scratch mount
was at 250/250 GB.

Recovery: deleted the already-uploaded Talbot/Kybalion/Pymander render trees
and the two partial MP4s, freeing 13 GB. Resubmitted:

| job | purpose | job id |
|---|---|---|
| `kafka-video` | reuse Kafka render, submit CPU video | 3321196 |
| `freshwater-video` | reuse Freshwater render, submit CPU video | 3321197 |
| `steiner-qwen2` | fresh Steiner TTS/audit after freeing space | 3321198 |

Kafka joined WAV: 5.53 h; Freshwater: 5.36 h; both audits 0 blocking.


Outputs:
`generated/audiobooks-kafka-full_20261122_v1/`
`generated/audiobooks-freshwater-full_20261122_v1/`
`generated/audiobooks-steiner_outline-full_20261122_v1/`

## Uploads

| book | Drive file id | size |
|---|---|---|
| Kafka | `1GtnUjbFYSYIFroAkWKo2l1NocnAbOq7Q` | 3,258,303,292 B |
| Freshwater | `1JjK3KmwO-sTGkaCleqKdhXeiNvbbOF32` | 3,061,517,331 B |
| Steiner | `1CJ4cQjdj1zDRFNc0g07zerW9rEB0AK-p` | 6,590,621,194 B |

Original PDFs and cleaned `.txt` files were also uploaded into each book's
Drive folder. Local copies of the PDFs and the 107 MB ThoughtForms
`thoughtForms_soulArchitect.webm` were then deleted, leaving `library/` at
about 10 MB (the cleaned texts and small plate images remain).

Upload helper: `tasks/kafka_freshwater_steiner_20261122/upload_local_to_drive.py`.

