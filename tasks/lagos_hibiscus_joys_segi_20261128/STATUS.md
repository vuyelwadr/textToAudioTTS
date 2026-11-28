# 2026-11-28 Batch: Four Downloads Books & Magonia Re-run Prep

## Extracted & Cleaned Texts

| Book | Source | Clean `.txt` | Words | Chapters | Chunks (`max=850`) |
|---|---|---|---:|---:|---:|
| Nearly All the Men in Lagos Are Mad (Damilare Kuku) | `/Users/ruwodda/Downloads/Nearly All the Men in Lagos Are Mad (Damilare Kuku).epub` | `library/nearlyAllTheMenInLagosAreMad/nearlyAllTheMenInLagosAreMad.txt` | 54,022 | 12 | 428 |
| Purple Hibiscus (Chimamanda Ngozi Adichie) | `/Users/ruwodda/Downloads/Purple Hibiscus (Chimamanda Ngozi Adichie).epub` | `library/purpleHibiscus/purpleHibiscus.txt` | 83,130 | 4 parts | 653 |
| The Joys of Motherhood (Buchi Emecheta) | `/Users/ruwodda/Downloads/The Joys of Motherhood (Buchi Emecheta).epub` | `library/joysOfMotherhood/joysOfMotherhood.txt` | 89,046 | 18 | 705 |
| The Secret Lives of Baba Segi's Wives (Lola Shoneyin) | `/Users/ruwodda/Downloads/The Secret Lives Of Baba Segis Wives (Lola Shoneyin, Titilola Alexandrah Shoneyin).pdf` | `library/secretLivesOfBabaSegisWives/secretLivesOfBabaSegisWives.txt` | 72,190 | 28 | 576 |

Note: `Freshwater (Akwaeke Emezi).epub` in Downloads was already rendered & verified in Drive (`1W1-X5kHLXfJTiJh_BfY1YmHVY24hpFpe`: `freshwater_qwen3_faster_clone_active_line.mp4`, `3,061,517,331 B`, `5h23m30s`).

## Google Drive Folders (`Books` `1hwBGIjlCFDitWVfP23-jkRyyPDeMGkRK`)

- `Nearly All the Men in Lagos Are Mad (Damilare Kuku)`: `1VzuVq-TOE55DE1ffZkVwKJf8eNJ46vAF`
  - Source EPUB: `1J110yGT1Iu1yXnmU_SRQMYNdtm_B7vn-` (`722,245 B`)
  - Clean `.txt`: `1HE2XjQU3VtYgPy0PW069jkhw28NnioS3` (`296,970 B`)
- `Purple Hibiscus (Chimamanda Ngozi Adichie)`: `1VhfpJj6iQBoeM4QgJRpEjn8EH57oUtbW`
  - Source EPUB: `1VKIfo6ybcxvEEhGrgyphr16E1BNpBkGO` (`302,837 B`)
  - Clean `.txt`: `119EyGOcAaMmF7OFW0kUwM3NGaBmSiFv4` (`457,142 B`)
- `The Joys of Motherhood (Buchi Emecheta)`: `1vPaI0tcBd6rPAdhYGhxqaLCtJeT0jT9w`
  - Source EPUB: `1kMl5reCM6T9jN6qUuHYakG2PqoXlLErx` (`245,377 B`)
  - Clean `.txt`: `19hxP-ei1XBwHArgxa16aQoHExundDrsn` (`474,272 B`)
- `The Secret Lives of Baba Segi's Wives (Lola Shoneyin)`: `1DxabxQgWFzZajBUXYToy0HQcrGpr2oSJ`
  - Source PDF: `1f39HRPLvPPcrSSdhAxEGKOloN5cEIulz` (`1,105,865 B`)
  - Clean `.txt`: `1ySCernG7xc9E2ykdEMcVW3Fa91rMlM0P` (`391,787 B`)

## Slurm Jobs on `roihu` (`gpumedium`, `CHUNK_SIZE=850`, `AUDIT_CHUNKS=1`, `VIDEO_RENDER_MODE=submit_cpu`)

- `3523042`: `lagos-qwen` (`tasks/lagos_hibiscus_joys_segi_20261128/submit_lagos.slurm`)
- `3523043`: `babasegi-qwen` (`tasks/lagos_hibiscus_joys_segi_20261128/submit_baba_segi.slurm`)
- `3523044`: `hibiscus-qwen` (`tasks/lagos_hibiscus_joys_segi_20261128/submit_purple_hibiscus.slurm`)
- `3523045`: `joys-qwen` (`tasks/lagos_hibiscus_joys_segi_20261128/submit_joys_of_motherhood.slurm`)

## Staged Re-run: `Passport to Magonia` (`cleaned_20261128_v1`)

- Nov 14 Drive upload (`17TRP5hZmKzqg2wBLtoKUFqlKFSwLWNAQ` & duplicate `1anVgB4_FrGrEJ13OzK-msxKd8YoSvwvU`, `7,991,508,006 B`) came from pre-fix run where `audit_summary.json` had 2 takes hitting the `163.84s` Qwen decoder ceiling (chunks `969`, `1105`) and pre-scrubbed PDF running heads.
- Scrubbed `library/passportToMagonia/passportToMagonia.txt` (`130,906` words, `762,626 B`, `sha256=1d833434...`) is now synced to `roihu`, and `tasks/lagos_hibiscus_joys_segi_20261128/submit_magonia_cleaned.slurm` is staged on `roihu`.
- Intentionally held from simultaneous `sbatch` until at least one active book is uploaded/pruned from `/scratch/project_2010549` (currently `28G` free of `250G`, with ~24–27 GB expected across the 4 queued books plus active unrelated job `3522924`).
