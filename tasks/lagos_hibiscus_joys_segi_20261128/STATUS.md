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
  - Active-line MP4: `1HT5aU_11v2qLEhXHSAQRMSoOkYsiI_LC` (`2,756,585,039 B`, `1920x1080`, `17,706,916 ms` / `4:55:07`)
- `Purple Hibiscus (Chimamanda Ngozi Adichie)`: `1VhfpJj6iQBoeM4QgJRpEjn8EH57oUtbW`
  - Source EPUB: `1VKIfo6ybcxvEEhGrgyphr16E1BNpBkGO` (`302,837 B`)
  - Clean `.txt`: `119EyGOcAaMmF7OFW0kUwM3NGaBmSiFv4` (`457,142 B`)
  - Active-line MP4: `1YfA6mgMrnDIrl2xZItzAZNMqJwVendJD` (`4,303,119,601 B`, `27,534.082 s` muxed WAV / `7:38:54`)
- `The Joys of Motherhood (Buchi Emecheta)`: `1vPaI0tcBd6rPAdhYGhxqaLCtJeT0jT9w`
  - Source EPUB: `1kMl5reCM6T9jN6qUuHYakG2PqoXlLErx` (`245,377 B`)
  - Clean `.txt`: `19hxP-ei1XBwHArgxa16aQoHExundDrsn` (`474,272 B`)
  - Active-line MP4: `1fuE5JDkRGC_mp1n1t99vsOFdItjooY7E` (`4,531,007,595 B`, `28,315.122 s` muxed WAV / `7:51:55`)
- `The Secret Lives of Baba Segi's Wives (Lola Shoneyin)`: `1DxabxQgWFzZajBUXYToy0HQcrGpr2oSJ`
  - Source PDF: `1f39HRPLvPPcrSSdhAxEGKOloN5cEIulz` (`1,105,865 B`)
  - Clean `.txt`: `1ySCernG7xc9E2ykdEMcVW3Fa91rMlM0P` (`391,787 B`)
  - Active-line MP4: `1jXuDkeXJesIOALEvXRRuAljX_KEQnBSK` (`3,732,772,377 B`, `1920x1080`, `23,363,374 ms` / `6:29:23`)

## Slurm Jobs on `roihu` (`gpumedium`, `CHUNK_SIZE=850`, `AUDIT_CHUNKS=1`, `VIDEO_RENDER_MODE=submit_cpu`)

- `lagos-qwen` GPU `3523042` (`COMPLETED 0:0`, `01:32:55`, 430 chunks, 0 blocking) -> CPU `3524424` (`COMPLETED 0:0`, `00:25:21`, `11.72x` realtime)
- `babasegi-qwen` GPU `3523043` (`COMPLETED 0:0`, `01:50:17`, 581 chunks, 0 blocking) -> CPU `3524801` (`COMPLETED 0:0`, `00:42:49`, `9.10x` realtime)
- `hibiscus-qwen` GPU `3523044` (`COMPLETED 0:0`, `02:16:22`, 654 chunks, 0 blocking after 1/2 heal) -> CPU `3525072` failed at `00:41:45` (`Disk quota exceeded` on `/scratch`) -> rerun CPU `3532859` reusing `asr_cache` (`COMPLETED 0:0`, `00:34:42`, `13.31x` realtime)
- `joys-qwen` GPU `3523045` (`COMPLETED 0:0`, `02:22:47`, 709 chunks, 0 blocking after 1/2 heal) -> CPU `3525118` failed (`Broken pipe` / disk quota) -> rerun CPU `3532860` reusing `asr_cache` (`COMPLETED 0:0`, `00:36:56`, `12.82x` realtime)
- All four runs' `.mp4`, `.wav`, and `chunks/*.wav` scratch files were pruned on `roihu` after verifying Drive uploads (keeping audit/timing/summary JSONs); `/scratch/project_2010549` stands at `27G` free (`224G / 250G`).

## Completed Re-run: `Passport to Magonia` (`cleaned_20261128_v1`)

- Nov 14 Drive upload (`17TRP5hZmKzqg2wBLtoKUFqlKFSwLWNAQ` & duplicate `1anVgB4_FrGrEJ13OzK-msxKd8YoSvwvU`, `7,991,508,006 B`) came from pre-fix run where `audit_summary.json` had 2 takes hitting the `163.84s` Qwen decoder ceiling (chunks `969`, `1105`) and broken PDF line/plate OCR.
- Re-extracted `library/passportToMagonia/passportToMagonia.txt` cleanly with `extract_clean_magonia.py` (hybrid PyMuPDF + macOS Vision OCR: `127,565` words, `1,851` blocks, `9` chapters including Foreword 2014, Preface, Ch. 1–5, Appendix essay, and all 923 row-aligned sighting cases; dropped press-reference dump, plate OCR garbage, bottom footnotes, Notes, and Index; `1,134` chunks, `max=852`; `sha256=171f0947...`).
- Uploaded cleaned TXT to Drive (`passportToMagonia_cleaned.txt`: `1Ho-TEkqMA32CKwBzKgWhVXXff7OKbODJ`, `738,005 B`).
- Slurm `3536113` (`gpumedium`, `COMPLETED 0:0`, `04:24:17`, 1,136 chunks, `0` blocking after 1/2 heal) -> CPU video `3538730` (`small`, `COMPLETED 0:0`, `01:27:47`, `9.43x` realtime, `49,577.765 s` / `13:46:18` muxed WAV).
- Uploaded `passportToMagonia_qwen3_faster_clone_active_line_cleaned.mp4` (`1XCbUbrqWa6KKrtrhqEfDMqSKo47z2kz2`, `7,585,285,215 B`) to `1nzHduYcJ60xTE3YUg6X_AYCC6m2T8jMF` (existing Nov 14 MP4s left in place).
- Pruned `.mp4`, `.wav`, and `chunks/*.wav` from `generated/audiobooks-passport_to_magonia-cleaned_20261128_v1` on `roihu` (`94M` metadata remaining; `/scratch/project_2010549` at `27G` free / `224G` used).
