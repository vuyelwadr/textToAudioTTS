# Roihu Audiobook + Moving-Line Video Batch (`2026-12-16`)

Account: **`project_2010549` ("mastersThesis") ONLY** on CSC **Roihu** (`/scratch/project_2010549/ruwododa/textToAudioTTS-roihu`).

## 1. Old Media Archival to `Drive/Junk` & Roihu Cleanup (`R5`)

- Google Drive destination: `Drive/Junk` (`1Cg5VO1gdaC3jWKsLhpgzXWz-MfZwGxb1`) / `roihu_old_audio_video_20261216` (`11Dnm0qxRJBQMCPJjjnlBpwt2wKdQz921`)
- Archival receipt ledger: [drive_junk_receipts.json](drive_junk_receipts.json) (`16` files, `6,028,234,999` bytes total, verified byte-size + MD5 before deleting Roihu originals)

| File | Bytes | Drive ID | MD5 |
|---|---:|---|---|
| `v01-ocean-of-brahman.mp4` | 1,494,826,837 | `1KSB8OhN4JgfC1r6436HgJaC-88ToI19I` | `3f27b0c62b5b4bc7a3c4fb2dcea1d3be` |
| `v04-time-is-a-god.mp4` | 592,668,542 | `1-wipsiMfxGy4_lhgmZ1d25Zh5ui7kL7h` | `e720188549e32594e01d195e1b2ee2e6` |
| `v04-time-is-a-god_v1.mp4` | 594,601,715 | `1KsDskn8CNc1HdevlgmvwKelEDsM8HyZm` | `ca31fc4d3316e875e2460c51ba838729` |
| `v06-case-files.mp4` | 103,547,276 | `1L1o6KmUtk02aPsUgxxwPWR1nWNphhdPw` | `dbf34b5bebc3ba96a9d09009000f3b7f` |
| `v07-shadow-theatre.mp4` | 639,051,770 | `1ZmIyc9dm669gqXWaSxpE2anoZs52AVgA` | `60af0cab4b025d856faa8f7ce454a1d2` |
| `v07-shadow-theatre_v1.mp4` | 637,878,926 | `1feVoMaJ4XtdcdsyrNj6sBxc_2kIKX1LL` | `5956b119963d70353d3be630e02789ea` |
| `m01-eleusis-to-hopkins.mp4` | 106,204,917 | `1aFeatofQW6nYV9_hPIBtYq0zeP_b9zgQ` | `c9578ad5555789dcfbe90e398b8b484d` |
| `v02-word-made-light.mp4` | 678,717,414 | `1zdv76RetdcqI6gHiuL34xu4pACYk9bMO` | `40920f34afbde73205757f76a54ebce3` |
| `v02-word-made-light_crf26.mp4` | 492,576,342 | `1mnhBBhSz7n-iJDI-P4SC1l31GiVDglBn` | `875373f74a280227e888adadbd2692db` |
| `v05c01.mp4` | 55,840,550 | `1I66FEWN9hmstZh9JSdXVWQDxI6PL1DyT` | `25b68a3349ac56789b1b1bb70ef649bd` |
| `v05c03.mp4` | 80,735,251 | `1mjPN4IEfMRyWxfOGGKhQeHDL9B1KLHWl` | `9a9528995b527e0cd5f9afcde1ef2c11` |
| `v05c05.mp4` | 64,631,779 | `1iYsgpKTJpctNSIDKzI6nBQCyn9pscFGc` | `2de38ac6dc6cf3a8f4c8d725f243037f` |
| `v05c07.mp4` | 69,022,102 | `1venf7Sy8HsMxNJjlkjPrTHn6JqxuNk05` | `5c7593a14e18105949324be0a07e9589` |
| `v05c08.mp4` | 33,052,316 | `1XPaq6AyQZptOKaoxdsFroPgbxGu7bG9p` | `fdb369b5d2cc62b012f89c35f7319e8e` |
| `v05cine-c08.mp4` | 62,747,452 | `1VZr8cYZQxPl00zWTYiQaQ9-aBvIZpmP7` | `115a80a26b3c77cab2283bf988e5002c` |
| `thoughtForms_soulArchitect.wav` | 322,131,810 | `1GBCig4ub9fiWk8Dts4-icPuViccoB8-d` | `4edc48469d15b6ecf175b144517a58aa` |

- Deleted Roihu originals (verified gone):
  - `/scratch/project_2010549/ruwododa/hindu-render`
  - `/scratch/project_2010549/ruwododa/hindu-csc`
  - `/scratch/project_2010549/ruwododa/textToAudioTTS-roihu/library/thoughtForms/soul_architect/thoughtForms_soulArchitect.wav`
  - Plus stale caches/venvs/old generated runs cleaned earlier.
- Verified `csc-workspaces`:
  - `/scratch/project_2010549`: `112G/250G`, `173K/500K files` (`165K` immediately after cleanup)
  - `/projappl/project_2010549`: `2.9G/15G`, `47K/150K files`
  - `/users/ruwododa`: `1.7G/15G`, `32K/150K files`

## 2. `~/Downloads` Books from `2026-12-15` & `2026-12-16` (`R1`)

- Matching books found: **13** (`10` from `2026-12-16`, `3` from `2026-12-15`).
- Clean replacement used: `Divine Horsemen The Living Gods of Haiti (Maya Deren).pdf` (`Dec 16 01:28:08`) in place of earlier corrupted duplicate `Divine Horsemen The Living Gods of Haiti (1953. 1970. 1983) (Maya Deren etc.).pdf` (`Dec 16 00:41:41`).
- Non-book Downloads from `Dec 15–16` excluded: `goodreads_library_export.csv`, `192.168.0.1`, `WhatsApp Unknown 2026-12-15 at 21.10.50.zip`, `E55379D7-A8DE-478D-A54E-D1848866A963.JPG`, `lasku 2.pdf`, `lasku.pdf`, `Korvauspäätös henkilövahingosta.pdf`, `Kirkka-Flow-Campaign/`, `iOS-IPAs/`.
- Extraction QA (`build_texts.py --show-samples`): `drop=0/0`, `pua=0`, `cyr=0`, `neg=0`, `gut=False`, `fb=False` across all 13 cleaned texts (`sanitized_changed=False` in chunker dry-run).

## 3. Queued Books, BU Estimates, & Priority Order (`R2`, `R3`, `R4`, `R6`)

- **Remaining unqueued matching books (`R4`): `0`** (`13 / 13` queued).
- **Pipeline settings across all 13 Slurm scripts (`submit_01_*.slurm`..`submit_13_*.slurm`)**:
  - Account / Partition / GPU: `project_2010549` / `gpumedium` / `1x gres/gpu:gh200` (`--cpus-per-task=24`, default `DefMemPerGPU=217086`)
  - TTS & Audit: `qwen3_faster_clone`, `CHUNK_SIZE=850`, `MIN_CHUNK_SIZE=200`, `AUDIT_CHUNKS=1`, `--sanitize-prechapter-note-blocks` enabled, `FORCE=1`
  - Moving-line video default: `GENERATE_VIDEO=1`, `VIDEO_RENDER_MODE=submit_cpu`, `VIDEO_SUBMIT_CLUSTER=roihu`, `VIDEO_SUBMIT_RESOURCE_MODE=cpu`, `VIDEO_SUBMIT_ACCOUNT=project_2010549` (`--show-active-line --active-line-timing asr --active-line-asr-model small.en`, reusing `chunk_audit/asr_cache` via `run_qwen_audiobook_video.sh`)

| # | Stem | Downloaded (Local) | Words | Dry-Run Chunks | 1-GPU BU (`10.91/1k`) | 2-GPU Ref BU (`11.86/1k`) | CPU Video BU (`0.25/1k`) | Est. 1-GPU Time | Nice | Slurm Job ID | Observed Queue / Node |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | `inSorcerysShadow` | `2026-12-16 00:38` | 84,946 | 655 | 927 | 1,007 | 21 | 4.63h | 0 | `4035281` | `RUNNING` (`rg1105`) |
| 2 | `hungerHamsun` | `2026-12-16 00:47` | 66,686 | 520 | 728 | 791 | 17 | 3.64h | 100 | `4035282` | `RUNNING` (`rg1126`) |
| 3 | `weZamyatin` | `2026-12-16 00:47` | 63,823 | 528 | 696 | 757 | 16 | 3.48h | 100 | `4035283` | `RUNNING` (`rg1128`) |
| 4 | `mamaLola` | `2026-12-16 00:42` | 148,696 | 1,314 | 1,622 | 1,764 | 37 | 8.11h | 100 | `4035284` | `RUNNING` (`rg1138`) |
| 5 | `divineHorsemen` | `2026-12-16 01:28` | 83,313 | 762 | 909 | 988 | 21 | 4.54h | 100 | `4035286` | `RUNNING` (`rg1138`) |
| 6 | `boilingEnergy` | `2026-12-16 00:41` | 106,896 | 924 | 1,166 | 1,268 | 27 | 5.83h | 100 | `4035293` | `RUNNING` (`rg2126`) |
| 7 | `serpentAndTheRainbow` | `2026-12-16 00:39` | 100,632 | 892 | 1,098 | 1,193 | 25 | 5.49h | 100 | `4035295` | `RUNNING` (`rg2126`) |
| 8 | `manWhoSolvedTheMarket` | `2026-12-16 00:33` | 94,766 | 915 | 1,034 | 1,124 | 24 | 5.17h | 100 | `4035296` | `RUNNING` (`rg2126`) |
| 9 | `alchemyOfFinance` | `2026-12-16 00:32` | 106,860 | 916 | 1,166 | 1,267 | 27 | 5.83h | 100 | `4035298` | `RUNNING` (`rg2126`) |
| 10 | `blindsight` | `2026-12-16 00:30` | 95,143 | 808 | 1,038 | 1,128 | 24 | 5.19h | 100 | `4035299` | `RUNNING` (`rg2132`) |
| 11 | `shamanism` | `2026-12-15 16:09` | 23,147 | 191 | 253 | 275 | 6 | 1.26h | 200 | `4035300` | `PENDING (Priority)` |
| 12 | `espPsychokinesis` | `2026-12-15 16:09` | 22,932 | 215 | 250 | 272 | 6 | 1.25h | 200 | `4035303` | `PENDING (Priority)` |
| 13 | `dreamsAndAstralTravel` | `2026-12-15 16:08` | 25,183 | 213 | 275 | 299 | 6 | 1.37h | 200 | `4035304` | `PENDING (Priority)` |
| **Total** | **13 books** | **Dec 15–16, 2026** | **1,023,023** | **8,853** | **11,162** | **12,133** | **257** | — | — | **13 jobs** | **10 RUNNING + 3 PENDING** |

## 4. `project_2010549` Billing Unit Balance (`csc-projects -p project_2010549`)

- **GPU BU**: `369,292` budget / `355,791` used / **`13,501` remaining** -> estimated **`~2,339 GPU BU` remaining** after this 1-GPU batch (~`11,162 GPU BU`, with `2,339` headroom for retries/audit).
- **CPU BU**: `360,708` budget / `7,676` used / **`353,032` remaining** -> estimated **`~352,775 CPU BU` remaining** after active-line video renders (~`257 CPU BU`).
- **Storage BU**: `33,000` budget / `4,123` used / **`28,877` remaining**.

## 5. Runtime Startup Verification

- All `10` running jobs bootstrapped Python `3.11.15` + PyTorch `2.9.1+cu128` + `audiobook-video` and created `chunks/` directories on `/scratch/project_2010549/ruwododa/textToAudioTTS-roihu/generated/audiobooks-*-full_20261216_v1/`.
- Priority #1 `inSorcerysShadow` (`4035281`) live worker log confirmed voice-clone prompt creation, CUDA graph capture for predictor + talker decode, and active WAV output (`chunk_0000_e3d0985e.wav`, `2,069,804` bytes, `43.12s`, `RTF: 0.88x`, advancing onto `[2/669]`; live manifest reports `669` chunks with `total_words=84946`, `max_chunk_size=850`).
