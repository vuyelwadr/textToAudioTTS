# Roihu Audiobook + Moving-Line Video Batch (`2026-12-16`) — Complete Status (`R1–R13`)

- **CSC Account / Project (`R3`, `R13`)**: `project_2010549` (`"mastersThesis"`) on CSC **Roihu** (`roihu`, user `ruwododa`, repo `/scratch/project_2010549/ruwododa/textToAudioTTS-roihu`) — `project_2021452` (`"gr2a"`) untouched (`4.0K`).
- **Live Snapshot Timestamp**: `2026-12-16 14:12:01 EET` (`12:12 UTC`).
- **Google Drive Roots**:
  - `Drive/Books/`: `1hwBGIjlCFDitWVfP23-jkRyyPDeMGkRK`
  - `Drive/Junk/roihu_old_audio_video_20261216`: `11Dnm0qxRJBQMCPJjjnlBpwt2wKdQz921` (`Drive/Junk` parent `1Cg5VO1gdaC3jWKsLhpgzXWz-MfZwGxb1`)

---

## 1. Completed & Verified in Google Drive `Books/` + Live ETAs (`R7`, `R10`, `R13`)

### 1.1 Published & Verified in Drive `Books/` (`5 / 14` Complete, `/scratch` Pruned)

Verified directly against the Google Drive API (`DriveClient.find_file_in_folder`) and verified on Roihu (`find ... -name '*.wav' -o -name '*.mp4'` -> **`media_files=0`**; `5.3M–15M` JSON/ASR metadata retained):

| # | Book / Stem | Drive `Books/` Folder ID | MP4 Video (Bytes / Drive ID) | Audio-Only WAV (Bytes / Drive ID) | Cleaned TXT (Bytes / Drive ID) | Source Book (Bytes / Drive ID) | Roihu `/scratch` (`media_files`) |
|---:|---|---|---|---|---|---|---|
| 11 | `shamanism` — *Shamanism (Place & Guiley)* | `1HKkQTak1QgYgh_2kMiP5isixUEAVmy3c` | `2,614,728,816` / `1DN2q1kKXzf4FvbNyNguXnOt52JA2qFF9` | `384,723,932` / `10dJAclxesV3wTegv1snxdwaHpA3PXHNi` | `133,460` / `1r0WL1-256MZdMNHEwr5tkLIFA7RBLdSe` | `2,827,241` / `1UWilwdMdBJ8xC60SXkjQEElM0VfoKeZa` (`.pdf`) | `5.3M` (`0` media) |
| 12 | `espPsychokinesis` — *ESP, Psychokinesis, and Psychics (Austin & Guiley)* | `1l1lYJePTfnu8wDk1KMbC0eVcAikquRPE` | `2,935,822,446` / `1DUH9GiXXta-q4zbIxxXZtc6NRRb7n6gK` | `437,197,524` / `1h40SPB9UZA-zAFMoeIKKImQh51py9xXl` | `144,736` / `15VJCqm7HU_jTOpgn0yuygHAhN4NA57X2` | `2,341,610` / `1KlezOCTSCJI2yxB_7XJIr5gC30F-ELT1` (`.pdf`) | `5.8M` (`0` media) |
| 13 | `dreamsAndAstralTravel` — *Dreams and Astral Travel (Rosemary Ellen Guiley)* | `1A_1oI2bXUUpq0sAB0Tx5eh7E1j42WhtJ` | `3,040,576,929` / `1xus1sgkzaTmitdj2A_3sQF2wVTKdstlZ` | `444,462,816` / `1QAD7lX3_Ldp9gQ-vo4kJWfdVvpVO_sDW` | `151,213` / `1nAIiL4s_-e3KAk4NwNdJcszSPE05HSeu` | `3,751,791` / `1ZGvYIMvjjDjRuYdxYDp019eAPqGXsm3e` (`.pdf`) | `6.0M` (`0` media) |
| 2 | `hungerHamsun` — *Hunger (Knut Hamsun)* | `1noJgwbH0OEAEo8Xpu6sGLOankLe_hurU` | `3,420,023,402` / `1gtWVDOJMRaSc9t7Fg6Bs4mzHllhQDiLV` | `1,036,752,152` / `1cNffJwm6j7TE8JqRr-kl4vEx-6Y2NxBZ` | `354,232` / `1yHH26iydnOuj-bANAZdEfH9mFUebcGV0` | `214,048` / `1TQvzEaGtqLM0beMgiKCqt_0USK39Bl9b` (`.epub`) | `15M` (`0` media) |
| 3 | `weZamyatin` — *We (Yevgeny Zamyatin)* | `1GC_TMv_pdi6fapbzdrpGB40nAUIgk4ut` | `7,241,601,392` / `1JgCVSKeBrCyEWv4H5WYApKyzvs8a69_K` | `1,064,866,690` / `1Pv_PWXz2wPbH-w_KTi8irPPycHtBrUpR` | `359,912` / `14iI5A64af6zBJrjVO1Vp1Rk15wAkV8y9` | `274,891` / `15G0I4j-t6lmq11Qo4XgqA4jaAgqsgDUJ` (`.epub`) | `15M` (`0` media) |

Receipts ledger: [drive_books_receipts.json](drive_books_receipts.json).

### 1.2 In-Progress CPU Video Renders & GPU Synthesis ETAs (`9 / 14` Active as of `14:12 EET`)

Every remaining book (`8` batch books + Michael Talbot's *Mysticism and the New Physics*) is monitored continuously by `scripts/publish_audiobooks_to_drive.py --watch --prune-scratch` (`task-1260`), which automatically streams all 4 assets to `Drive/Books/` and prunes `/scratch` media as soon as each job completes:

| Scope | Job ID | Node / Partition | State at `14:12 EET` | Observed Progress / Speed | Render Done ETA | Drive `Books/` Published ETA | Current `/scratch` Size |
|---|---|---|---|---|---|---|---|
| `alchemyOfFinance` | CPU `4052803` | `rc5142` (`small`) | `RUNNING` `37m58s` | `time=08:11:02 / 10:52:13` @ `16x` | **~14:22 EET** (`~10m`) | **~14:25 EET** | `11G` |
| `blindsight` | CPU `4052319` | `rc4119` (`small`) | `RUNNING` `47m25s` | `time=07:16:55 / 09:32:24` @ `11x` | **~14:24 EET** (`~12m`) | **~14:27 EET** | `9.4G` |
| `boilingEnergy` | CPU `4052165` | `rc5141` (`small`) | `RUNNING` `51m43s` | `time=07:48:06 / 10:16:19` @ `10.5x` | **~14:26 EET** (`~14m`) | **~14:29 EET** | `17G` |
| `serpentAndTheRainbow` | CPU `4052188` | `rc6137` (`small`) | `RUNNING` `50m32s` | `time=07:27:08 / 09:48:46` @ `10.3x` | **~14:26 EET** (`~14m`) | **~14:29 EET** | `16G` |
| `mamaLola` | CPU `4052448` | `rc4106` (`small`) | `RUNNING` `45m20s` | `time=08:50:59 / 14:12:21` @ `14.7x` | **~14:34 EET** (`~22m`) | **~14:38 EET** | `14G` |
| `manWhoSolvedTheMarket` | CPU `4052204` | `rc4118` (`small`) | `RUNNING` `50m32s` | `time=04:26:51 / 09:56:57` @ `8.47x` | **~14:51 EET** (`~39m`) | **~14:54 EET** | `13G` |
| `inSorcerysShadow` | CPU `4052718` | `rc4134` (`small`) | `RUNNING` `41m09s` | `make_autoscroll_video.py` active (`08:04:03` audio) | **~14:48–14:58 EET** | **~14:52–15:02 EET** | `4.0G` |
| `divineHorsemen` (`v2`) | CPU `4054916` | `small` | `PENDING (Priority)` | Submitted by `4054736` (`0` blocking, `08:09:34` audio) | **~15:00–15:20 EET** | **~15:05–15:25 EET** | `2.7G` |
| `mysticismAndNewPhysics` (Talbot 1st book, `healed_20261216_v1`) | GPU `4051801` | `rg2130` (`gpumedium`) | `RUNNING` `49m26s` | `204 / 547` chunk WAVs (~`4.13`/min sustained) | GPU **~15:35 EET**, CPU **~16:05 EET** | **~16:10 EET** (+ trashes obsolete `_cleaned.mp4`) | `367M` |
| Other jobs on account | — | — | **0 unrelated** | `sacct` since Dec 1 shows 0 non-audiobook jobs active/queued | `n/a` | `n/a` | `—` |

---

## 2. Resource Capacity: Used & Remaining (`R13`)

Verified from `csc-projects -p project_2010549` and `csc-workspaces` at `2026-12-16 14:12:01 EET`:

| Resource | Budget / Quota | Used | Remaining | Notes |
|---|---:|---:|---:|---|
| **GPU BU** | `369,292` | `364,801` | **`4,491`** | Sufficient to finish `talbot_healed` (`4051801`, ~`8` GPU BU/hr node -> ~`15–20 GPU BU` remaining) |
| **CPU BU** | `360,708` | `7,793` | **`352,915`** | Minimal cost for all active `small` renders |
| **Storage BU** | `33,000` | `4,134` | **`28,866`** |  |
| `/scratch/project_2010549` | `250G` / `500K` files | `196G` / `200K` files | **`54G` / `300K` files** | ~`82 GB` additional media will be pruned automatically as the 8 running/queued CPU renders finish & publish |
| `/projappl/project_2010549` | `15G` / `150K` files | `2.9G` / `47K` files | **`12.1G` / `103K` files** | Shared Python/venv stack |
| `/users/ruwododa` | `15G` / `150K` files | `1.7G` / `32K` files | **`13.3G` / `118K` files** | Home directory |

---

## 3. What CSC Sees vs Cannot See (`R8`) & Workflow vs Actual State (`R9`)

- **What CSC staff / accounting CAN see (`R8`)**:
  - Slurm accounting (`sacct` / `squeue`) on `project_2010549`: job IDs, job names, node allocations, runtimes, exit codes, and `GPU BU` / `CPU BU` / `Storage BU` consumption.
  - Files currently stored on CSC filesystems (`/scratch/project_2010549`, `/projappl/project_2010549`, `/users/ruwododa`), including job scripts, stdout logs, text manifests, JSON audit metadata, and any `.mp4`/`.wav` artifacts currently on `/scratch` prior to pruning.
- **What CSC CANNOT see (`R8`)**:
  - Files already uploaded to Google Drive (`Books/` or `Junk/`) whose Roihu `.mp4`, combined `.wav`, and `chunks/*.wav` have been deleted from `/scratch`.
  - Files residing solely on your local Mac (`~/Downloads`, local workspace).
- **Workflow vs What Actually Happened (`R9`, `R10`)**:
  - **Intended & now-enforced workflow**: GPU job synthesizes + audits chunks (`audit_version >= 2`, `blocking_issue_count == 0`), submits CPU MP4 render, and `scripts/publish_audiobooks_to_drive.py --watch --prune-scratch` verifies clean audit + fresh MP4/timing/WAV mtimes, streams 4 deliverables (`.mp4`, audio-only `.wav`, source `.pdf`/`.epub`/`.mobi`, cleaned `.txt`) into `Drive/Books/<Title>/`, byte-verifies every uploaded file, and deletes `.mp4`, combined `.wav`, `chunks/*.wav`, and `original_failed_chunks/*/*.wav` on `/scratch`.
  - **What actually happened initially vs now**: The initial Slurm submission (`4035281..4035304`) did **not** auto-publish to Drive or auto-heal garble/30s ASR dropouts, leaving completed files on `/scratch` and 4 failed GPU jobs (`inSorcerysShadow`, `mamaLola`, `divineHorsemen`, `alchemyOfFinance`). After upgrading the pipeline + launching `publish_audiobooks_to_drive.py --watch --prune-scratch` (`task-1260`), **5 books** are now Drive-verified and pruned down to `5.3M–15M` JSON metadata (`media_files=0`), while the remaining **9 active books** stay on `/scratch` strictly until their renders complete and Drive uploads byte-verify.

---

## 4. Old Media Archival to `Drive/Junk` & Roihu Cleanup (`R5`)

- Google Drive destination: `Drive/Junk/roihu_old_audio_video_20261216` (`11Dnm0qxRJBQMCPJjjnlBpwt2wKdQz921`, parent `1Cg5VO1gdaC3jWKsLhpgzXWz-MfZwGxb1`).
- Archival receipt ledger: [drive_junk_receipts.json](drive_junk_receipts.json) (`16` files, `6,028,234,999` bytes total, byte-size + MD5 verified before deleting Roihu originals):
  `hindu-render` (`15` `.mp4` files), `thoughtForms_soulArchitect.wav` (`322,131,810` B), and `hindu-csc` — all Roihu originals deleted cleanly.

---

## 5. `~/Downloads` Books, Estimates, Settings, & Queue Priority (`R1`, `R2`, `R3`, `R4`, `R6`)

- **Downloads matched (`R1`)**: **`13`** (`10` from `2026-12-16` including Priority #1 *In Sorcery's Shadow* and the clean replacement `Divine Horsemen The Living Gods of Haiti (Maya Deren).pdf` at `Dec 16 01:28`, replacing the corrupted earlier duplicate; `3` from `2026-12-15`).
- **Remaining unqueued (`R4`)**: **`0`** (`13 / 13` queued).
- **Generation settings & parallelism (`R3`, `R6`)**: `project_2010549` / `gpumedium` / `1x gh200` / `CHUNK_SIZE=850` / `MIN_CHUNK_SIZE=200` / `AUDIT_CHUNKS=1` / `--sanitize-prechapter-note-blocks` / `GENERATE_VIDEO=1` / `VIDEO_RENDER_MODE=submit_cpu` (moving-line active-line default `--show-active-line --active-line-timing asr --active-line-asr-model small.en`). Peak initial parallelism: `10` concurrent GPU synthesis jobs (`#1` `--nice=0`, `#2–#10` `--nice=100`, `#11–#13` `--nice=200`), followed by up to `9` concurrent CPU video jobs + `2` GPU repair/synthesis jobs.

| # | Stem | Downloaded (Local) | Words | Est. Chunks | Est. 1-GPU BU | Est. CPU BU | Initial GPU Job | Final Audit v2 / Heal Result | CPU Video Job |
|---:|---|---|---:|---:|---:|---:|---|---|---|
| 1 | `inSorcerysShadow` | `2026-12-16 00:38` | 84,946 | 655 | 927 | 21 | `4035281` | `4051796`/`4052710` (6 chunks healed `#215` att 3/4 + ASR gaps recovered) | `4052718` (`RUNNING`) |
| 2 | `hungerHamsun` | `2026-12-16 00:47` | 66,686 | 520 | 728 | 17 | `4035282` | `4051797`/`4052710` (`#75` healed att 1/4 + ASR gaps) | `4051885` (`COMPLETED` + Drive) |
| 3 | `weZamyatin` | `2026-12-16 00:47` | 63,823 | 528 | 696 | 16 | `4035283` | `4052023`/`4052710` (ASR gaps recovered, `0` blocking) | `4052121` (`COMPLETED` + Drive) |
| 4 | `mamaLola` | `2026-12-16 00:42` | 148,696 | 1,314 | 1,622 | 37 | `4035284` | `4051798`/`4052710` (`#210, #781` healed att 2/4 + ASR gaps) | `4052448` (`RUNNING`) |
| 5 | `divineHorsemen` | `2026-12-16 01:27` | 83,313 | 762 | 909 | 21 | `4035286` | `4054736` (`strip_ocr_diagram_blocks` + seed `756/761` -> `0` blocking) | `4054916` (`PENDING`) |
| 6 | `boilingEnergy` | `2026-12-16 00:40` | 106,896 | 924 | 1,166 | 27 | `4035293` | `4052023`/`4052710` (ASR gaps recovered, `0` blocking) | `4052165` (`RUNNING`) |
| 7 | `serpentAndTheRainbow` | `2026-12-16 00:39` | 100,632 | 892 | 1,098 | 25 | `4035295` | `4052023`/`4052710` (ASR gaps recovered, `0` blocking) | `4052188` (`RUNNING`) |
| 8 | `manWhoSolvedTheMarket` | `2026-12-16 00:33` | 94,766 | 915 | 1,034 | 24 | `4035296` | `4052023`/`4052710` (ASR gaps recovered, `0` blocking) | `4052204` (`RUNNING`) |
| 9 | `alchemyOfFinance` | `2026-12-16 00:32` | 106,860 | 916 | 1,166 | 27 | `4035298` | `4051800` (OCR fixes + `#533, #816` healed att 2/4) | `4052803` (`RUNNING`) |
| 10 | `blindsight` | `2026-12-16 00:30` | 95,143 | 808 | 1,038 | 24 | `4035299` | `4052023`/`4052710` (`#261` healed att 1/4 + ASR gaps) | `4052319` (`RUNNING`) |
| 11 | `shamanism` | `2026-12-15 16:08` | 23,147 | 191 | 253 | 6 | `4035300` | `4052023`/`4052710` (ASR gaps recovered, `0` blocking) | `4052328` (`COMPLETED` + Drive) |
| 12 | `espPsychokinesis` | `2026-12-15 16:08` | 22,932 | 215 | 250 | 6 | `4035303` | `4052023`/`4052710` (ASR gaps recovered, `0` blocking) | `4052378` (`COMPLETED` + Drive) |
| 13 | `dreamsAndAstralTravel` | `2026-12-15 16:08` | 25,183 | 213 | 275 | 6 | `4035304` | `4052023`/`4052710` (ASR gaps recovered, `0` blocking) | `4052400` (`COMPLETED` + Drive) |
| **Total** | **13 batch books** | **Dec 15–16** | **1,023,023** | **8,853** | **11,162** | **257** | **13 jobs** | **13 / 13 audit v2 clean (`blocking_issue_count == 0`)** | **5 Done / 7 Run / 1 Q** |

---

## 6. Garble Auto-Heal, ASR Gap Recovery, & Michael Talbot Rebuild (`R11`)

- **Garbled-audio & scroll-stall protection**:
  - `scripts/chunk_alignment_audit.py` (`audit_version: 2`) flags internal ASR garble/silence gaps `>= 3.2s`, unmatched spans `>= 18` words, decoder-ceiling takes `>= 158s`, and `< 65%` word coverage as blocking failures.
  - `scripts/build_chunked_audiobook.py` automatically re-synthesizes only blocking chunk indices up to `4` attempts using varied temperatures `(0.80, 0.72, 0.65, 0.95)` before passing.
  - `scripts/asr_gap_recovery.py` + `scripts/make_autoscroll_video.py` recover Whisper `small.en` 30s-window dropout timing holes and monotonic word timestamps so auto-scroll never stalls across silent/garbled windows.
  - Universal `strip_ocr_diagram_blocks()` (`tasks/downloads_books_20261216/text_extract_helpers.py`) stripped the scattered "African Tribal Origins" map OCR labels on p. 81 of *Divine Horsemen*, followed by `scripts/seed_verified_chunks.py` linking `756/761` verified chunks into `full_20261216_v2` (`4054736` completed in `2m58s`, `0` blocking).
- **Michael Talbot 1st book (*Mysticism and the New Physics*)**:
  - Scrubbed `66` running-head interruptions and rejoined `204` split paragraphs (`57,423` clean words, `547` chunks) via `clean_talbot.py`.
  - GPU rebuild job `4051801` (`talbot_healed`, `healed_20261216_v1`) running cleanly on `rg2130` (`204/547` chunk WAVs at `49m26s`), configured in `task-1260` to auto-audit, auto-upload video + WAV + PDF + `.txt` to `Drive/Books/Mysticism and the New Physics (Michael Talbot)` (`12EVQ2v0sJcwU3smjYhDmFCVa25qH4nRN`), trash the obsolete `_cleaned.mp4`, and prune `/scratch`.

---

## 7. Pipeline Commits & Secret Audit (`R12`)

- **Pushed pipeline commits on `origin/main`**:
  - `8934ba8e` — `Automate Drive publishing, ASR 30s gap recovery, garble auto-heal, and Talbot/2026-12-16 repairs`
  - `b299a6d8` — `Fix unexported env lookup in publish_manifest and make reaudit idempotent`
  - Plus final hardening commit (`_already_verified` pruned-state tracking, `--run-label-override`, `_prune_remote_media` `qwen3_faster_clone/chunks/*.wav` cleanup, `strip_ocr_diagram_blocks()`, `seed_verified_chunks.py`, `repair_jobs.json`, `drive_books_receipts.json`, `STATUS.md`, and `pytest` suite `24 passed`).
- **Secret audit**: Full `git diff --cached` and history scanned (`ZERO_SECRET_MATCHES`, no `.env`, API tokens, keys, or OAuth files staged).
