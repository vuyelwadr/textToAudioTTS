# Roihu Audiobook + Moving-Line Video Batch (`2026-12-16`) — Complete Final Report (`R1–R13`)

- **CSC Account / Project (`R3`, `R13`)**: `project_2010549` (`"mastersThesis"`) ONLY on CSC **Roihu** (`roihu`, user `ruwododa`, repo `/scratch/project_2010549/ruwododa/textToAudioTTS-roihu`) — `project_2021452` (`"gr2a"`) untouched (`4.0K`).
- **Final Verification Timestamp**: `2026-12-16 16:46:58 EET` (`14:46:58 UTC`).
- **Batch Status**: **14 / 14 COMPLETE, Audited Clean (`blocking_issue_count == 0`), Rendered (`0:0`), Byte-Verified in Google Drive `Books/`, and Pruned on `/scratch` (`media_files=0`, `0` jobs in `squeue`)**.
- **Google Drive Roots**:
  - `Drive/Books/`: `1hwBGIjlCFDitWVfP23-jkRyyPDeMGkRK` (`56 / 56` files verified `OK=True`; `87,495,741,829` B / `87.50 GB` MP4s + `18,373,595,956` B / `18.37 GB` WAVs + `14` `.txt` + `14` source files)
  - `Drive/Junk/roihu_old_audio_video_20261216`: `11Dnm0qxRJBQMCPJjjnlBpwt2wKdQz921` (`Drive/Junk` parent `1Cg5VO1gdaC3jWKsLhpgzXWz-MfZwGxb1`)

---

## 1. All `14 / 14` Completed & Verified in Google Drive `Books/` + Pruned on Roihu (`R7`, `R9`, `R10`)

Verified directly against Google Drive API (`DriveClient.find_file_in_folder` returning `OK=True` across all `56/56` files matching IDs & byte sizes) and verified on Roihu (`find ... \( -name '*.wav' -o -name '*.mp4' \)` -> **`media_files=0`** across all 14 directories; `5.3M–35M` JSON/ASR metadata retained). Daemon `publish_audiobooks_to_drive.py --watch --prune-scratch` completed with `[summary] total=14 verified=14 newly_published=1 pending=0` (exit `0`).

| Scope | Drive `Books/` Folder ID | MP4 Video (Bytes / Drive ID) | Audio-Only WAV (Bytes / Drive ID) | Cleaned TXT (Bytes / Drive ID) | Source Book (Bytes / Drive ID) | Roihu `/scratch` (`media_files=0`) |
|---|---|---|---|---|---|---|
| `inSorcerysShadow` | `1N9PoCa5KqQKNeMwOl1NF1V6orZeioSim` | `4,752,436,902` / `1PECnq56UX_34XKwTqZu_sScM4eP8oKeE` | `1,406,450,098` / `1JQmqhQzlXznqfF0OFaKnTCGoUTFupria` | `482,491` / `13nivXPOnwTXwh_kjUbqybnIlyRcFJePa` | `13,245,224` / `1xnYOYHYQXJflYt1SInqa2IFJSR8K1AcL` (`.pdf`) | `19M` |
| `hungerHamsun` | `1noJgwbH0OEAEo8Xpu6sGLOankLe_hurU` | `3,420,023,402` / `1gtWVDOJMRaSc9t7Fg6Bs4mzHllhQDiLV` | `1,036,752,152` / `1cNffJwm6j7TE8JqRr-kl4vEx-6Y2NxBZ` | `354,232` / `1yHH26iydnOuj-bANAZdEfH9mFUebcGV0` | `214,048` / `1TQvzEaGtqLM0beMgiKCqt_0USK39Bl9b` (`.epub`) | `15M` |
| `weZamyatin` | `1GC_TMv_pdi6fapbzdrpGB40nAUIgk4ut` | `7,241,601,392` / `1JgCVSKeBrCyEWv4H5WYApKyzvs8a69_K` | `1,064,866,690` / `1Pv_PWXz2wPbH-w_KTi8irPPycHtBrUpR` | `359,912` / `14iI5A64af6zBJrjVO1Vp1Rk15wAkV8y9` | `274,891` / `15G0I4j-t6lmq11Qo4XgqA4jaAgqsgDUJ` (`.epub`) | `15M` |
| `mamaLola` | `1Fd3-taQ22CDKTquywQKVQViVyGZJFkOu` | `8,291,437,894` / `1IZhYUR5FK2I3w237J_1jta83_b6WU4Ld` | `2,454,772,126` / `1b78MUtQ3Oc72MrkZ022U14lYsPANV24l` | `838,297` / `1-JlMTRcVwutD4mkFfWKeRM5qQSX4fzSw` | `20,047,458` / `1xY50G8cDUjFjPtN3b4ihfRV6BT2d3oMy` (`.pdf`) | `35M` |
| `divineHorsemen` (`v2`) | `1Z8peQFIAobt1XFPL9HPEQD7rzvvsE6gA` | `4,823,294,141` / `1yfjfvAOrWpwgGf7hkNJ_m3QZ64xhw1JZ` | `1,411,854,910` / `1hgBEStKFI3QLlHhCIBuodL_d48ohEspu` | `492,896` / `1dSOqQegR593fAFGYifqJtY-v0pU48WgX` | `14,475,478` / `1EDLK17FPxwHnabWJuEwNrEk__2iG2CYd` (`.pdf`) | `21M` |
| `boilingEnergy` | `1i9Ae9UxzmxfaONE8U9F2LauqObMiC69u` | `12,006,330,096` / `1u_z3CfeGuknA9ffX-_icGPPT0QwxewsK` | `1,775,005,656` / `13Gte2SEhdOJhSwEXQIJ_DAiOws50oKdZ` | `605,603` / `1OHWLWBJxVLxWz6R2sowCdnYhlLgOiw8w` | `47,295,793` / `1GK5crLgf4WNrPsYUZirZMtSFV98jjQlL` (`.pdf`) | `25M` |
| `serpentAndTheRainbow` | `1aNdU_HgPVwUelTSwQ9ee9l5agefVGTlx` | `11,561,586,692` / `1ms1eYf9alqXmcipqkryL-nE9HIJ5JJ81` | `1,695,686,600` / `1A9HLkZ896pBYjjjM8ahJuK1bwrIdBz40` | `590,297` / `1Rw-RCTzGmLxj9jpi5QmZG9ANQW6HcUJ4` | `2,015,695` / `1frERUMt9EPvNbC4MvL84I098zS-yuu5h` (`.epub`) | `24M` |
| `manWhoSolvedTheMarket` | `1FYsheWp57WIVfLYfegTRcf8YoEyNWLOE` | `11,628,635,921` / `1vCCUKmuAmgfB5-YdpCmyLQheBwiVmpCH` | `1,719,252,670` / `16o9_u7sSNNVbQ141LD8FnIHgrDfsvl23` | `597,770` / `1xk7PV2S1UXpqHEJf0KREjovxVslmmeJx` | `7,678,396` / `1h9eqv1-Mfhaj8I97Dowvi0RMVTuIP7qa` (`.epub`) | `24M` |
| `alchemyOfFinance` | `1H1082uNlquBlpdEQKsuTu8hROctHdBQT` | `6,495,207,603` / `184bgAb2TZ_fgX2Prk4RxEBcrFxsO7UN6` | `1,878,420,704` / `1kPR0X5SbGN1eyLGqdOTkkebrZO0xlCAa` | `641,602` / `1tbnORZjG3xzYCszHPY__Cu8qcy9Rj7IM` | `17,203,160` / `1wGflUhZciwmjiWFJjx1uhtjHXJpHcwzP` (`.pdf`) | `26M` |
| `blindsight` | `14_fFGoFgSGEzcWGOPcIbnEF3RuD6Ta9V` | `5,250,362,177` / `1Nje9SxVhbfbpTURDKBi8Fw867wXAHTWz` | `1,648,546,740` / `1jG_tljm_iy-SwW05Nw6LViK6vbdHizRv` | `564,202` / `1f06O1j_tER4BvF8_IJ6sJcQlK22HH1pl` | `463,925` / `1iuO-8naq65epiwAjCybK87oTog1nFsuS` (`.mobi`) | `23M` |
| `shamanism` | `1HKkQTak1QgYgh_2kMiP5isixUEAVmy3c` | `2,614,728,816` / `1DN2q1kKXzf4FvbNyNguXnOt52JA2qFF9` | `384,723,932` / `10dJAclxesV3wTegv1snxdwaHpA3PXHNi` | `133,460` / `1r0WL1-256MZdMNHEwr5tkLIFA7RBLdSe` | `2,827,241` / `1UWilwdMdBJ8xC60SXkjQEElM0VfoKeZa` (`.pdf`) | `5.3M` |
| `espPsychokinesis` | `1l1lYJePTfnu8wDk1KMbC0eVcAikquRPE` | `2,935,822,446` / `1DUH9GiXXta-q4zbIxxXZtc6NRRb7n6gK` | `437,197,524` / `1h40SPB9UZA-zAFMoeIKKImQh51py9xXl` | `144,736` / `15VJCqm7HU_jTOpgn0yuygHAhN4NA57X2` | `2,341,610` / `1KlezOCTSCJI2yxB_7XJIr5gC30F-ELT1` (`.pdf`) | `5.8M` |
| `dreamsAndAstralTravel` | `1A_1oI2bXUUpq0sAB0Tx5eh7E1j42WhtJ` | `3,040,576,929` / `1xus1sgkzaTmitdj2A_3sQF2wVTKdstlZ` | `444,462,816` / `1QAD7lX3_Ldp9gQ-vo4kJWfdVvpVO_sDW` | `151,213` / `1nAIiL4s_-e3KAk4NwNdJcszSPE05HSeu` | `3,751,791` / `1ZGvYIMvjjDjRuYdxYDp019eAPqGXsm3e` (`.pdf`) | `6.0M` |
| `mysticismAndNewPhysics` *(Talbot 1st, `healed_20261216_v1`)* | `12EVQ2v0sJcwU3smjYhDmFCVa25qH4nRN` | `3,433,697,418` / `1aBvBwrAyOXu88UOkOJ2sFsULry2p005a` | `1,015,603,338` / `15pYzJ-y8yYsr6eXUWDNmVcvJuKyTR4Tc` | `349,321` / `1sADUIxNELk4txg4xAdFt7OAijQ2RhWpP` | `4,683,027` / `10La7LtrxqD3Zv_Xi9xrhqKcj-ZEyqF7j` (`.pdf`) | `15M` |

- Obsolete Talbot video `mysticismAndNewPhysics_qwen3_faster_clone_active_line_cleaned.mp4` (`1MOtFKFlnIdjr9KsCQFZCUWuviArWPFyF`) moved to recoverable Drive trash upon verified publication of the healed build.
- Receipts ledger: [drive_books_receipts.json](drive_books_receipts.json).

---

## 2. Final Resource Capacity: Used & Remaining (`R13`)

Verified from `csc-projects -p project_2010549`, `csc-workspaces`, and `squeue` at `2026-12-16 16:46:58 EET`:

| Resource | Total Budget / Quota | Used | Remaining | Notes |
|---|---:|---:|---:|---|
| **GPU BU** | `369,292` | `365,058` | **`4,234`** | All GPU synthesis + audit jobs finished (`0` active) |
| **CPU BU** | `360,708` | `8,037` | **`352,671`** | All active-line `small` CPU renders finished (`0:0`) |
| **Storage BU** | `33,000` | `4,138` | **`28,862`** |  |
| `/scratch/project_2010549` | `250G` / `500K` files | `113G` / `194K` files | **`137G` / `306K` files** | Down from `199G` peak after pruning all `14/14` books |
| `/projappl/project_2010549` | `15G` / `150K` files | `2.9G` / `47K` files | **`12.1G` / `103K` files** | Shared Python/venv stack |
| `/users/ruwododa` | `15G` / `150K` files | `1.7G` / `32K` files | **`13.3G` / `118K` files** | Home directory |
| Active / queued jobs | — | **0 active** | — | `0` unrelated jobs on account (`sacct` Dec 1–16 all audiobook/video) |

---

## 3. What CSC Sees vs Cannot See (`R8`) & Workflow vs Actual Outcome (`R9`, `R10`, `R15`)

- **What CSC staff / accounting CAN see (`R8`)**:
  - Slurm accounting (`sacct` / `squeue`) on `project_2010549`: job IDs, job names, node allocations, runtimes, exit codes, and `GPU BU` / `CPU BU` / `Storage BU` usage.
  - Files currently stored on CSC filesystems (`/scratch/project_2010549`, `/projappl/project_2010549`, `/users/ruwododa`), which now consist strictly of job scripts, Slurm `.out` logs, cleaned `.txt` inputs, chunk audit/ASR JSON metadata (`5.3M–35M` per book), and shared venvs.
- **What CSC CANNOT see (`R8`)**:
  - The `87.50 GB` of rendered MP4s and `18.37 GB` of audio-only WAVs uploaded to Google Drive (`Books/`, plus the now-trashed temporary `Junk/` archival batch) whose Roihu media copies have all been deleted from `/scratch`.
  - Files residing solely on your local Mac (`~/Downloads`, local workspace).
- **Workflow vs Actual Outcome (`R9`, `R10`, `R15`)**:
  - Initially, GPU batch jobs (`4035281..4035304`) did not auto-publish or prune `/scratch`. After deploying `publish_audiobooks_to_drive.py --watch --prune-scratch` alongside chunk self-heal and ASR gap recovery, **all `14 / 14` books** completed the full automated pipeline end-to-end: clean audit (`blocking_issue_count == 0`), CPU active-line MP4 render (`0:0`), 4-file upload + byte-verification into `Drive/Books/<Title>/`, and `/scratch` media pruning (`media_files=0` everywhere, `squeue` empty).
  - Post-upload cleanup (`_prune_remote_media` called only by `_publish_one_book` after all 4 Drive assets verify `size > 0`) now also deletes any `autoscroll_video_*` temp directories on Roihu and is covered by `test_publish_one_book_gates_prune_on_all_four_verified_uploads` (no pruning on upload failure or zero-byte receipt).

---

## 4. Old Media Archival to `Drive/Junk`, Roihu Cleanup (`R5`), & Trash Disposal (`R14`)

- Temporary Google Drive archive destination: `Drive/Junk/roihu_old_audio_video_20261216` (`11Dnm0qxRJBQMCPJjjnlBpwt2wKdQz921`, parent `1Cg5VO1gdaC3jWKsLhpgzXWz-MfZwGxb1`).
- Archival receipt ledger: [drive_junk_receipts.json](drive_junk_receipts.json) (`16` files, `6,028,234,999` bytes total, byte-size + MD5 verified).
- Verified `REMOVED` on Roihu: `/scratch/project_2010549/ruwododa/hindu-render`, `/scratch/project_2010549/ruwododa/hindu-csc`, and `/scratch/project_2010549/ruwododa/textToAudioTTS-roihu/library/thoughtForms/soul_architect/thoughtForms_soulArchitect.wav`.
- **Moved to Google Drive Trash (`R14`)**: Inspected `roihu_old_audio_video_20261216` (`thoughtForms_soulArchitect.wav` + `15` `hindu-render` MP4 clips), confirmed it was superseded by the final `14/14` `Drive/Books/` deliverables, moved folder `11Dnm0qxRJBQMCPJjjnlBpwt2wKdQz921` to recoverable Drive Trash via Drive API `PATCH` (`HTTP 200`, `trashed: True`), and verified `find_file_in_folder("roihu_old_audio_video_20261216", "1Cg5VO1gdaC3jWKsLhpgzXWz-MfZwGxb1") is None`.

---

## 5. `~/Downloads` Books, Estimates, Settings, & Priority Order (`R1`, `R2`, `R3`, `R4`, `R6`)

- **Matching Downloads (`R1`)**: **`13`** (`10` from `2026-12-16` starting with *In Sorcery's Shadow* and clean Maya Deren `Divine Horsemen The Living Gods of Haiti (Maya Deren).pdf` at `Dec 16 01:28:08`; `3` from `2026-12-15`).
- **Remaining unqueued (`R4`)**: **`0`** (`13 / 13` queued and completed).
- **Queueing settings & parallelism (`R3`, `R6`)**: `project_2010549` / `gpumedium` / `1x gh200` / `CHUNK_SIZE=850` / `MIN_CHUNK_SIZE=200` / `AUDIT_CHUNKS=1` / `--sanitize-prechapter-note-blocks` / `GENERATE_VIDEO=1` / `VIDEO_RENDER_MODE=submit_cpu` (moving-line active-line default `--show-active-line --active-line-timing asr --active-line-asr-model small.en`). Peak initial parallelism: `10` concurrent GPU synthesis jobs (`#1` `--nice=0`, `#2–#10` `--nice=100`, `#11–#13` `--nice=200`); followed by up to `9` concurrent CPU video render jobs.

| # | Stem | Downloaded (Local) | Words | Est. Chunks | Est. 1-GPU BU | Est. 2-GPU BU | Est. CPU BU | Initial GPU Job | Heal / Audit Result | CPU Video Job (`COMPLETED 0:0`) |
|---:|---|---|---:|---:|---:|---:|---:|---|---|---|
| 1 | `inSorcerysShadow` | `2026-12-16 00:38:44` | 84,946 | 655 | 927 | 1,007 | 21 | `4035281` | `4051796`/`4052710` (healed 6 chunks `#215` att 3/4 + ASR gaps) | `4052718` (`02:12:16`) |
| 2 | `hungerHamsun` | `2026-12-16 00:47:51` | 66,686 | 520 | 728 | 791 | 17 | `4035282` | `4051797`/`4052710` (healed `#75` att 1/4 + ASR gaps) | `4051885` (`00:37:26`) |
| 3 | `weZamyatin` | `2026-12-16 00:47:49` | 63,823 | 528 | 696 | 757 | 16 | `4035283` | `4052023`/`4052710` (ASR gaps recovered, `0` blocking) | `4052121` (`00:31:51`) |
| 4 | `mamaLola` | `2026-12-16 00:42:54` | 148,696 | 1,314 | 1,622 | 1,764 | 37 | `4035284` | `4051798`/`4052710` (healed `#210, #781` att 2/4 + ASR gaps) | `4052448` (`01:11:34`) |
| 5 | `divineHorsemen` | `2026-12-16 01:28:08` | 83,313 | 762 | 909 | 988 | 21 | `4035286` | `4054736` (`strip_ocr_diagram_blocks` + seed `756/761`, `02:58`) | `4054916` (`00:36:34`) |
| 6 | `boilingEnergy` | `2026-12-16 00:41:32` | 106,896 | 924 | 1,166 | 1,268 | 27 | `4035293` | `4052023`/`4052710` (ASR gaps recovered, `0` blocking) | `4052165` (`01:07:31`) |
| 7 | `serpentAndTheRainbow` | `2026-12-16 00:39:52` | 100,632 | 892 | 1,098 | 1,193 | 25 | `4035295` | `4052023`/`4052710` (ASR gaps recovered, `0` blocking) | `4052188` (`01:06:08`) |
| 8 | `manWhoSolvedTheMarket` | `2026-12-16 00:33:15` | 94,766 | 915 | 1,034 | 1,124 | 24 | `4035296` | `4052023`/`4052710` (ASR gaps recovered, `0` blocking) | `4052204` (`01:16:49`) |
| 9 | `alchemyOfFinance` | `2026-12-16 00:32:46` | 106,860 | 916 | 1,166 | 1,267 | 27 | `4035298` | `4051800` (OCR fixes + `#533, #816` att 2/4, `11:22`) | `4052803` (`00:51:05`) |
| 10 | `blindsight` | `2026-12-16 00:30:48` | 95,143 | 808 | 1,038 | 1,128 | 24 | `4035299` | `4052023`/`4052710` (healed `#261` att 1/4 + ASR gaps) | `4052319` (`01:01:34`) |
| 11 | `shamanism` | `2026-12-15 16:09:06` | 23,147 | 191 | 253 | 275 | 6 | `4035300` | `4052023`/`4052710` (ASR gaps recovered, `0` blocking) | `4052328` (`00:10:47`) |
| 12 | `espPsychokinesis` | `2026-12-15 16:09:04` | 22,932 | 215 | 250 | 272 | 6 | `4035303` | `4052023`/`4052710` (ASR gaps recovered, `0` blocking) | `4052378` (`00:11:28`) |
| 13 | `dreamsAndAstralTravel` | `2026-12-15 16:08:58` | 25,183 | 213 | 275 | 299 | 6 | `4035304` | `4052023`/`4052710` (ASR gaps recovered, `0` blocking) | `4052400` (`00:16:39`) |
| **Total** | **13 batch books** | **Dec 15–16** | **1,023,023** | **8,853** | **11,162** | **12,133** | **257** | **13 jobs** | **13 / 13 audit v2 clean (`0` blocking)** | **13 / 13 `COMPLETED 0:0`** |

---

## 6. Garble Auto-Heal, ASR Gap Recovery, Diagram Scrubbing, & Michael Talbot (`R11`)

- **Garbled-audio & scroll-stall protection**:
  - `scripts/chunk_alignment_audit.py` flags internal ASR garble/silence gaps `>= 3.2s`, unmatched spans `>= 18` words, decoder-ceiling takes `>= 158s`, and `< 65%` word coverage as blocking failures.
  - `scripts/build_chunked_audiobook.py` automatically re-synthesizes only blocking chunk indices up to `4` attempts at varied temperatures `(0.80, 0.72, 0.65, 0.95)`.
  - `scripts/asr_gap_recovery.py` + `scripts/make_autoscroll_video.py` recover Whisper `small.en` 30s-window dropout timing holes and monotonic word timestamps so auto-scroll never stalls.
  - `strip_ocr_diagram_blocks()` + `scripts/seed_verified_chunks.py` removed the scattered map diagram labels on p. 81 of *Divine Horsemen* and reused `756/761` verified chunks cleanly in `4054736` (`0` blocking).
- **Michael Talbot 1st book (*Mysticism and the New Physics*) — Completed & Verified**:
  - Scrubbed `66` running-head interruptions and rejoined `204` split paragraphs (`57,423` clean words, `547` chunks) via `clean_talbot.py`.
  - GPU job `4051801` (`COMPLETED 02:50:28`, `0:0`) automatically detected **`3` blocking chunks (`24`, `58`, `206`)** on pass 1, re-synthesized them at `temperature=0.80` (attempt 1/4) and healed remaining chunk `206` at `temperature=0.72` (**attempt `2/4` succeeded — all `547/547` chunks passed**, `blocking_issue_count=0`, `trimmed_chunk_count=0`).
  - CPU render `4060908` (`COMPLETED 00:28:57`, `0:0`) created the clean active-line MP4 (`3,433,697,418` B) and timing JSON (`12.24x` realtime), and `publish_audiobooks_to_drive.py` uploaded all 4 files to `Drive/Books/Mysticism and the New Physics (Michael Talbot)` (`12EVQ2v0sJcwU3smjYhDmFCVa25qH4nRN`), trashed the obsolete `_cleaned.mp4` (`1MOtFKFlnIdjr9KsCQFZCUWuviArWPFyF`), and pruned Roihu `/scratch` to `15M` (`media_files=0`).

---

## 7. Pipeline Commits & Secret Audit (`R12`, `R15`)

- **Pipeline commits pushed on `origin/main`**:
  - `8934ba8e` — `Automate Drive publishing, ASR 30s gap recovery, garble auto-heal, and Talbot/2026-12-16 repairs` (`39` files, `+4,479` lines, `secret_hits=0`)
  - `b299a6d8` — `Fix unexported env lookup in publish_manifest and make reaudit idempotent` (`2` files, `+71` lines, `secret_hits=0`)
  - `5ec5ab4ce469d29cce67d97fe676521bcf7adbc2` — `Harden Drive pruning/verification, OCR diagram scrubbing, and verified chunk seeding` (`10` files, `+892` lines, `secret_hits=0`)
  - `d65d4ceb` — `Record verified 14/14 Drive Books publications, Talbot heal, and final CSC accounting`
  - Plus follow-up cleanup-hardening commit removing `autoscroll_video_*` during `_prune_remote_media`, verifying post-upload cleanup gating in `test_publish_audiobooks_to_drive.py`, and recording `Drive/Junk/roihu_old_audio_video_20261216` Trash disposal.
- **Test & secret verification**: `pytest` suite (`25 passed`), `COMMIT_SCAN` confirmed `0` secrets across staged/pushed commits, and unrelated pre-existing unstaged deletions in the working tree remain untouched.
