# Workspace Index

This file is the non-destructive sort for the repository.

## What Sorting Means

Sorting here means **grouping by role** so you can answer these questions quickly:

- Is this a runnable script?
- Is this source input text?
- Is this generated output?
- Is this a mixed folder with both scripts and content?

I did **not** move the large project folders yet because many scripts use hard-coded paths. The safe first step is:

1. label folders by role
2. hide generated clutter in the VS Code explorer
3. put all new demo material into dedicated `demo_inputs/` and `demo_outputs/` folders

## Root Scripts

These are the main runnable code files at the repo root:

- `audioChunkedKukuro.py`: Kokoro TTS generation
- `tts_download_production.py`: web TTS download flow using text-to-speech.online
- `make_reading_video.py`: phrase-card video builder
- `make_autoscroll_video.py`: full-page autoscroll video builder
- `textChunkingAdapter.py`: chunking for large web TTS jobs
- `webTTS_integration.py`: web TTS orchestration layer
- `parallel_tts_v2.py`: parallel web TTS automation
- `voice_parameter_tester.py`: Kokoro voice comparison
- `extract.py`, `fix_unicode.py`, `join_hyphenated_words.py`, `join_audio_batches.py`, `pattern.py`, `run.py`: helpers/utilities
- `check_mps.py`, `check_mps_ops.py`: diagnostics
- `test_chunking_adapter.py`, `test_kukoro_gen.py`, `test_sample_chunking.py`, `test_working_download.py`: test/demo scripts

## Input-Heavy Folders

These mostly contain source text or project-specific book/article material:

- `PrometheusAtlas/`
- `amnesia/`
- `atlantis/`
- `bicameralMind/`
- `blackroots/`
- `futureMoney/`
- `futurePhilosophy/`
- `giantsUponTheEarth/`
- `messagengersOfShamanicAfrica/`
- `sirius/`
- `spiritWorldOfAfrica/`
- `templesOfAfricanGods/`
- `zimbabwesCultrualHeritage/`
- `zodiac/`
- `yorubaTraditionalHealers/`
- `southernRhodesiaMemories/`
- `IzangomaHealingAfrica/`
- `christianityAndTraditioanReligion/`

## Output-Heavy Folders

These are mostly generated artifacts and test renders. They are hidden in the VS Code explorer now:

- `audio_tests/`
- `voice_tests/`
- `voices/`
- `debug_download/`
- `kukuro_all_voices/`
- `test_output_edge/`
- `test_output_edge_timed/`
- `test_output_kukuro/`
- `test_output_kukuro_timed/`
- `test_output_neutts/`
- any nested `*_output/`
- any nested `*_timed/`

## Mixed Folders

These contain both code and content, so they are not pure input or pure output:

- `credoMutwa/`: source text, subprojects, and multiple automation experiments
- `chatterbox-audio/`: scripts plus voice/config content
- `reference_audio/`: reference assets used during generation
- `test_gen_input_output/`: demo/test material including generated output

## Loose Root Inputs

These are source or test inputs sitting loose at the repo root:

- `jordan1.txt`
- `sirius1.txt`
- `test_input.txt`
- `test_20sec_sample.txt`

## Current Working Convention

From this point on:

- put new demo source text in `demo_inputs/`
- put new generated demo audio/video in `demo_outputs/`
- keep reusable generators at the repo root unless we do a full path-safe refactor later

## Future Physical Reorg

The safe next structural pass would be:

1. move test/demo scripts into `scripts/tests/`
2. move diagnostics into `scripts/diagnostics/`
3. move helper utilities into `scripts/utils/`
4. keep project content folders where they are until hard-coded paths are cleaned up

That is the point where the workspace becomes physically sorted instead of just labeled and explorer-filtered.