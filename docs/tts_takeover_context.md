# TTS takeover context

This document captures the approved takeover plan plus the user prompts that drove it, so the repo keeps the execution context instead of leaving it trapped in editor/session state.

## Approved execution plan

### Objectives

1. Preserve the prior Copilot/user intent in repo docs.
2. Audit the existing local plus CSC TTS coverage so expansion builds on what already exists.
3. Add substantially more high-value TTS and voice-cloning models, including explicit mode coverage where a model supports more than one generation style.
4. Use Mahti/Puhti intelligently so long-lived installs and model state do not keep overfilling scratch.
5. Get more outputs back into `experiments/tts_naturalness/generated/all_samples/` so local listening comparison is materially better than the current limited set.

### Current repo state at takeover

- `.gitignore` already includes `.venv-*/`.
- The repo already has a meaningful TTS comparison scaffold:
  - local/browser baselines
  - Hugging Face Space baselines
  - CSC heavyweight runners under `scripts/mahti/`
- `experiments/tts_naturalness/generated/all_samples/` contains 18 files, so the comparison set is still materially smaller than the user wants.
- `scripts/mahti/` already includes heavyweight integrations for:
  - Orpheus
  - Fish Speech
  - F5-TTS
  - XTTS v2
  - GPT-SoVITS
  - OpenVoice V2
  - OmniVoice
  - Qwen3-TTS
  - Faster Qwen3-TTS
  - Kyutai TTS

### Model and mode plan

The expansion will not be random. It will prioritize strong, currently relevant, practically runnable models, with explicit mode coverage where supported.

#### Existing mode gaps to make explicit

- OmniVoice: `clone`, `design`, `auto`
- Qwen3-TTS: `design`, `custom`, `clone`
- Faster Qwen3-TTS: `design`, `custom`, `clone`
- XTTS v2: explicit clone output
- GPT-SoVITS: explicit clone output
- OpenVoice V2: explicit tone-color conversion output
- Chatterbox: base path first, clone path if runtime stabilizes
- VoxCPM2 when added: `tts`, `voice_design`, `controllable_clone`, `ultimate_clone`

#### First-wave additions

1. `openbmb/VoxCPM2`
   - Explicitly requested by the user.
   - Strong because it supports normal TTS, voice design, controllable cloning, and transcript-backed high-fidelity cloning.
   - Apache-2.0 and documented as practical on modern NVIDIA GPUs.
2. `mistralai/Voxtral-4B-TTS-2603`
   - Explicitly requested by the user.
   - Strong current open-weights entrant with a clean A100-targeted inference story.
3. `Zyphra/Zonos-v0.1-transformer`
   - Important expressive/cloning model missing from the current repo.
   - Linux/NVIDIA-first, so a CSC target rather than a local Mac target.
4. `maya-research/maya1`
   - High-interest missing open-weight candidate.
5. `IndexTeam/IndexTTS-2`
   - Strong modern non-cloning comparison point.
6. `HKUSTAudio/Llasa-3B`
   - Mid-size open TTS model that should be realistic on A100.
7. `FunAudioLLM/Fun-CosyVoice3-0.5B-2512`
   - Smaller multilingual modern model.
8. `microsoft/VibeVoice-1.5B`
   - Strong interest and useful modern speech-LM-style comparison.
9. `neuphonic/neutts-air`
   - Lower-cost modern TTS addition.
10. `SparkAudio/Spark-TTS-0.5B`
   - Compact practical baseline.

#### Second-wave additions

11. `microsoft/VibeVoice-Realtime-0.5B`
12. `fishaudio/fish-speech-1.5`
13. `fishaudio/s1-mini`
14. `openbmb/VoxCPM-0.5B`
15. `bosonai/higgs-audio-v2-generation-3B-base`
16. `metavoiceio/metavoice-1B-v0.1`
17. `ResembleAI/chatterbox-turbo`
18. `microsoft/speecht5_tts`
19. `nari-labs/Dia-1.6B`
20. `suno/bark`

### Voice-cloning reference policy

- Do not use copyrighted YouTube downloads for cloning.
- Use the user-provided local source path instead:
  - `/Users/ruwodda/Documents/Personal/Repos/textToAudioTTS/outputs/video_downloads/haCxgJSFmFc`
- Current files present there at takeover:
  - `haCxgJSFmFc.mp3`
  - `haCxgJSFmFc.mp4`

### CSC storage plan

1. Inspect real runtime values for `CSC_PROJECT`, `PROJAPPL`, `SCRATCH`, `LOCAL_SCRATCH`, `/projappl/$CSC_PROJECT`, and `/scratch/$CSC_PROJECT/$USER`.
2. Keep long-lived environments, repos, checkpoints, and model installs in project-backed storage.
3. Keep transient cache, pip temp, Hugging Face cache, and temporary runner outputs in scratch or local scratch.
4. If scratch is tight, move long-lived state out of scratch and keep only active working data there.
5. Reuse the existing environment knobs in `scripts/mahti/common.sh` rather than inventing new hard-coded paths.

### Batch execution strategy

The approved execution style is to avoid serial waiting where possible.

1. Use parallelizable waves instead of one-model-at-a-time execution.
2. Submit independent CSC jobs in batches where they do not contend on the exact same environment bootstrap step.
3. Prefer grouped submission for:
   - already wired models that just need smoke/full runs
   - independent clone/design/custom variants that can run as separate jobs
4. Keep local doc/audit/integration work moving while CSC jobs are queued or running.
5. Sync outputs back locally as soon as a meaningful batch finishes rather than waiting for every single model to complete.

## Recovered user messages

These are the prompts recovered from the current session plus local VS Code Insiders/Copilot artifacts relevant to this takeover.

### Current session messages

#### Current session message 1

Source: current CLI session

```text
look at my locl files here pelse add to gitgnore the venvs then stage
  current work. youre takig over fro some other agent use context mcp mine
  suing sonnet subagent the most recent conversaion in
  ~/Documents/Personal/Repos/thesisUndergrad  form copilit. write down all
  my user emssages in docs and epsle take over ensure ALLL th modes i
  mentions are imple,ented even add in more you find online so deploy
  researcher sonnet subaget add AS many promisong models pelse and generate
  the audio sample using my mahti and downlaod all the audios ot
  /Users/ruwodda/Documents/Personal/Repos/textToAudioTTS/experiments/tts_na
  turalness/generated/all_samples make sure to actually look at e.g puhti
  space e.g mys cratch is full but i know theres plenty of storage
  soemwhere else not sure where it is just look and find it. i think most
  of arhcitectrure is thee just need to expand th emodels too adn e.g
  optimie settings if need be    the agent as ive said sint doing enough i want as many models even ones with e.g voice cloning etc.  and for voice cloning we use this https://youtu.be/haCxgJSFmFc?si=2fpwP0lGGyWnxTmQ e.g downlaod like 10 min of this or so adn use that for voice cloning i liek the voice theer  i want as many itesm as possible to do real comparison right now im not happy at all with aht i see e.g  only 30 here?? /Users/ruwodda/Documents/Personal/Repos/textToAudioTTS/experiments/tts_naturalness/generated/all_samples remmber you can adn should 1st add to gitgnore the venv  oh wait nvm i added .venv-*/ so its gone alreay but yeah im not happy with the models it selsected we literally have 1 40gb A100 model its so good we cna be running HUGE models but instead were playing in the diret  i literally just went here https://huggingface.co/models?pipeline_tag=text-to-speech adn see how many there are?? we cn do research see th ebest ones adn use them theres no limitatiosn  e.g why sint this in our list of model?? https://huggingface.co/openbmb/VoxCPM2 we literally dont even test the op ones here https://huggingface.co/models?pipeline_tag=text-to-speech&sort=likes really??? i need you to add at LEAST 20 even more models all these e.g https://huggingface.co/mistralai/Voxtral-4B-TTS-2603 remmber what is adi mix of models nad if a model supports voice cloning use that youtube limk (figure out how to download oyutube items then clip it) remmber you can use the internet. so e.g if it supports voice cloning youll generate multiple version one tih voive cloning the other just the normal one
```

#### Current session message 2

Source: current CLI session

```text
yuse this path foe the voice cloone stuff no need to downlaod form youtube /Users/ruwodda/Documents/Personal/Repos/textToAudioTTS/outputs/video_downloads/haCxgJSFmFc
```

#### Current session message 3

Source: current CLI session

```text
maek sure to show me your FULL plan exact paln before executing anything full plan including exac models why you chose them etc
```

#### Current session message 4

Source: current CLI session

```text
greta pelse write this down adn all my suer messages too then begin P:S if oyu cna do batch jobs or whatever do it so we dont keep e.g waiting lots of times for jobs ot start or if we cn also start in parallel idk whatevers ht ebst way to do this without wastig time i just want the outputs ehre loclly so i cna see go ahead soldier
```

### Recovered local Copilot / VS Code Insiders messages

#### Recovered message 1

Source:
- `~/Library/Application Support/Code - Insiders/User/globalStorage/github.copilot-chat/copilotCli/copilotcli.session.metadata.json`
- field: `firstUserMessage`

Note: this recovered message matches the main current-session kickoff prompt and is preserved here because it was explicitly requested that recovered user messages be written down.

```text
look at my locl files here pelse add to gitgnore the venvs then stage
  current work. youre takig over fro some other agent use context mcp mine
  suing sonnet subagent the most recent conversaion in
  ~/Documents/Personal/Repos/thesisUndergrad  form copilit. write down all
  my user emssages in docs and epsle take over ensure ALLL th modes i
  mentions are imple,ented even add in more you find online so deploy
  researcher sonnet subaget add AS many promisong models pelse and generate
  the audio sample using my mahti and downlaod all the audios ot
  /Users/ruwodda/Documents/Personal/Repos/textToAudioTTS/experiments/tts_na
  turalness/generated/all_samples make sure to actually look at e.g puhti
  space e.g mys cratch is full but i know theres plenty of storage
  soemwhere else not sure where it is just look and find it. i think most
  of arhcitectrure is thee just need to expand th emodels too adn e.g
  optimie settings if need be    the agent as ive said sint doing enough i want as many models even ones with e.g voice cloning etc.  and for voice cloning we use this https://youtu.be/haCxgJSFmFc?si=2fpwP0lGGyWnxTmQ e.g downlaod like 10 min of this or so adn use that for voice cloning i liek the voice theer  i want as many itesm as possible to do real comparison right now im not happy at all with aht i see e.g  only 30 here?? /Users/ruwodda/Documents/Personal/Repos/textToAudioTTS/experiments/tts_naturalness/generated/all_samples remmber you can adn should 1st add to gitgnore the venv  oh wait nvm i added .venv-*/ so its gone alreay but yeah im not happy with the models it selsected we literally have 1 40gb A100 model its so good we cna be running HUGE models but instead were playing in the diret  i literally just went here https://huggingface.co/models?pipeline_tag=text-to-speech adn see how many there are?? we cn do research see th ebest ones adn use them theres no limitatiosn  e.g why sint this in our list of model?? https://huggingface.co/openbmb/VoxCPM2 we literally dont even test the op ones here https://huggingface.co/models?pipeline_tag=text-to-speech&sort=likes really??? i need you to add at LEAST 20 even more models all these e.g https://huggingface.co/mistralai/Voxtral-4B-TTS-2603 remmber what is adi mix of models nad if a model supports voice cloning use that youtube limk (figure out how to download oyutube items then clip it) remmber you can use the internet. so e.g if it supports voice cloning youll generate multiple version one tih voive cloning the other just the normal one
```

#### Recovered message 2

Source:
- `~/Library/Application Support/Code - Insiders/User/History/-4c408d8c/entries.json`
- `resource`: `file:///Users/ruwodda/Documents/Personal/Repos/thesisUndergrad/mahti_findings.md`

```text
pelse explore my ssh mahti    adn  document findings ot /Users/ruwodda/Documents/Personal/Repos/thesisUndergrad what fiels are there that belong to em my usr traverse the perosnal adn the larger storage what project was bring done what wer eth eresults what scripts can you see how correct are the scripts etc adn how did the experiemnts go and why??
```

#### Recovered message 3

Source:
- `~/Library/Application Support/Code - Insiders/User/History/77797429/entries.json`
- `resource`: `file:///Users/ruwodda/Documents/Personal/Repos/thesisUndergrad/mahti_exploration.md`

```text
pelse explore my ssh mahti    adn  document findings ot /Users/ruwodda/Documents/Personal/Repos/thesisUndergrad what fiels are there that belong to em my usr traverse the perosnal adn the larger storage what project was bring done what wer eth eresults what scripts can you see how correct are the scripts etc adn how did the experiemnts go and why?? remmebr ssh into mahti to see
```
