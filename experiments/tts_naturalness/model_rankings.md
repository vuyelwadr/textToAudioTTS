# Model Rankings

This ranking is about model families and source quality, not individual voices.

## Priority A

1. `Kokoro 82M`
   Local, already integrated, Apple Silicon friendly, and consistently strong for a lightweight open model.
2. `Chatterbox`
   Strong naturalness reputation, easy to compare locally once the bundled script is pointed at the current repo layout.
3. `ElevenLabs-class web voices`
   Still the naturalness reference point, but access friction is higher than the local models here.
4. `Fish Speech`
   High upside and strong reputation, but the repo still needs a clean editable clone plus shared-env validation.
5. `text-to-speech.online / Edge-style web voices`
   Good free baseline and already partially automated in this repo, but quality ceiling is below the top local targets.

## Priority B

6. `Bark / Coqui TTS`
   Worth benchmarking as an open baseline, but slower and usually less natural than the top-ranked sources.
7. `Cartesia`
   Excellent reputation, but sign-up friction and closed API access make it a later integration.
8. `Google Speech Gen`
   High quality, but limited free quota and account friction reduce experiment value.
9. `Kyutai TTS`
   Interesting emerging model family, but weaker proof of fit for this repo than the sources above.

## Priority C

- `FakeYou`
  Better for character impressions than natural narration.
- `Tortoise TTS`
  Historically important, but too slow and no longer competitive for a clean naturalness shootout.
- `Moe TTS`, `Speechma`, `VanillaVoice`, `LOVO`, and similar web-only catalogs
  Too much signup or catalog noise for too little model-quality signal.

## Why This Order

- Preference goes to sources that are both natural sounding and reproducible on this Mac.
- Local MPS-capable paths outrank browser-only sources when quality is close.
- Free web tools are kept as baselines, not as the center of the experiment.

---

## 2025–2026 Expansion Rankings

*New candidates from expansion research (July 2025). Slots 31+ not yet wired.*

### Priority A — Implement Next

1. `Fun-CosyVoice3` (0.5B, Apache 2.0) — CSC slot 31. Best new value: 9 langs, 0.81% CER, 150ms streaming.
2. `Sesame CSM-1B` (Apache 2.0) — CSC slot 32. Context-aware dialogue; native HF Transformers pipeline.
3. `Dia 1.6B` (Apache 2.0) — CSC slot 33. Unique [S1]/[S2] dialogue + nonverbal sound tags.
4. `IndexTTS-2` (Apache 2.0) — CSC slot 34. Lowest WER (0.2418) in benchmarks; emotion/speaker disentanglement.
5. `Neuphonic NeuTTS Air` (0.5B, Apache 2.0) — Local Mac CPU slot 05. GGUF; voice cloning on laptop CPU.
6. `Hume AI TADA-1B` (MIT) — CSC slot 39 or Local. Zero-hallucination; 11x realtime; 700s long-form.
7. `Maya1` (3B, Apache 2.0) — CSC slot 38. Voice design + inline emotion tags; unique English VD niche.
8. `Higgs Audio V2/V2.5` (Apache 2.0) — CSC Mahti A100 slot 36. #1 trending HF; best emotion + dialogue naturalness.
9. `Chatterbox-Turbo` (350M, MIT) — Local Mac slot 03 replacement. Fixes broken Chatterbox; lower VRAM.
10. `MegaTTS3` (0.45B, Apache 2.0) — CSC slot 35. ByteDance; compact; good latency for short texts.

### Priority B — Next Wave

11. `GLM-TTS` (Apache 2.0) — CSC slot 37. RL/GRPO-optimized expressiveness; 13.6% CER reduction.
12. `Step-Audio-EditX` (3B, Apache 2.0) — CSC slot 49. Iterative speech editing; 14 emotion tags; unique capability.
13. `Spark-TTS-0.5B` (Apache 2.0) — Local Mac or CSC slot 40. Dual local/CSC flexibility; Qwen2.5 backbone.
14. `Zonos-v0.1-hybrid` (Zyphra Permissive) — CSC slot 45. Rich conditioning; 44 kHz; check license terms.
15. `Inworld TTS-1` (Apache 2.0 code; free API tier) — API slot or CSC slot 52. #1 ELO on Artificial Analysis.
16. `FireRedTTS2` (Apache 2.0) — CSC slot 48. Long-form multi-speaker streaming; 7 languages.
17. `Voxtral-4B-TTS` (Mistral Research) — HF Space slot 14. Low-friction HF Space path; gated weights.
18. `Llasa-3B` (check license) — CSC slot 41. Competitive benchmarks; 1B/3B/8B variants.
19. `VibeVoice-Realtime-0.5B` (MIT weights) — Slot 42. `CAVEAT:` code repo removed by Microsoft Sept 2025 — verify before wiring.
20. `MeloTTS` (MIT) — Local Mac slot 08. CPU multilingual baseline; 6 languages; trivial install.

### Priority C — Monitoring / Low Marginal Value

- `Supertonic-2` (OpenRAIL-M, 66M) — Local Mac slot 09. Tiny baseline; no voice cloning; check license.
- `E2-TTS` (SWivid, ~335M) — CSC slot 44. Reuses F5-TTS env; limited independent signal.
- `OuteTTS 1.0-1B` (Apache 2.0) — Local GGUF or CSC slot 46. Too slow for batch runs (>4 min/200 words).
- `VoxCPM-0.5B` (Apache 2.0) — CSC slot 47. Limited English evidence; primarily Chinese-focused.
- `MaskGCT` (Amphion) — CSC slot 53. Add for benchmark completeness; overlaps with F5-TTS.
- `VibeVoice-1.5B` (MIT weights) — CSC slot 43. Multi-speaker long-form; same code-removal caveat as Realtime.
- `KittenTTS` (MIT, <25MB) — Local Mac slot 10. Ultra-tiny baseline; minimal integration cost.
- `NVIDIA Magpie TTS` — NIM API only; NVIDIA license prevents CSC self-hosting.
- `Step-Audio-TTS-3B` (Apache 2.0) — CSC slot 50. Supplement to EditX; 14 emotions; vLLM required.

### Excluded (Do Not Add)

- `ChatTTS` — Non-commercial; deliberately degraded audio quality. Not usable for naturalness evaluation.
- `VibeVoice` (inference code) — Microsoft removed code repo Sept 2025. Weights-only on HF; no supported inference path.
- `Bark` (Suno) — Non-commercial for generated audio; too slow for batch runs.

### Licensing Caveats Summary

| Model | License concern |
|---|---|
| Zonos-v0.1-hybrid | Zyphra Permissive License — verify commercial terms before publishing audio |
| Supertonic-2 | OpenRAIL-M — review commercial use restrictions |
| NVIDIA Magpie | NVIDIA Open Model License — NIM API only; no free self-hosting |
| GLM-TTS | Open source — confirm commercial terms in LICENSE before use |
| VibeVoice (any) | MIT weights but inference code removed from GitHub — blocked |
| Fish Speech (slots 12, 22) | Fish Audio Research License — already in repo; terms documented |