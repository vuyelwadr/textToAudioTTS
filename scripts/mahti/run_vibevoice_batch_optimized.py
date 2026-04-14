#!/usr/bin/env python3
"""
Optimized VibeVoice batch processor - loads model ONCE, processes all chunks.
Mirrors the upstream streaming demo so the output stays aligned with the
official realtime path.
"""

from __future__ import annotations

import argparse
import copy
import os
import sys
import time
import traceback
from pathlib import Path

import torch

from common import (
    resolve_attn_implementation,
    resolve_cluster_name,
    resolve_device,
    resolve_model_root,
    resolve_torch_dtype,
    safe_model_dirname,
)

os.environ["PATH"] = "/usr/bin:/bin:/usr/local/bin:" + os.environ.get("PATH", "")
try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except AttributeError:
    pass

VIBEVOICE_DIR = Path(os.environ.get("MAHTI_EXTERNAL_ROOT", "")) / "vibevoice-community"
sys.path.insert(0, str(VIBEVOICE_DIR))
sys.path.insert(0, str(VIBEVOICE_DIR / "demo"))

try:
    from vibevoice.modular.modeling_vibevoice_streaming_inference import (
        VibeVoiceStreamingForConditionalGenerationInference,
    )
    from vibevoice.processor.vibevoice_streaming_processor import (
        VibeVoiceStreamingProcessor,
    )
except ImportError as e:
    print(f"Failed to import VibeVoice streaming modules: {e}")
    print(f"VIBEVOICE_DIR: {VIBEVOICE_DIR}")
    sys.exit(1)


DEFAULT_MODEL = "microsoft/VibeVoice-Realtime-0.5B"


class VoiceMapper:
    """Map speaker names to streaming voice prompt files."""

    def __init__(self) -> None:
        self.setup_voice_presets()

        aliases = {}
        for name, path in self.voice_presets.items():
            alias = name
            if "_" in alias:
                alias = alias.split("_")[0]
            if "-" in alias:
                alias = alias.split("-")[-1]
            aliases[alias] = path
        self.voice_presets.update(aliases)

    def setup_voice_presets(self) -> None:
        voices_dir = VIBEVOICE_DIR / "demo" / "voices" / "streaming_model"

        if not voices_dir.exists():
            print(f"Warning: Voices directory not found at {voices_dir}")
            self.voice_presets = {}
            self.available_voices = {}
            return

        self.voice_presets = {
            path.stem: str(path) for path in sorted(voices_dir.glob("*.pt"))
        }
        self.available_voices = {
            name: path for name, path in self.voice_presets.items() if Path(path).exists()
        }

        print(f"Found {len(self.available_voices)} voice files in {voices_dir}")
        print(f"Available voices: {', '.join(self.available_voices.keys())}")

    def get_voice_path(self, speaker_name: str) -> str:
        if speaker_name in self.voice_presets:
            return self.voice_presets[speaker_name]

        speaker_lower = speaker_name.lower()
        for preset_name, path in self.voice_presets.items():
            if preset_name.lower() in speaker_lower or speaker_lower in preset_name.lower():
                return path

        if self.voice_presets:
            default_voice = list(self.voice_presets.values())[0]
            print(
                f"Warning: No voice preset found for '{speaker_name}', using default voice"
            )
            return default_voice

        raise ValueError(
            "No voice presets available. Please check the voices/streaming_model directory."
        )


def resolve_model_name(explicit: str | None) -> str:
    model_name = explicit or DEFAULT_MODEL
    local_dir = resolve_model_root() / "vibevoice" / safe_model_dirname(model_name)
    return str(local_dir if local_dir.exists() else model_name)


def process_chunk_batch(
    model_path: str,
    input_dir: str,
    output_dir: str,
    prefix: str = "chunk_",
    speaker_name: str = "Mike",
    cfg_scale: float = 1.5,
    ddpm_steps: int = 4,
    device: str | None = None,
    dtype: str | None = None,
    attn_implementation: str | None = None,
) -> int:
    """Process all text chunks with a single loaded streaming model."""

    input_dir_path = Path(input_dir)
    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    txt_files = sorted(input_dir_path.glob(f"{prefix}*.txt"))
    total = len(txt_files)
    print(f"Found {total} text files to process")

    if total == 0:
        print("No files found!")
        return 0

    resolved_device = resolve_device(device)
    resolved_dtype = resolve_torch_dtype(dtype)
    resolved_attn = resolve_attn_implementation(attn_implementation)

    print(f"Loading VibeVoice streaming model from: {model_path}")
    print(f"Device: {resolved_device}")
    print(f"torch_dtype: {resolved_dtype}")
    print(f"attn_implementation: {resolved_attn}")
    print("Loading processor...")
    processor = VibeVoiceStreamingProcessor.from_pretrained(model_path)
    print("Loading model...")

    if resolved_device == "cuda":
        model = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
            model_path,
            torch_dtype=resolved_dtype,
            device_map="cuda",
            attn_implementation=resolved_attn,
        )
    elif resolved_device == "mps":
        model = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
            model_path,
            torch_dtype=resolved_dtype,
            device_map=None,
            attn_implementation=resolved_attn,
        )
        model.to("mps")
    else:
        model = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
            model_path,
            torch_dtype=resolved_dtype,
            device_map="cpu",
            attn_implementation=resolved_attn,
        )

    model.eval()
    model.set_ddpm_inference_steps(num_steps=ddpm_steps)
    print("Model loaded successfully")

    voice_mapper = VoiceMapper()
    voice_sample = voice_mapper.get_voice_path(speaker_name)
    print(f"Loading voice preset: {voice_sample}")
    target_device = resolved_device if resolved_device != "cpu" else "cpu"
    all_prefilled_outputs = torch.load(
        voice_sample, map_location=target_device, weights_only=False
    )

    completed = 0
    failed = 0

    for i, txt_file in enumerate(txt_files):
        wav_file = output_dir_path / f"{txt_file.stem}.wav"

        if wav_file.exists() and wav_file.stat().st_size > 1000:
            print(f"[{i + 1}/{total}] Skip {txt_file.name}: already exists")
            completed += 1
            continue

        try:
            print(f"[{i + 1}/{total}] Processing {txt_file.name}...")
            text = txt_file.read_text(encoding="utf-8").strip()
            if not text:
                print(f"  Warning: Empty text in {txt_file.name}")
                continue

            inputs = processor.process_input_with_cached_prompt(
                text=text,
                cached_prompt=all_prefilled_outputs,
                padding=True,
                return_tensors="pt",
                return_attention_mask=True,
            )

            for key, value in list(inputs.items()):
                if torch.is_tensor(value):
                    inputs[key] = value.to(target_device)

            start_time = time.time()
            with torch.inference_mode():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=None,
                    cfg_scale=cfg_scale,
                    tokenizer=processor.tokenizer,
                    generation_config={"do_sample": False},
                    verbose=False,
                    all_prefilled_outputs=copy.deepcopy(all_prefilled_outputs)
                    if all_prefilled_outputs is not None
                    else None,
                )
            generation_time = time.time() - start_time

            if not outputs.speech_outputs or outputs.speech_outputs[0] is None:
                raise RuntimeError(f"No audio generated for {txt_file.name}")

            audio = outputs.speech_outputs[0]
            if hasattr(audio, "shape") and len(audio.shape) > 0:
                audio_duration = float(audio.shape[-1]) / 24000.0
            else:
                audio_duration = 0.0
            rtf = generation_time / audio_duration if audio_duration > 0 else float("inf")

            processor.save_audio(audio, output_path=str(wav_file))

            if wav_file.exists() and wav_file.stat().st_size > 1000:
                print(f"  ✓ Saved {wav_file.name} ({wav_file.stat().st_size} bytes)")
                print(
                    f"    generation: {generation_time:.2f}s | audio: {audio_duration:.2f}s | RTF: {rtf:.2f}x"
                )
                completed += 1
            else:
                print(f"  ✗ Failed to save valid audio for {txt_file.name}")
                failed += 1

        except Exception as e:
            print(f"  ✗ Error processing {txt_file.name}: {e}")
            traceback.print_exc()
            failed += 1
            continue

    print("\nBatch processing complete!")
    print(f"  ✓ Completed: {completed}")
    print(f"  ✗ Failed: {failed}")
    print(f"  📁 Output directory: {output_dir_path}")

    return completed


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Optimized VibeVoice streaming batch processing"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Path to the VibeVoice streaming model",
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        required=True,
        help="Directory containing chunk_*.txt files",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory to save output wav files",
    )
    parser.add_argument("--prefix", type=str, default="chunk_", help="Prefix for chunk files")
    parser.add_argument(
        "--speaker", type=str, default="Mike", help="Voice preset speaker name"
    )
    parser.add_argument(
        "--cfg-scale", type=float, default=1.5, help="CFG guidance scale"
    )
    parser.add_argument(
        "--ddpm-steps", type=int, default=5, help="DDPM inference steps"
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device for inference: cuda | mps | cpu",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default=None,
        help="Torch dtype override: fp16 | bf16 | fp32",
    )
    parser.add_argument(
        "--attn-implementation",
        type=str,
        default=None,
        help="Attention implementation override",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip already processed chunks",
    )

    args = parser.parse_args()

    if not os.path.isdir(args.input_dir):
        print(f"Error: Input directory does not exist: {args.input_dir}")
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)
    model_path = resolve_model_name(args.model)

    completed = process_chunk_batch(
        model_path=model_path,
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        prefix=args.prefix,
        speaker_name=args.speaker,
        cfg_scale=args.cfg_scale,
        ddpm_steps=args.ddpm_steps,
        device=args.device,
        dtype=args.dtype,
        attn_implementation=args.attn_implementation,
    )

    if completed > 0:
        print(f"\nSuccessfully processed {completed} chunks!")
        return 0

    print("\nNo chunks were processed successfully!")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
