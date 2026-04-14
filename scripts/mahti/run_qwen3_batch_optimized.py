#!/usr/bin/env python3
"""
Optimized Qwen3-TTS batch processor - loads model ONCE, processes all chunks
Maximizes GPU utilization by keeping model in memory
"""

import os
import sys
import time
import torch
import soundfile as sf
from pathlib import Path
import traceback

from common import resolve_model_root, resolve_reference_text, safe_model_dirname

os.environ["PATH"] = "/usr/bin:/bin:/usr/local/bin:" + os.environ.get("PATH", "")
try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except AttributeError:
    pass

# Add faster_qwen3_tts to path
FASTER_QWEN3_TTS_DIR = (
    Path(os.environ.get("MAHTI_EXTERNAL_ROOT", "")) / "faster-qwen3-tts"
)
sys.path.insert(0, str(FASTER_QWEN3_TTS_DIR))

try:
    from faster_qwen3_tts import FasterQwen3TTS
except ImportError as e:
    print(f"Failed to import FasterQwen3TTS: {e}")
    print(f"FASTER_QWEN3_TTS_DIR: {FASTER_QWEN3_TTS_DIR}")
    sys.exit(1)


DEFAULT_MODELS = {
    "clone": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    "custom": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
    "design": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
}


def resolve_model_name(mode, explicit):
    model_name = explicit or DEFAULT_MODELS[mode]
    local_dir = resolve_model_root() / "qwen3-tts" / safe_model_dirname(model_name)
    return str(local_dir if local_dir.exists() else model_name)


def process_chunk_batch(
    model_path,
    input_dir,
    output_dir,
    prefix="chunk_",
    generation_mode="clone",
    language="English",
    instruct=None,
    speaker=None,
    use_xvec=False,
    max_new_tokens=2048,
    temperature=0.9,
    top_k=50,
    top_p=1.0,
    repetition_penalty=1.05,
    non_streaming_mode=False,
    reference_audio=None,
    reference_text=None,
    reference_text_file=None,
):
    """
    Process all text chunks with a single loaded Qwen3-TTS model
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find all chunk files
    txt_files = sorted(input_dir.glob(f"{prefix}*.txt"))
    total = len(txt_files)
    print(f"Found {total} text files to process")

    if total == 0:
        print("No files found!")
        return 0

    print(f"Loading Qwen3-TTS model from: {model_path}")
    print(f"Generation mode: {generation_mode}")
    print(f"X-Vector only: {use_xvec}")
    print("Loading model...")
    model = FasterQwen3TTS.from_pretrained(
        model_path,
        device="cuda",
        dtype=torch.float16,
        max_seq_len=2048,
    )
    print("Model loaded successfully to GPU!")

    reference_audio_path = str(
        reference_audio
        or "/scratch/project_2010549/ruwododa/textToAudioTTS-puhti/outputs/video_downloads/haCxgJSFmFc/haCxgJSFmFc_reference_8s.wav"
    )
    if not os.path.exists(reference_audio_path):
        raise FileNotFoundError(f"Reference audio not found: {reference_audio_path}")

    resolved_reference_text = None
    if not use_xvec:
        resolved_reference_text = resolve_reference_text(
            Path(reference_audio_path),
            reference_text,
            reference_text_file,
        )

    print("Creating reusable voice clone prompt...")
    voice_clone_prompt = model.model.create_voice_clone_prompt(
        ref_audio=reference_audio_path,
        ref_text=resolved_reference_text or "",
        x_vector_only_mode=use_xvec,
    )
    print("Voice clone prompt ready")

    completed = 0
    failed = 0

    for i, txt_file in enumerate(txt_files):
        wav_file = output_dir / f"{txt_file.stem}.wav"

        # Skip if already exists and has content
        if wav_file.exists() and wav_file.stat().st_size > 1000:
            print(f"[{i + 1}/{total}] Skip {txt_file.name}: already exists")
            completed += 1
            continue

        try:
            print(f"[{i + 1}/{total}] Processing {txt_file.name}...")

            # Read text
            with open(txt_file, "r", encoding="utf-8") as f:
                text = f.read().strip()

            if not text:
                print(f"  Warning: Empty text in {txt_file.name}")
                continue

            start_time = time.time()
            generate_kwargs = {
                "language": language,
                "max_new_tokens": max_new_tokens,
                "temperature": temperature,
                "top_k": top_k,
                "top_p": top_p,
                "repetition_penalty": repetition_penalty,
                "non_streaming_mode": non_streaming_mode,
            }

            with torch.inference_mode():
                if generation_mode == "design":
                    if not instruct:
                        instruct = "Warm, steady audiobook narrator with clear diction and restrained expressiveness."
                    wavs, sample_rate = model.generate_voice_design(
                        text=text,
                        instruct=instruct,
                        **generate_kwargs,
                    )
                elif generation_mode == "custom":
                    if not speaker:
                        speakers = list(model.model.get_supported_speakers())
                        speaker = speakers[0] if speakers else "unknown"
                    wavs, sample_rate = model.generate_custom_voice(
                        text=text,
                        speaker=speaker,
                        instruct=instruct,
                        **generate_kwargs,
                    )
                else:
                    wavs, sample_rate = model.generate_voice_clone(
                        text=text,
                        voice_clone_prompt=voice_clone_prompt,
                        instruct=instruct or None,
                        **generate_kwargs,
                    )

            # Extract audio (take first channel if multi-channel)
            audio = wavs[0]
            if len(audio.shape) > 1:
                audio = audio[:, 0]  # Take first channel

            # Save audio file
            sf.write(str(wav_file), audio, sample_rate)

            # Verify file was created and has content
            if wav_file.exists() and wav_file.stat().st_size > 1000:
                generation_time = time.time() - start_time
                audio_duration = len(audio) / sample_rate if sample_rate else 0.0
                rtf = generation_time / audio_duration if audio_duration > 0 else float("inf")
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

    print(f"\nBatch processing complete!")
    print(f"  ✓ Completed: {completed}")
    print(f"  ✗ Failed: {failed}")
    print(f"  📁 Output directory: {output_dir}")

    return completed


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Optimized Qwen3-TTS batch processing")
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Path to Qwen3-TTS model",
    )
    parser.add_argument(
        "--reference-audio",
        type=Path,
        default=None,
        help="Reference audio used for clone mode",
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
    parser.add_argument(
        "--prefix", type=str, default="chunk_", help="Prefix for chunk files"
    )
    parser.add_argument(
        "--generation-mode",
        type=str,
        default="clone",
        choices=["clone", "custom", "design"],
        help="Generation mode",
    )
    parser.add_argument(
        "--language", type=str, default="English", help="Language for generation"
    )
    parser.add_argument(
        "--instruct", type=str, default=None, help="Instruction for voice design mode"
    )
    parser.add_argument(
        "--speaker", type=str, default=None, help="Speaker for custom voice mode"
    )
    parser.add_argument(
        "--reference-text",
        type=str,
        default=None,
        help="Reference transcript used for clone mode",
    )
    parser.add_argument(
        "--reference-text-file",
        type=Path,
        default=None,
        help="Reference transcript file used for clone mode",
    )
    parser.add_argument(
        "--xvec-only",
        action="store_true",
        help="Use x-vector only for cloning (vs ICL)",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=2048,
        help="Maximum new tokens to generate",
    )
    parser.add_argument(
        "--temperature", type=float, default=0.88, help="Sampling temperature"
    )
    parser.add_argument("--top-k", type=int, default=55, help="Top-k sampling")
    parser.add_argument("--top-p", type=float, default=1.0, help="Top-p sampling")
    parser.add_argument(
        "--repetition-penalty", type=float, default=1.05, help="Repetition penalty"
    )
    parser.add_argument(
        "--non-streaming-mode", action="store_true", help="Use non-streaming mode"
    )
    parser.add_argument(
        "--resume", action="store_true", help="Skip already processed chunks"
    )

    args = parser.parse_args()

    # Validate directories
    if not os.path.isdir(args.input_dir):
        print(f"Error: Input directory does not exist: {args.input_dir}")
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)
    model_path = resolve_model_name(args.generation_mode, args.model)

    # Process chunks
    completed = process_chunk_batch(
        model_path=model_path,
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        prefix=args.prefix,
        generation_mode=args.generation_mode,
        language=args.language,
        instruct=args.instruct,
        speaker=args.speaker,
        use_xvec=args.xvec_only,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        non_streaming_mode=args.non_streaming_mode,
        reference_audio=args.reference_audio,
        reference_text=args.reference_text,
        reference_text_file=args.reference_text_file,
    )

    if completed > 0:
        print(f"\nSuccessfully processed {completed} chunks!")
        sys.exit(0)
    else:
        print(f"\nNo chunks were processed successfully!")
        sys.exit(1)


if __name__ == "__main__":
    main()
