#!/usr/bin/env python3
"""Build an autoscrolling reading video from audio and structured text.

This renderer preserves headings and paragraphs, draws the whole document as
one tall page, then scrolls a video viewport over that page for the duration
of the audio.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


@dataclass
class Block:
    index: int
    kind: str
    text: str
    source_text: str
    word_count: int
    top_y: int = 0
    height: int = 0
    start: float = 0.0
    end: float = 0.0


SEGMENT_FILE_PATTERN = re.compile(r"^segment_(\d+)_(\d+)\.wav$")


def require_binary(name: str) -> str:
    binary_path = shutil.which(name)
    if not binary_path:
        raise RuntimeError(f"Required binary '{name}' was not found on PATH")
    return binary_path


def read_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"(?<![.!?])\n", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def is_heading_block(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    if stripped.startswith("#"):
        return True
    if re.match(r"^(chapter|part|section)\b", stripped, re.IGNORECASE):
        return True
    words = stripped.split()
    return len(words) <= 10 and stripped.upper() == stripped and any(char.isalpha() for char in stripped)


def parse_blocks(text: str) -> list[Block]:
    normalized = normalize_text(text)
    raw_blocks = [part.strip() for part in normalized.split("\n\n") if part.strip()]
    blocks: list[Block] = []
    for index, raw_block in enumerate(raw_blocks):
        block_text = raw_block.replace("#", "").strip()
        kind = "heading" if is_heading_block(raw_block) else "paragraph"
        blocks.append(
            Block(
                index=index,
                kind=kind,
                text=block_text,
                source_text=raw_block,
                word_count=max(1, len(re.findall(r"\S+", block_text))),
            )
        )
    if not blocks:
        raise RuntimeError("No readable blocks were produced from the input text")
    return blocks


def probe_audio_duration(audio_path: Path) -> float:
    ffprobe = require_binary("ffprobe")
    command = [
        ffprobe,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(audio_path),
    ]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    payload = json.loads(result.stdout)
    duration = float(payload["format"]["duration"])
    if duration <= 0:
        raise RuntimeError(f"Audio duration must be positive, got {duration}")
    return duration


def load_kokoro_chunk_texts(source_text: str) -> list[str]:
    try:
        from audioChunkedKukuro import LANG_CODE, improved_chunk_text
    except Exception as exc:
        raise RuntimeError(f"Could not import Kokoro chunker: {exc}") from exc

    return [chunk_text for chunk_text, _ in improved_chunk_text(source_text, LANG_CODE)]


def probe_kokoro_chunk_durations(segment_dir: Path) -> list[float]:
    grouped_segments: dict[int, list[tuple[int, Path]]] = {}
    for path in segment_dir.iterdir():
        if not path.is_file():
            continue
        match = SEGMENT_FILE_PATTERN.match(path.name)
        if not match:
            continue
        chunk_index = int(match.group(1))
        part_index = int(match.group(2))
        grouped_segments.setdefault(chunk_index, []).append((part_index, path))

    if not grouped_segments:
        raise RuntimeError(f"No Kokoro segment files were found in {segment_dir}")

    ordered_indices = sorted(grouped_segments)
    durations: list[float] = []
    for chunk_index in ordered_indices:
        total_duration = 0.0
        for _, path in sorted(grouped_segments[chunk_index], key=lambda item: item[0]):
            total_duration += probe_audio_duration(path)
        durations.append(total_duration)

    return durations


def build_block_spans(blocks: list[Block]) -> list[tuple[int, int, Block]]:
    spans: list[tuple[int, int, Block]] = []
    cursor = 0
    for block in blocks:
        start = cursor
        end = start + len(block.source_text)
        spans.append((start, end, block))
        cursor = end + 2
    return spans


def locate_chunk_spans(normalized_text: str, chunk_texts: list[str]) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    search_start = 0
    for chunk_text in chunk_texts:
        chunk_start = normalized_text.find(chunk_text, search_start)
        if chunk_start < 0:
            raise RuntimeError("Could not map a Kokoro chunk back to the source document")
        chunk_end = chunk_start + len(chunk_text)
        spans.append((chunk_start, chunk_end))
        search_start = chunk_end
    return spans


def resolve_scroll_target(offset: int, block_spans: list[tuple[int, int, Block]], viewport_height: int, max_scroll: float) -> float:
    if not block_spans:
        return 0.0

    for start, end, block in block_spans:
        if start <= offset <= end:
            if end <= start:
                ratio = 0.0
            else:
                ratio = (offset - start) / float(end - start)
            raw_target = float(block.top_y + int(block.height * ratio) - int(viewport_height * 0.18))
            return min(max(raw_target, 0.0), max_scroll)

    if offset < block_spans[0][0]:
        return 0.0
    return max_scroll


def build_exact_scroll_anchors(blocks: list[Block], source_text: str, chunk_texts: list[str], chunk_durations: list[float], document_height: int, viewport_height: int, duration: float) -> list[tuple[float, float]]:
    if len(chunk_texts) != len(chunk_durations):
        raise RuntimeError(
            f"Kokoro chunk count ({len(chunk_texts)}) does not match audio chunk count ({len(chunk_durations)})"
        )

    normalized_text = normalize_text(source_text)
    block_spans = build_block_spans(blocks)
    chunk_spans = locate_chunk_spans(normalized_text, chunk_texts)
    max_scroll = max(0.0, float(document_height - viewport_height))

    anchors: list[tuple[float, float]] = [(0.0, 0.0)]
    cursor = 0.0
    for index in range(1, len(chunk_spans)):
        cursor += chunk_durations[index - 1]
        target = resolve_scroll_target(chunk_spans[index][0], block_spans, viewport_height, max_scroll)
        anchors.append((cursor, target))

    anchors.append((duration, max_scroll))

    collapsed: list[tuple[float, float]] = []
    for time_value, y_value in anchors:
        if collapsed and abs(collapsed[-1][0] - time_value) < 0.01:
            collapsed[-1] = (time_value, y_value)
        else:
            collapsed.append((time_value, y_value))
    return collapsed


def assign_block_timing(blocks: list[Block], total_duration: float) -> None:
    weights = [max(6 if block.kind == "heading" else 20, block.word_count) for block in blocks]
    total_weight = sum(weights)
    min_duration = min(2.2, total_duration / max(1, len(blocks)))
    base_total = min_duration * len(blocks)
    extra_pool = max(0.0, total_duration - base_total)

    cursor = 0.0
    for block, weight in zip(blocks, weights):
        extra = extra_pool * (weight / total_weight) if total_weight else 0.0
        duration = min_duration + extra
        block.start = cursor
        block.end = min(total_duration, cursor + duration)
        cursor = block.end

    if blocks:
        blocks[-1].end = total_duration


def clamp_color(value: int) -> int:
    return max(0, min(255, value))


def build_paper_background_image(width: int, height: int, seed: int) -> Image.Image:
    randomizer = random.Random(seed)
    base_r, base_g, base_b = 216, 171, 118
    pixels = bytearray(width * height * 3)
    pixel_index = 0

    for y_pos in range(height):
        vertical_ratio = y_pos / max(1, height - 1)
        gradient = int(10 * (0.5 - vertical_ratio))
        band = int(3 * math.sin(y_pos / 180.0))
        for x_pos in range(width):
            column_wave = int(2 * math.sin(x_pos / 220.0))
            noise = randomizer.randint(-1, 1)

            red = clamp_color(base_r + gradient + band + column_wave + noise)
            green = clamp_color(base_g + gradient + band + column_wave + noise)
            blue = clamp_color(base_b + gradient + band + column_wave + noise)

            pixels[pixel_index] = red
            pixels[pixel_index + 1] = green
            pixels[pixel_index + 2] = blue
            pixel_index += 3

    return Image.frombytes("RGB", (width, height), bytes(pixels)).convert("RGBA")


def resolve_font(font_name: str, font_size: int) -> ImageFont.ImageFont:
    font_path = Path(font_name)
    candidates: list[Path] = []
    if font_path.exists():
        candidates.append(font_path)
    else:
        font_dirs = [
            Path("/System/Library/Fonts/Supplemental"),
            Path("/Library/Fonts"),
            Path.home() / "Library" / "Fonts",
        ]
        for font_dir in font_dirs:
            for extension in (".ttf", ".otf", ".ttc"):
                candidates.append(font_dir / f"{font_name}{extension}")

    for candidate in candidates:
        if candidate.exists():
            try:
                return ImageFont.truetype(str(candidate), font_size)
            except OSError:
                continue

    for candidate_name in (font_name, "Georgia", "Times New Roman", "DejaVuSerif.ttf"):
        try:
            return ImageFont.truetype(candidate_name, font_size)
        except OSError:
            continue

    return ImageFont.load_default()


def wrap_text(draw: ImageDraw.ImageDraw, font: ImageFont.ImageFont, text: str, max_width: int) -> str:
    words = text.split()
    if not words:
        return text

    lines: list[str] = []
    current_words: list[str] = []
    for word in words:
        candidate = " ".join(current_words + [word])
        bbox = draw.textbbox((0, 0), candidate, font=font)
        candidate_width = bbox[2] - bbox[0]
        if candidate_width <= max_width or not current_words:
            current_words.append(word)
        else:
            lines.append(" ".join(current_words))
            current_words = [word]

    if current_words:
        lines.append(" ".join(current_words))

    return "\n".join(lines)


def layout_document(blocks: list[Block], width: int, viewport_height: int, font_name: str, paragraph_size: int, heading_size: int) -> tuple[int, list[dict[str, object]]]:
    dummy_image = Image.new("RGBA", (width, max(viewport_height, 2000)), (255, 255, 255, 0))
    draw = ImageDraw.Draw(dummy_image)
    heading_font = resolve_font(font_name, heading_size)
    paragraph_font = resolve_font(font_name, paragraph_size)

    layouts: list[dict[str, object]] = []
    text_width = width - 320
    cursor_y = 140

    for block in blocks:
        if block.kind == "heading":
            cursor_y += 42
            font = heading_font
            spacing = 18
        else:
            font = paragraph_font
            spacing = 14

        wrapped = wrap_text(draw, font, block.text, text_width)
        bbox = draw.multiline_textbbox((0, 0), wrapped, font=font, spacing=spacing)
        block_height = bbox[3] - bbox[1]

        block.top_y = cursor_y
        block.height = block_height

        layouts.append(
            {
                "block": block,
                "font": font,
                "spacing": spacing,
                "wrapped": wrapped,
            }
        )

        cursor_y += block_height
        cursor_y += 70 if block.kind == "heading" else 48

    total_height = max(viewport_height + 1, cursor_y + 180)
    return total_height, layouts


def render_document_image(path: Path, blocks: list[Block], width: int, viewport_height: int, font_name: str, paragraph_size: int, heading_size: int, seed: int) -> int:
    total_height, layouts = layout_document(blocks, width, viewport_height, font_name, paragraph_size, heading_size)
    image = build_paper_background_image(width, total_height, seed)
    draw = ImageDraw.Draw(image)
    left_margin = 160

    for item in layouts:
        block: Block = item["block"]
        font = item["font"]
        spacing = item["spacing"]
        wrapped = item["wrapped"]

        if block.kind == "heading":
            line_y = block.top_y - 18
            draw.line((left_margin, line_y, width - left_margin, line_y), fill=(112, 77, 44, 90), width=3)
            fill = (59, 39, 24, 255)
        else:
            fill = (43, 31, 22, 255)

        draw.multiline_text((left_margin, block.top_y), wrapped, font=font, fill=fill, spacing=spacing)

    image.convert("RGB").save(path, format="PNG")
    return total_height


def build_scroll_anchors(blocks: list[Block], document_height: int, viewport_height: int, duration: float) -> list[tuple[float, float]]:
    max_scroll = max(0.0, float(document_height - viewport_height))
    anchors: list[tuple[float, float]] = [(0.0, 0.0)]
    for block in blocks:
        target = min(max(float(block.top_y - int(viewport_height * 0.18)), 0.0), max_scroll)
        anchors.append((block.start, target))
    anchors.append((duration, max_scroll))

    collapsed: list[tuple[float, float]] = []
    for time_value, y_value in anchors:
        if collapsed and abs(collapsed[-1][0] - time_value) < 0.01:
            collapsed[-1] = (time_value, y_value)
        else:
            collapsed.append((time_value, y_value))
    return collapsed


def build_scroll_expression(anchors: list[tuple[float, float]], max_scroll: float) -> str:
    expression = f"{anchors[-1][1]:.2f}"
    for index in range(len(anchors) - 2, -1, -1):
        start_t, start_y = anchors[index]
        end_t, end_y = anchors[index + 1]
        delta_t = max(0.01, end_t - start_t)
        segment_expr = (
            f"({start_y:.2f}+({end_y - start_y:.2f})*max(min((t-{start_t:.2f})/{delta_t:.2f},1),0))"
        )
        expression = f"if(lt(t,{end_t:.2f}),{segment_expr},{expression})"
    return f"min(max({expression},0),{max_scroll:.2f})"


def render_video(document_path: Path, audio_path: Path, output_path: Path, width: int, height: int, duration: float, fps: int, scroll_expression: str) -> None:
    ffmpeg = require_binary("ffmpeg")
    filter_expression = f"crop={width}:{height}:0:'{scroll_expression}',fps={fps},format=yuv420p"
    command = [
        ffmpeg,
        "-y",
        "-loop",
        "1",
        "-framerate",
        str(fps),
        "-i",
        str(document_path),
        "-i",
        str(audio_path),
        "-vf",
        filter_expression,
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-crf",
        "28",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        "-t",
        f"{duration:.3f}",
        str(output_path),
    ]
    subprocess.run(command, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render an autoscrolling reading video from audio and text")
    parser.add_argument("--audio", required=True, type=Path, help="Rendered audio file")
    parser.add_argument("--text", required=True, type=Path, help="Source text file")
    parser.add_argument("--output", required=True, type=Path, help="Output MP4 path")
    parser.add_argument("--width", type=int, default=1280, help="Viewport width")
    parser.add_argument("--height", type=int, default=720, help="Viewport height")
    parser.add_argument("--fps", type=int, default=12, help="Output frames per second")
    parser.add_argument("--font", default="Georgia", help="Document font name")
    parser.add_argument("--paragraph-size", type=int, default=36, help="Paragraph font size")
    parser.add_argument("--heading-size", type=int, default=58, help="Heading font size")
    parser.add_argument("--seed", type=int, default=13, help="Random seed for paper texture")
    parser.add_argument(
        "--kokoro-segment-dir",
        type=Path,
        help="Directory containing Kokoro segment_<chunk>_<part>.wav files to drive scroll timing from real chunk durations",
    )
    parser.add_argument("--keep-temp", action="store_true", help="Keep intermediate assets")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not args.audio.exists():
        print(f"Audio file not found: {args.audio}", file=sys.stderr)
        return 1
    if not args.text.exists():
        print(f"Text file not found: {args.text}", file=sys.stderr)
        return 1
    if args.kokoro_segment_dir and not args.kokoro_segment_dir.exists():
        print(f"Kokoro segment directory not found: {args.kokoro_segment_dir}", file=sys.stderr)
        return 1

    source_text = read_text_file(args.text)

    try:
        duration = probe_audio_duration(args.audio)
        blocks = parse_blocks(source_text)
        exact_timing_payload = None
        if args.kokoro_segment_dir:
            chunk_texts = load_kokoro_chunk_texts(source_text)
            chunk_durations = probe_kokoro_chunk_durations(args.kokoro_segment_dir)
            exact_timing_payload = {
                "chunk_texts": chunk_texts,
                "chunk_durations": chunk_durations,
            }
        else:
            assign_block_timing(blocks, duration)
    except Exception as exc:
        print(f"Preparation failed: {exc}", file=sys.stderr)
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)

    if args.keep_temp:
        temp_dir_path = args.output.parent / f"{args.output.stem}_autoscroll_assets"
        temp_dir_path.mkdir(parents=True, exist_ok=True)
        cleanup_needed = False
    else:
        temp_dir = tempfile.TemporaryDirectory(prefix="autoscroll_video_", dir=str(args.output.parent))
        temp_dir_path = Path(temp_dir.name)
        cleanup_needed = True

    document_path = temp_dir_path / "document.png"
    metadata_path = temp_dir_path / "scroll_map.json"

    try:
        document_height = render_document_image(
            path=document_path,
            blocks=blocks,
            width=args.width,
            viewport_height=args.height,
            font_name=args.font,
            paragraph_size=args.paragraph_size,
            heading_size=args.heading_size,
            seed=args.seed,
        )
        if exact_timing_payload:
            anchors = build_exact_scroll_anchors(
                blocks,
                source_text=source_text,
                chunk_texts=exact_timing_payload["chunk_texts"],
                chunk_durations=exact_timing_payload["chunk_durations"],
                document_height=document_height,
                viewport_height=args.height,
                duration=duration,
            )
        else:
            anchors = build_scroll_anchors(blocks, document_height=document_height, viewport_height=args.height, duration=duration)
        scroll_expression = build_scroll_expression(anchors, max_scroll=max(0.0, float(document_height - args.height)))
        metadata_path.write_text(
            json.dumps(
                {
                    "duration": duration,
                    "document_height": document_height,
                    "timing_mode": "kokoro_segments" if exact_timing_payload else "weighted_blocks",
                    "anchors": anchors,
                    "blocks": [asdict(block) for block in blocks],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        render_video(document_path, args.audio, args.output, args.width, args.height, duration, args.fps, scroll_expression)
    except subprocess.CalledProcessError as exc:
        print(f"ffmpeg failed with exit code {exc.returncode}", file=sys.stderr)
        return exc.returncode or 1
    except Exception as exc:
        print(f"Video build failed: {exc}", file=sys.stderr)
        return 1
    finally:
        if cleanup_needed:
            temp_dir.cleanup()

    print(f"Created autoscroll video: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())