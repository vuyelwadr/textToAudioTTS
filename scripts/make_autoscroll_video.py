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

import numpy as np
import soundfile as sf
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


@dataclass
class Chapter:
    index: int
    title: str
    start_offset: int
    end_offset: int
    start_block_index: int
    end_block_index: int


@dataclass
class ChunkTiming:
    chunk_index: int
    start_offset: int
    end_offset: int
    chapter_index: int
    start_time: float
    end_time: float


@dataclass
class ChapterPause:
    chapter_index: int
    previous_chapter_index: int
    gap_start: float
    end_hold_end: float
    transition_end: float
    chapter_audio_start: float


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
    raw_blocks = [part.strip() for part in re.split(r"\n\s*\n+", text) if part.strip()]

    normalized_blocks: list[str] = []
    for raw_block in raw_blocks:
        normalized_block = re.sub(r"\s*\n\s*", " ", raw_block)
        normalized_block = re.sub(r"[ \t]+", " ", normalized_block)
        normalized_blocks.append(normalized_block.strip())

    return "\n\n".join(normalized_blocks)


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


def load_kokoro_segment_groups(segment_dir: Path) -> dict[int, list[Path]]:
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

    ordered_groups: dict[int, list[Path]] = {}
    for chunk_index in sorted(grouped_segments):
        ordered_groups[chunk_index] = [path for _, path in sorted(grouped_segments[chunk_index], key=lambda item: item[0])]

    return ordered_groups


def probe_kokoro_chunk_durations(segment_groups: dict[int, list[Path]]) -> list[float]:
    durations: list[float] = []
    for chunk_index in sorted(segment_groups):
        total_duration = 0.0
        for path in segment_groups[chunk_index]:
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


def build_chapters(block_spans: list[tuple[int, int, Block]]) -> list[Chapter]:
    chapters: list[Chapter] = []
    current_chapter: Chapter | None = None

    for start_offset, end_offset, block in block_spans:
        if block.kind == "heading" or current_chapter is None:
            if current_chapter is not None:
                chapters.append(current_chapter)

            title = block.text if block.kind == "heading" else f"Section {len(chapters) + 1}"
            current_chapter = Chapter(
                index=len(chapters),
                title=title,
                start_offset=start_offset,
                end_offset=end_offset,
                start_block_index=block.index,
                end_block_index=block.index,
            )

        current_chapter.end_offset = end_offset
        current_chapter.end_block_index = block.index

    if current_chapter is not None:
        chapters.append(current_chapter)

    return chapters


def find_chapter_index(chapters: list[Chapter], offset: int) -> int:
    if not chapters:
        return 0

    for chapter in chapters:
        if chapter.start_offset <= offset <= chapter.end_offset:
            return chapter.index

    if offset < chapters[0].start_offset:
        return chapters[0].index

    return chapters[-1].index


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


def build_chunk_timeline(
    chunk_indices: list[int],
    chunk_spans: list[tuple[int, int]],
    chunk_durations: list[float],
    chapters: list[Chapter],
    chapter_end_hold: float,
    chapter_transition: float,
    chapter_start_hold: float,
) -> tuple[list[ChunkTiming], list[ChapterPause], float]:
    if not (len(chunk_indices) == len(chunk_spans) == len(chunk_durations)):
        raise RuntimeError("Chunk indices, spans, and durations must have matching lengths")

    chunk_timings: list[ChunkTiming] = []
    chapter_pauses: list[ChapterPause] = []
    cursor = 0.0
    previous_chapter_index: int | None = None

    for chunk_index, (start_offset, end_offset), duration in zip(chunk_indices, chunk_spans, chunk_durations):
        chapter_index = find_chapter_index(chapters, int((start_offset + end_offset) / 2))

        if previous_chapter_index is not None and chapter_index != previous_chapter_index:
            gap_start = cursor
            end_hold_end = gap_start + chapter_end_hold
            transition_end = end_hold_end + chapter_transition
            chapter_audio_start = transition_end + chapter_start_hold
            chapter_pauses.append(
                ChapterPause(
                    chapter_index=chapter_index,
                    previous_chapter_index=previous_chapter_index,
                    gap_start=gap_start,
                    end_hold_end=end_hold_end,
                    transition_end=transition_end,
                    chapter_audio_start=chapter_audio_start,
                )
            )
            cursor = chapter_audio_start

        chunk_start_time = cursor
        chunk_end_time = chunk_start_time + duration
        chunk_timings.append(
            ChunkTiming(
                chunk_index=chunk_index,
                start_offset=start_offset,
                end_offset=end_offset,
                chapter_index=chapter_index,
                start_time=chunk_start_time,
                end_time=chunk_end_time,
            )
        )
        cursor = chunk_end_time
        previous_chapter_index = chapter_index

    return chunk_timings, chapter_pauses, cursor


def build_chapter_chunk_boundaries(chunk_timings: list[ChunkTiming]) -> tuple[dict[int, int], dict[int, int]]:
    first_chunks: dict[int, int] = {}
    last_chunks: dict[int, int] = {}

    for chunk_timing in chunk_timings:
        first_chunks.setdefault(chunk_timing.chapter_index, chunk_timing.chunk_index)
        last_chunks[chunk_timing.chapter_index] = chunk_timing.chunk_index

    return first_chunks, last_chunks


def resolve_scroll_target(
    offset: int,
    block_spans: list[tuple[int, int, Block]],
    viewport_height: int,
    max_scroll: float,
    focus_line_ratio: float,
) -> float:
    if not block_spans:
        return 0.0

    for start, end, block in block_spans:
        if start <= offset <= end:
            if end <= start:
                ratio = 0.0
            else:
                ratio = (offset - start) / float(end - start)
            raw_target = float(block.top_y + int(block.height * ratio) - int(viewport_height * focus_line_ratio))
            return min(max(raw_target, 0.0), max_scroll)

    if offset < block_spans[0][0]:
        return 0.0
    return max_scroll


def resolve_chapter_start_target(
    chapter: Chapter,
    blocks: list[Block],
    viewport_height: int,
    max_scroll: float,
    chapter_top_margin_ratio: float,
) -> float:
    start_block = blocks[chapter.start_block_index]
    raw_target = float(start_block.top_y - int(viewport_height * chapter_top_margin_ratio))
    return min(max(raw_target, 0.0), max_scroll)


def resolve_chapter_end_target(chapter: Chapter, blocks: list[Block], viewport_height: int, max_scroll: float) -> float:
    end_block = blocks[chapter.end_block_index]
    raw_target = float(end_block.top_y + end_block.height - viewport_height)
    return min(max(raw_target, 0.0), max_scroll)


def collapse_anchors(anchors: list[tuple[float, float]]) -> list[tuple[float, float]]:
    collapsed: list[tuple[float, float]] = []
    for time_value, y_value in anchors:
        if collapsed and abs(collapsed[-1][0] - time_value) < 0.01:
            collapsed[-1] = (time_value, y_value)
        elif collapsed and abs(collapsed[-1][1] - y_value) < 0.5 and abs(collapsed[-1][0] - time_value) < 0.15:
            collapsed[-1] = (time_value, y_value)
        else:
            collapsed.append((time_value, y_value))
    return collapsed


def build_exact_scroll_anchors(
    blocks: list[Block],
    chunk_spans: list[tuple[int, int]],
    chunk_timings: list[ChunkTiming],
    chapters: list[Chapter],
    chapter_pauses: list[ChapterPause],
    document_height: int,
    viewport_height: int,
    focus_line_ratio: float,
    chapter_top_margin_ratio: float,
) -> list[tuple[float, float]]:
    block_spans = build_block_spans(blocks)
    max_scroll = max(0.0, float(document_height - viewport_height))
    first_chunks, last_chunks = build_chapter_chunk_boundaries(chunk_timings)
    pause_by_chapter = {pause.chapter_index: pause for pause in chapter_pauses}

    anchors: list[tuple[float, float]] = [(0.0, 0.0)]
    for chunk_timing, chunk_span in zip(chunk_timings, chunk_spans):
        chapter = chapters[chunk_timing.chapter_index]
        chapter_start_target = resolve_chapter_start_target(
            chapter,
            blocks,
            viewport_height,
            max_scroll,
            chapter_top_margin_ratio,
        )
        chapter_end_target = resolve_chapter_end_target(chapter, blocks, viewport_height, max_scroll)

        chapter_pause = pause_by_chapter.get(chunk_timing.chapter_index)
        if chapter_pause is not None and first_chunks.get(chunk_timing.chapter_index) == chunk_timing.chunk_index:
            previous_chapter = chapters[chapter_pause.previous_chapter_index]
            previous_end_target = resolve_chapter_end_target(previous_chapter, blocks, viewport_height, max_scroll)
            anchors.extend(
                [
                    (chapter_pause.gap_start, previous_end_target),
                    (chapter_pause.end_hold_end, previous_end_target),
                    (chapter_pause.transition_end, chapter_start_target),
                    (chapter_pause.chapter_audio_start, chapter_start_target),
                ]
            )

        start_target = resolve_scroll_target(
            chunk_span[0],
            block_spans,
            viewport_height,
            max_scroll,
            focus_line_ratio,
        )
        end_target = resolve_scroll_target(
            chunk_span[1],
            block_spans,
            viewport_height,
            max_scroll,
            focus_line_ratio,
        )

        if first_chunks.get(chunk_timing.chapter_index) == chunk_timing.chunk_index:
            start_target = chapter_start_target
            end_target = max(end_target, chapter_start_target)

        if last_chunks.get(chunk_timing.chapter_index) == chunk_timing.chunk_index:
            end_target = chapter_end_target

        anchors.append((chunk_timing.start_time, start_target))
        anchors.append((chunk_timing.end_time, end_target))

    if chunk_timings:
        last_chapter = chapters[chunk_timings[-1].chapter_index]
        anchors.append((chunk_timings[-1].end_time, resolve_chapter_end_target(last_chapter, blocks, viewport_height, max_scroll)))

    return collapse_anchors(anchors)


def make_silence(duration: float, sample_rate: int, template_audio: np.ndarray) -> np.ndarray:
    sample_count = max(1, int(round(duration * sample_rate)))
    if template_audio.ndim == 1:
        return np.zeros(sample_count, dtype=template_audio.dtype)
    return np.zeros((sample_count, template_audio.shape[1]), dtype=template_audio.dtype)


def build_chapter_pause_audio(
    segment_groups: dict[int, list[Path]],
    chunk_timings: list[ChunkTiming],
    chapter_pauses: list[ChapterPause],
    output_path: Path,
) -> Path:
    pause_by_chapter = {pause.chapter_index: pause for pause in chapter_pauses}
    inserted_chapter_pauses: set[int] = set()
    audio_segments: list[np.ndarray] = []
    sample_rate: int | None = None
    template_audio: np.ndarray | None = None

    for chunk_timing in chunk_timings:
        chapter_pause = pause_by_chapter.get(chunk_timing.chapter_index)
        if chapter_pause and chunk_timing.chapter_index not in inserted_chapter_pauses:
            if sample_rate is None or template_audio is None:
                raise RuntimeError("Cannot insert chapter pauses before determining the audio format")
            pause_duration = chapter_pause.chapter_audio_start - chapter_pause.gap_start
            audio_segments.append(make_silence(pause_duration, sample_rate, template_audio))
            inserted_chapter_pauses.add(chunk_timing.chapter_index)

        for segment_path in segment_groups[chunk_timing.chunk_index]:
            audio_data, segment_sample_rate = sf.read(segment_path)
            if sample_rate is None:
                sample_rate = segment_sample_rate
            elif segment_sample_rate != sample_rate:
                raise RuntimeError(
                    f"Segment {segment_path} uses sample rate {segment_sample_rate}, expected {sample_rate}"
                )

            template_audio = audio_data
            audio_segments.append(audio_data)

    if not audio_segments or sample_rate is None:
        raise RuntimeError("No audio segments were available to assemble a chapter-paused track")

    combined_audio = np.concatenate(audio_segments, axis=0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, combined_audio, sample_rate)
    return output_path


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


def build_scroll_anchors(
    blocks: list[Block],
    document_height: int,
    viewport_height: int,
    duration: float,
    focus_line_ratio: float,
) -> list[tuple[float, float]]:
    max_scroll = max(0.0, float(document_height - viewport_height))
    anchors: list[tuple[float, float]] = [(0.0, 0.0)]
    for block in blocks:
        target = min(max(float(block.top_y - int(viewport_height * focus_line_ratio)), 0.0), max_scroll)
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
    parser.add_argument("--fps", type=int, default=24, help="Output frames per second")
    parser.add_argument("--font", default="Georgia", help="Document font name")
    parser.add_argument("--paragraph-size", type=int, default=36, help="Paragraph font size")
    parser.add_argument("--heading-size", type=int, default=58, help="Heading font size")
    parser.add_argument("--seed", type=int, default=13, help="Random seed for paper texture")
    parser.add_argument(
        "--kokoro-segment-dir",
        type=Path,
        help="Directory containing Kokoro segment_<chunk>_<part>.wav files to drive scroll timing from real chunk durations",
    )
    parser.add_argument(
        "--focus-line-ratio",
        type=float,
        default=0.62,
        help="Vertical placement of the active reading line as a fraction of the viewport height",
    )
    parser.add_argument(
        "--chapter-top-margin-ratio",
        type=float,
        default=0.16,
        help="Top margin used when settling onto a fresh chapter heading",
    )
    parser.add_argument(
        "--chapter-end-hold",
        type=float,
        default=3.0,
        help="Seconds to hold on the finished chapter page before transitioning to the next chapter",
    )
    parser.add_argument(
        "--chapter-transition",
        type=float,
        default=0.6,
        help="Seconds used for the visual move from the old chapter page to the next chapter heading",
    )
    parser.add_argument(
        "--chapter-start-hold",
        type=float,
        default=2.0,
        help="Seconds to hold on the new chapter heading before audio resumes",
    )
    parser.add_argument(
        "--chapter-audio-output",
        type=Path,
        help="Optional path for the silence-padded chapter audio assembled from existing Kokoro segments",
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
        blocks = parse_blocks(source_text)
        exact_timing_payload = None
        if args.kokoro_segment_dir:
            segment_groups = load_kokoro_segment_groups(args.kokoro_segment_dir)
            chunk_texts = load_kokoro_chunk_texts(source_text)
            ordered_chunk_indices = sorted(segment_groups)
            if len(chunk_texts) != len(ordered_chunk_indices):
                raise RuntimeError(
                    f"Kokoro chunk count ({len(chunk_texts)}) does not match segment group count ({len(ordered_chunk_indices)})"
                )
            chunk_durations = probe_kokoro_chunk_durations(segment_groups)
            block_spans = build_block_spans(blocks)
            chapters = build_chapters(block_spans)
            chunk_spans = locate_chunk_spans(normalize_text(source_text), chunk_texts)
            chunk_timings, chapter_pauses, duration = build_chunk_timeline(
                ordered_chunk_indices,
                chunk_spans,
                chunk_durations,
                chapters,
                args.chapter_end_hold,
                args.chapter_transition,
                args.chapter_start_hold,
            )
            exact_timing_payload = {
                "segment_groups": segment_groups,
                "chunk_spans": chunk_spans,
                "chunk_timings": chunk_timings,
                "chapters": chapters,
                "chapter_pauses": chapter_pauses,
            }
        else:
            duration = probe_audio_duration(args.audio)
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
    render_audio_path = args.audio

    try:
        if exact_timing_payload and exact_timing_payload["chapter_pauses"]:
            render_audio_path = args.chapter_audio_output or (temp_dir_path / "chapter_pause_audio.wav")
            build_chapter_pause_audio(
                exact_timing_payload["segment_groups"],
                exact_timing_payload["chunk_timings"],
                exact_timing_payload["chapter_pauses"],
                render_audio_path,
            )
            duration = probe_audio_duration(render_audio_path)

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
                chunk_spans=exact_timing_payload["chunk_spans"],
                chunk_timings=exact_timing_payload["chunk_timings"],
                chapters=exact_timing_payload["chapters"],
                chapter_pauses=exact_timing_payload["chapter_pauses"],
                document_height=document_height,
                viewport_height=args.height,
                focus_line_ratio=args.focus_line_ratio,
                chapter_top_margin_ratio=args.chapter_top_margin_ratio,
            )
        else:
            anchors = build_scroll_anchors(
                blocks,
                document_height=document_height,
                viewport_height=args.height,
                duration=duration,
                focus_line_ratio=args.focus_line_ratio,
            )
        scroll_expression = build_scroll_expression(anchors, max_scroll=max(0.0, float(document_height - args.height)))
        metadata_path.write_text(
            json.dumps(
                {
                    "duration": duration,
                    "document_height": document_height,
                    "audio_path": str(render_audio_path),
                    "timing_mode": (
                        "kokoro_segments_chapter_paused"
                        if exact_timing_payload and exact_timing_payload["chapter_pauses"]
                        else "kokoro_segments"
                        if exact_timing_payload
                        else "weighted_blocks"
                    ),
                    "focus_line_ratio": args.focus_line_ratio,
                    "chapter_top_margin_ratio": args.chapter_top_margin_ratio,
                    "chapter_end_hold": args.chapter_end_hold,
                    "chapter_transition": args.chapter_transition,
                    "chapter_start_hold": args.chapter_start_hold,
                    "anchors": anchors,
                    "blocks": [asdict(block) for block in blocks],
                    "chapters": [asdict(chapter) for chapter in exact_timing_payload["chapters"]] if exact_timing_payload else [],
                    "chapter_pauses": [asdict(chapter_pause) for chapter_pause in exact_timing_payload["chapter_pauses"]] if exact_timing_payload else [],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        render_video(document_path, render_audio_path, args.output, args.width, args.height, duration, args.fps, scroll_expression)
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