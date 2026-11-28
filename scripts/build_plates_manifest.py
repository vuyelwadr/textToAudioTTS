#!/usr/bin/env python3
"""Build a plates manifest JSON for illustrated autoscroll videos.

Writes ``{plates:[{path, caption, after_text_snippet}]}`` by pairing
``[Illustration...]`` markers with images from a plates directory (HTML
``source.htm`` order when present, else natural filename order).

This helper is intentionally dependency-light (stdlib only) so it can be
run without the video renderer's numpy/soundfile/Pillow stack.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ILLUSTRATION_MARKER_PATTERN = re.compile(r"\[Illustration(?::\s*([^\]]*))?\]", re.IGNORECASE | re.DOTALL)
PLATE_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif"}


def natural_sort_key(value: str) -> list[object]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", value)]


def is_logo_name(name: str) -> bool:
    return "logo" in Path(name).stem.lower()


def collapse_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def parse_illustration_markers(markers_text: str) -> list[dict[str, str]]:
    markers: list[dict[str, str]] = []
    for match in ILLUSTRATION_MARKER_PATTERN.finditer(markers_text):
        caption = collapse_whitespace(match.group(1) or "")
        before = markers_text[: match.start()]
        paragraphs = [
            collapse_whitespace(ILLUSTRATION_MARKER_PATTERN.sub("", part))
            for part in re.split(r"\n\s*\n+", before)
        ]
        paragraphs = [part for part in paragraphs if part]
        # Walk backwards across short dialogue/heading paragraphs (e.g. '"Yes."')
        # so the trailing snippet uniquely anchors the illustration in clean text.
        collected: list[str] = []
        total_len = 0
        for part in reversed(paragraphs):
            collected.append(part)
            total_len += len(part) + (1 if len(collected) > 1 else 0)
            if total_len >= 140:
                break
        snippet = " ".join(reversed(collected))
        if len(snippet) > 240:
            snippet = snippet[-240:]
        markers.append({"caption": caption, "after_text_snippet": snippet})
    return markers


def _normalize_fig_token(token: str) -> str:
    return token.lower().replace(" ", "").replace("–", "-").replace("—", "-")


def extract_fig_keys(text: str) -> set[str]:
    keys: set[str] = set()
    if not text:
        return keys
    lowered = text.lower()
    if "frontispiece" in lowered or "colorchart" in lowered or "colour chart" in lowered or "meaning of the colour" in lowered:
        keys.add("frontispiece")
    list_item_re = r"[0-9]+[a-z]?(?:\s*[-–—]\s*[0-9]+[a-z]?)?"
    for match in re.finditer(
        rf"figs?\.?\s*({list_item_re}(?:\s*(?:,|and|&)\s*{list_item_re})*)",
        text,
        flags=re.IGNORECASE,
    ):
        for part in re.split(r"\s*(?:,|and|&)\s*", match.group(1), flags=re.IGNORECASE):
            token = _normalize_fig_token(part)
            if token:
                keys.add(token)
    for match in re.finditer(r"figs?([0-9]+[a-z]?(?:[-–—][0-9]+[a-z]?)?)", text, flags=re.IGNORECASE):
        keys.add(_normalize_fig_token(match.group(1)))
    for match in re.finditer(r"plate\s*\.?\s*([a-z0-9]+)", text, flags=re.IGNORECASE):
        keys.add(f"plate:{match.group(1).lower()}")
    stem_match = re.fullmatch(r"fig([a-z])", Path(text).stem.lower())
    if stem_match and "/" not in text and " " not in text:
        keys.add(f"plate:{stem_match.group(1)}")
    return keys


def expand_fig_keys(keys: set[str]) -> set[str]:
    expanded = set(keys)
    for key in list(keys):
        if key.startswith("plate:") or key == "frontispiece":
            continue
        range_match = re.fullmatch(r"([0-9]+)[a-z]?-([0-9]+)[a-z]?", key)
        if not range_match:
            continue
        start = int(range_match.group(1))
        end = int(range_match.group(2))
        if end < start or end - start > 20:
            continue
        for value in range(start, end + 1):
            expanded.add(str(value))
    return expanded


_MIXED_PREFIX_PLATE_RE = re.compile(r"^([a-z]{1,4})(\d+)([a-z0-9_-]*)$", re.IGNORECASE)


def _uses_interleaved_plate_numbers(plates: list[Path]) -> bool:
    prefixes: dict[str, tuple[int, int]] = {}
    for path in plates:
        match = _MIXED_PREFIX_PLATE_RE.match(path.stem)
        if not match:
            continue
        prefix = match.group(1).lower()
        number = int(match.group(2))
        if prefix in prefixes:
            lo, hi = prefixes[prefix]
            prefixes[prefix] = (min(lo, number), max(hi, number))
        else:
            prefixes[prefix] = (number, number)
    if len(prefixes) < 2:
        return False
    ranges = list(prefixes.values())
    for i, (lo_a, hi_a) in enumerate(ranges):
        for lo_b, hi_b in ranges[i + 1 :]:
            if lo_a <= hi_b and lo_b <= hi_a:
                return True
    return False


def list_plate_images_from_dir(plates_dir: Path) -> list[Path]:
    plates = [
        path
        for path in plates_dir.iterdir()
        if path.is_file() and path.suffix.lower() in PLATE_IMAGE_EXTENSIONS and not is_logo_name(path.name)
    ]
    if _uses_interleaved_plate_numbers(plates):
        def plate_key(path: Path) -> tuple[object, ...]:
            match = _MIXED_PREFIX_PLATE_RE.match(path.stem)
            if match:
                return (
                    0,
                    int(match.group(2)),
                    natural_sort_key(match.group(3)),
                    match.group(1).lower(),
                    natural_sort_key(path.name),
                )
            return (1, 0, [], "", natural_sort_key(path.name))

        return sorted(plates, key=plate_key)
    return sorted(plates, key=lambda path: natural_sort_key(path.name))


def list_plate_images_from_html(book_dir: Path, plates_dir: Path) -> list[Path] | None:
    for candidate_name in ("source.htm", "source.html"):
        source_path = book_dir / candidate_name
        if source_path.exists():
            break
    else:
        return None

    html = source_path.read_text(encoding="utf-8", errors="ignore")
    srcs = re.findall(r"""<img[^>]+src=["']([^"']+)["']""", html, flags=re.IGNORECASE)
    if not srcs:
        return None

    by_lower_name = {
        path.name.lower(): path
        for path in plates_dir.iterdir()
        if path.is_file() and path.suffix.lower() in PLATE_IMAGE_EXTENSIONS
    }
    ordered: list[Path] = []
    seen: set[Path] = set()
    for src in srcs:
        name = Path(src).name
        if is_logo_name(name):
            continue
        path = by_lower_name.get(name.lower())
        if path is None or path in seen:
            continue
        ordered.append(path)
        seen.add(path)
    return ordered or None


def resolve_plate_images(plates_dir: Path, book_dir: Path | None = None) -> list[Path]:
    search_dir = book_dir or plates_dir.parent
    html_plates = list_plate_images_from_html(search_dir, plates_dir)
    if html_plates:
        return html_plates
    return list_plate_images_from_dir(plates_dir)


def resolve_markers_path(text_path: Path | None) -> Path | None:
    if text_path is None:
        return None
    sibling = text_path.with_name(f"{text_path.stem}_with_illustration_markers.txt")
    return sibling if sibling.exists() else None


def match_plates_to_markers(plates: list[Path], markers: list[dict[str, str]]) -> list[dict[str, str]]:
    usable_markers = [
        marker
        for marker in markers
        if not is_logo_name(marker.get("caption", "")) and "publisher logo" not in marker.get("caption", "").lower()
    ]
    used_marker_indexes: set[int] = set()
    matched: list[dict[str, str]] = []

    for plate in plates:
        plate_keys = expand_fig_keys(extract_fig_keys(plate.stem) | extract_fig_keys(plate.name))
        matched_index: int | None = None
        for index, marker in enumerate(usable_markers):
            if index in used_marker_indexes:
                continue
            marker_keys = expand_fig_keys(extract_fig_keys(marker.get("caption", "")))
            if plate_keys and marker_keys and plate_keys & marker_keys:
                matched_index = index
                break
        if matched_index is None:
            for index, _marker in enumerate(usable_markers):
                if index not in used_marker_indexes:
                    matched_index = index
                    break
        if matched_index is None:
            matched.append({"path": str(plate.resolve()), "caption": "", "after_text_snippet": ""})
            continue

        marker = usable_markers[matched_index]
        used_marker_indexes.add(matched_index)
        if plate_keys:
            expanded_plate_keys = expand_fig_keys(plate_keys)
            for index, other in enumerate(usable_markers):
                if index in used_marker_indexes:
                    continue
                other_keys = expand_fig_keys(extract_fig_keys(other.get("caption", "")))
                if other_keys and other_keys <= expanded_plate_keys:
                    used_marker_indexes.add(index)
        matched.append(
            {
                "path": str(plate.resolve()),
                "caption": marker.get("caption", ""),
                "after_text_snippet": marker.get("after_text_snippet", ""),
            }
        )
    return matched


def build_plates_manifest(
    plates_dir: Path,
    *,
    markers_text: str | None = None,
    markers_path: Path | None = None,
    book_dir: Path | None = None,
) -> dict[str, object]:
    if markers_text is None and markers_path is not None:
        markers_text = markers_path.read_text(encoding="utf-8")
    if markers_text is None:
        raise RuntimeError("markers_text or markers_path is required to build a plates manifest")

    plates = resolve_plate_images(plates_dir, book_dir or plates_dir.parent)
    markers = parse_illustration_markers(markers_text)
    return {"plates": match_plates_to_markers(plates, markers)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build an illustrated-plates manifest JSON")
    parser.add_argument("--plates-dir", required=True, type=Path, help="Directory of plate images")
    parser.add_argument(
        "--markers",
        type=Path,
        help="Markers text containing [Illustration] / [Illustration: caption] blocks",
    )
    parser.add_argument(
        "--text",
        type=Path,
        help="Clean TTS text path; used to locate sibling *_with_illustration_markers.txt",
    )
    parser.add_argument(
        "--book-dir",
        type=Path,
        help="Book folder containing optional source.htm (defaults to plates-dir parent)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output JSON path (default: <plates-dir>/plates_manifest.json)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.plates_dir.exists():
        print(f"Plates directory not found: {args.plates_dir}", file=sys.stderr)
        return 1

    markers_path = args.markers
    if markers_path is None and args.text is not None:
        markers_path = resolve_markers_path(args.text)
    if markers_path is None and args.text is not None and args.text.exists():
        # Allow --text to point at a markers file directly.
        markers_path = args.text
    if markers_path is None or not markers_path.exists():
        print(
            "Provide --markers or --text pointing at / next to a *_with_illustration_markers.txt file",
            file=sys.stderr,
        )
        return 1

    book_dir = args.book_dir
    if book_dir is None:
        book_dir = args.text.parent if args.text is not None else args.plates_dir.parent

    manifest = build_plates_manifest(
        args.plates_dir,
        markers_path=markers_path,
        book_dir=book_dir,
    )
    output_path = args.output or (args.plates_dir / "plates_manifest.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    plate_count = len(manifest["plates"])  # type: ignore[arg-type]
    print(f"Wrote {plate_count} plate(s) to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
