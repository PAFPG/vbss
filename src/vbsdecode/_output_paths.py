from __future__ import annotations

import os
import re
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

from ._decode_types import _DiskDecodeSummary
from .constants import SECTORS_PER_TRACK
from .extended_adf import (
    EXTENDED_ADF_STANDARD_TRACK_TYPE,
    ExtendedAdfTrack,
    build_vbs_track_bytes,
)
from .png_input import FrameSource
from .sequence_analysis import SequenceAnalysisResult

_EXTENDED_ADF_SUFFIX = ".extended.adf"
_OUTPUT_FORMAT_ADF = "adf"
_OUTPUT_FORMAT_EADF_STD = "eadf:std"
_OUTPUT_FORMAT_EADF_EXT = "eadf:ext"
_EADF_OUTPUT_FORMATS = frozenset((_OUTPUT_FORMAT_EADF_STD, _OUTPUT_FORMAT_EADF_EXT))
_VIDEO_SUFFIXES = {".avi", ".mkv", ".mp4", ".mpeg", ".mpg", ".mov", ".wmv"}
_VISUAL_HEADER_DURATION_SECONDS = 4.0
_SPLIT_PADDING_SECONDS = 1.0
_QUARTERBACK_SIGNATURE_LABELS = {
    b"QB": "Quarterback 4 backup",
    b"Qb": "Quarterback 5-6 backup",
}
_LEGACY_QB_BACKUP_DISK_TAG_PATTERN = re.compile(r"\s*\[QB backup disk \d{2}\]\s*$", re.IGNORECASE)
_QUARTERBACK_BACKUP_DISK_TAG_PATTERN = re.compile(
    r"\s*\(Quarterback (?:4|5-6) backup\)\(Disk \d{2}\)\s*$",
    re.IGNORECASE,
)


def _sanitize_output_component(text: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1F]+', "_", text)
    cleaned = " ".join(cleaned.split()).strip(" .")
    return cleaned or "Unknown"


def _sanitize_split_component(text: str) -> str:
    if text.strip().upper().startswith("NDOS"):
        return "NDOS"
    return _sanitize_output_component(text).replace(" ", "_")


def _normalize_dir_tag(dir_tag: str | None) -> str | None:
    if dir_tag is None:
        return None
    trimmed = dir_tag.strip()
    if trimmed.startswith("[") and trimmed.endswith("]"):
        trimmed = trimmed[1:-1].strip()
    if not trimmed:
        return None

    normalized_parts = []
    for raw_part in trimmed.split(","):
        clean_part = _sanitize_output_component(raw_part).replace(" ", ".").strip(".")
        if clean_part and clean_part != "Unknown":
            normalized_parts.append(clean_part)
    if not normalized_parts:
        return None
    return f"[{'.'.join(normalized_parts)}]"


def _normalize_dir_tags(dir_tags: Sequence[str] | None) -> str | None:
    if not dir_tags:
        return None

    normalized_parts: list[str] = []
    for raw_part in dir_tags:
        trimmed = str(raw_part).strip()
        if trimmed.startswith("[") and trimmed.endswith("]"):
            trimmed = trimmed[1:-1].strip()
        if not trimmed:
            continue
        clean_part = _sanitize_output_component(trimmed).replace(" ", "-").strip("-")
        if clean_part and clean_part != "Unknown":
            normalized_parts.append(clean_part)
    if not normalized_parts:
        return None
    return f"[{','.join(normalized_parts)}]"


def _output_suffix(output_path: Path) -> str:
    if output_path.name.lower().endswith(_EXTENDED_ADF_SUFFIX):
        return _EXTENDED_ADF_SUFFIX
    return output_path.suffix


def _output_stem(output_path: Path) -> str:
    suffix = _output_suffix(output_path)
    if not suffix:
        return output_path.name
    return output_path.name[: -len(suffix)]


def _replace_output_suffix(output_path: Path, suffix: str) -> Path:
    return output_path.with_name(f"{_output_stem(output_path)}{suffix}")


def _is_eadf_output_format(output_format: str) -> bool:
    return output_format in _EADF_OUTPUT_FORMATS


def _output_path_for_format(output_path: Path, output_format: str) -> Path:
    if _is_eadf_output_format(output_format):
        return _replace_output_suffix(output_path, _EXTENDED_ADF_SUFFIX)
    return _replace_output_suffix(output_path, ".adf")


def _adf_track_bytes(adf_data: bytes | bytearray, track_nr: int) -> bytes:
    track_size = SECTORS_PER_TRACK * 512
    base_offset = track_nr * track_size
    return bytes(adf_data[base_offset : base_offset + track_size])


def _extended_adf_tracks_from_disk_state(
    raw_tracks_by_track_nr: dict[int, bytes],
    adf_data: bytes | bytearray,
    output_format: str,
) -> tuple[ExtendedAdfTrack, ...]:
    tracks: list[ExtendedAdfTrack] = []
    for track_nr, raw_track in sorted(raw_tracks_by_track_nr.items()):
        if output_format == _OUTPUT_FORMAT_EADF_STD:
            tracks.append(
                ExtendedAdfTrack(
                    track_nr=track_nr,
                    mfm_bytes=_adf_track_bytes(adf_data, track_nr),
                    track_type=EXTENDED_ADF_STANDARD_TRACK_TYPE,
                )
            )
            continue
        tracks.append(ExtendedAdfTrack(track_nr=track_nr, mfm_bytes=build_vbs_track_bytes(raw_track)))
    return tuple(tracks)


def _auto_output_path(input_path: Path, disk_index: int, disk_label: str, output_root: Path | None = None) -> Path:
    label = _sanitize_output_component(disk_label)
    return (
        output_root if output_root is not None else _output_parent_dir(input_path)
    ) / f"{disk_index:03d} - {label}.adf"


def _merge_output_index(input_paths: tuple[Path, ...]) -> str | None:
    if not input_paths:
        return None
    stem = input_paths[0].stem
    prefix, separator, _rest = stem.partition(" - ")
    if separator and prefix.isdigit():
        return prefix
    return None


def _default_vbss_output_dir(input_paths: tuple[Path, ...]) -> Path:
    if not input_paths:
        return Path.cwd() / "adf"
    return _output_parent_dir(input_paths[0]) / "adf"


def _auto_merged_vbs_output_path(
    input_paths: tuple[Path, ...],
    disk_label: str,
    output_root: Path | None = None,
) -> Path:
    label = _sanitize_output_component(disk_label)
    output_name = f"{label}.adf"
    merge_index = _merge_output_index(input_paths)
    if merge_index is not None:
        output_name = f"{merge_index} - {output_name}"
    return (output_root if output_root is not None else _default_vbss_output_dir(input_paths)) / output_name


def _output_path_with_label(output_path: Path, disk_label: str) -> Path:
    label = _sanitize_output_component(disk_label)
    stem = _output_stem(output_path)
    prefix, separator, _rest = stem.partition(" - ")
    stem = f"{prefix} - {label}" if separator and prefix.isdigit() else label
    return output_path.with_name(f"{stem}{_output_suffix(output_path)}")


def _special_disk_type_tag(adf_data: bytes | bytearray) -> str | None:
    if len(adf_data) < 4:
        return None
    signature = bytes(adf_data[:4])
    backup_type = _QUARTERBACK_SIGNATURE_LABELS.get(signature[:2])
    if backup_type is not None and all(48 <= value <= 57 for value in signature[2:4]):
        disk_number = signature[2:4].decode("ascii")
        return f"({backup_type})(Disk {disk_number})"
    return None


def _strip_special_disk_type_tag(label: str) -> str:
    candidate = label.rstrip()
    while True:
        stripped = _LEGACY_QB_BACKUP_DISK_TAG_PATTERN.sub("", candidate).rstrip()
        stripped = _QUARTERBACK_BACKUP_DISK_TAG_PATTERN.sub("", stripped).rstrip()
        if stripped == candidate:
            return candidate
        candidate = stripped


def _append_output_label_tag(label: str, tag: str | None) -> str:
    if not tag:
        return label
    trimmed = label.rstrip()
    if trimmed.endswith(tag):
        return trimmed
    if tag.startswith("("):
        return f"{trimmed} {tag}"
    if trimmed.endswith(("]", ")")):
        return f"{trimmed}{tag}"
    return f"{trimmed} {tag}"


def _output_path_with_bad_sector_suffix(output_path: Path, bad_sectors: int) -> Path:
    if bad_sectors <= 0:
        return output_path
    return output_path.with_name(f"{_output_stem(output_path)} [b {bad_sectors} sect]{_output_suffix(output_path)}")


def _unique_output_path(output_path: Path) -> Path:
    if not output_path.exists():
        return output_path

    candidate_index = 1
    while True:
        candidate = output_path.with_name(
            f"{_output_stem(output_path)} ({candidate_index}){_output_suffix(output_path)}"
        )
        if not candidate.exists():
            return candidate
        candidate_index += 1


def _unique_output_dir(output_dir: Path) -> Path:
    if not output_dir.exists():
        return output_dir

    candidate_index = 1
    while True:
        candidate = output_dir.with_name(f"{output_dir.name} ({candidate_index})")
        if not candidate.exists():
            return candidate
        candidate_index += 1


def _auto_output_dir(input_path: Path, disk_index: int, backup_label: str, output_root: Path | None = None) -> Path:
    label = _sanitize_output_component(backup_label)
    return (output_root if output_root is not None else _output_parent_dir(input_path)) / f"{disk_index:03d} - {label}"


def _output_parent_dir(input_path: Path) -> Path:
    if input_path.suffix.lower() in _VIDEO_SUFFIXES:
        return _split_output_dir(input_path)
    return input_path.parent


def _split_output_dir(input_path: Path, dir_tag: str | None = None) -> Path:
    return input_path.parent / _append_output_label_tag(input_path.stem, _normalize_dir_tag(dir_tag))


def _append_output_dir_tags(output_dir: Path, dir_tags: Sequence[str] | None = None) -> Path:
    normalized_tag = _normalize_dir_tags(dir_tags)
    if not normalized_tag:
        return output_dir
    trimmed = output_dir.name.rstrip()
    if trimmed.endswith(normalized_tag):
        return output_dir.with_name(trimmed)
    separator = "" if not trimmed or trimmed.endswith((" ", "]")) else " "
    return output_dir.with_name(f"{trimmed}{separator}{normalized_tag}")


# Suffixes added after the video stem: " (N)" from _unique_output_dir and "[...]" tag groups.
_VIDEO_OUTPUT_DIR_SUFFIX_PATTERN = re.compile(r"(?: ?\[[^\]]*\]| \(\d+\))*")


def _video_output_root_candidates(input_path: Path) -> tuple[Path, ...]:
    base_name = _split_output_dir(input_path).name
    try:
        entries = list(input_path.parent.iterdir())
    except OSError:
        return ()
    # A sibling video with a longer stem (e.g. "Foo [cr].avi" next to "Foo.avi") owns directories named after it.
    longer_video_stems = tuple(
        path.stem
        for path in entries
        if path.suffix.lower() in _VIDEO_SUFFIXES and path.stem != base_name and path.stem.startswith(base_name)
    )
    return tuple(
        sorted(
            path
            for path in entries
            if path.is_dir()
            and path.name.startswith(base_name)
            and _VIDEO_OUTPUT_DIR_SUFFIX_PATTERN.fullmatch(path.name[len(base_name) :]) is not None
            and not path.name.startswith(longer_video_stems)
        )
    )


def _format_path_choices(paths: Sequence[Path]) -> str:
    return "".join(f"\n  {path}" for path in paths)


def _resolve_auto_inspect_vbss_path(input_path: Path) -> Path:
    output_roots = _video_output_root_candidates(input_path)
    if not output_roots:
        raise ValueError(f"--inspect found no output directory for {input_path.name}; decode the video first")
    if len(output_roots) > 1:
        raise ValueError(
            f"--inspect found {len(output_roots)} output directories for {input_path.name}; "
            f"pass dump.vbss explicitly:{_format_path_choices(output_roots)}"
        )
    vbss_paths = tuple(sorted((output_roots[0] / "vbss").glob("*.vbss")))
    if not vbss_paths:
        raise ValueError(f"--inspect found no .vbss dump in {output_roots[0] / 'vbss'}")
    if len(vbss_paths) > 1:
        raise ValueError(
            f"--inspect found {len(vbss_paths)} backups in {output_roots[0]}; "
            f"pass dump.vbss explicitly:{_format_path_choices(vbss_paths)}"
        )
    return vbss_paths[0]


def _split_output_path(input_path: Path, disk_index: int, disk_label: str, output_root: Path | None = None) -> Path:
    label = _sanitize_split_component(disk_label)
    suffix = input_path.suffix or ".avi"
    return (
        output_root if output_root is not None else _split_output_dir(input_path)
    ) / f"{disk_index:03d}_{label}{suffix}"


def _ffmpeg_copy_executable() -> Path:
    configured = os.environ.get("VBS_FFMPEG")
    if configured:
        return Path(configured)

    for executable_name in ("ffmpeg", "ffmpeg.exe"):
        on_path = shutil.which(executable_name)
        if on_path is not None:
            return Path(on_path)

    return Path("ffmpeg")


FFMPEG_UNAVAILABLE_HINT = (
    "Unavailable: ffmpeg was not found. Install ffmpeg and add it to PATH, "
    "or set VBS_FFMPEG to the ffmpeg executable, then reopen this window."
)


def ffmpeg_copy_available() -> bool:
    """Whether the ffmpeg used for video splitting (``VBS_FFMPEG`` or ``PATH``) can be found."""
    executable = _ffmpeg_copy_executable()
    return executable.is_file() or shutil.which(str(executable)) is not None


def _split_time_range_seconds(source: FrameSource, first_frame: int, last_frame: int) -> tuple[float, float]:
    span_fn = getattr(source, "source_frame_span", None)
    source_fps = getattr(source, "source_fps", None)
    if not callable(span_fn) or not isinstance(source_fps, (int, float)) or source_fps <= 0:
        raise ValueError("video splitting requires a video input with source frame timing")

    start_source_frame, stop_source_frame = span_fn(first_frame, last_frame)
    if stop_source_frame <= start_source_frame:
        raise ValueError(f"invalid split frame span: {first_frame}..{last_frame}")
    return start_source_frame / float(source_fps), stop_source_frame / float(source_fps)


def _split_start_frame(result: SequenceAnalysisResult, summary: _DiskDecodeSummary) -> int:
    candidates: list[int] = []
    sync_frames = getattr(result, "sync_frames", ())
    candidates.extend(frame for frame in sync_frames if isinstance(frame, int))
    header_sync_frame = getattr(getattr(result, "header", None), "sync_frame", None)
    if isinstance(header_sync_frame, int):
        candidates.append(header_sync_frame)
    summary_first_data_frame = getattr(summary, "first_data_frame", None)
    if isinstance(summary_first_data_frame, int):
        candidates.append(summary_first_data_frame)
    else:
        result_first_data_frame = getattr(result, "first_data_frame", None)
        if isinstance(result_first_data_frame, int):
            candidates.append(result_first_data_frame)
        else:
            data_decode_start = getattr(getattr(result, "data_decode", None), "start_frame", None)
            if isinstance(data_decode_start, int):
                candidates.append(data_decode_start)
    if not candidates:
        raise ValueError("could not determine split start frame")
    return min(candidates)


def _split_visual_header_lead_in_seconds(result: SequenceAnalysisResult) -> float:
    header = getattr(result, "header", None)
    if header is None:
        return 0.0
    if getattr(header, "variant", None) == "data-only":
        return 0.0
    return _VISUAL_HEADER_DURATION_SECONDS


def _visual_lead_in_frames(source_fps: float, lead_in_seconds: float) -> int:
    return round(max(0.0, lead_in_seconds) * source_fps)


def _split_video_for_disk(
    source: FrameSource,
    input_path: Path,
    *,
    disk_index: int,
    disk_label: str,
    first_frame: int,
    last_frame: int,
    lead_in_seconds: float = 0.0,
    output_root: Path | None = None,
) -> Path:
    split_output_root = None if output_root is None else output_root / "video"
    output_path = _unique_output_path(
        _split_output_path(input_path, disk_index, disk_label, output_root=split_output_root)
    )
    return export_video_frame_range(
        source,
        input_path,
        output_path,
        first_frame=first_frame,
        last_frame=last_frame,
        lead_in_seconds=lead_in_seconds,
    )


def video_frame_range_command(
    source: FrameSource,
    input_path: Path,
    output_path: Path,
    *,
    first_frame: int,
    last_frame: int,
    lead_in_seconds: float = 0.0,
) -> list[str]:
    """Build the ffmpeg stream-copy command for an inclusive source frame range."""
    start_seconds, stop_seconds = _split_time_range_seconds(source, first_frame, last_frame)
    visual_lead_in = _visual_lead_in_frames(source.source_fps, lead_in_seconds) / source.source_fps
    adjusted_start_seconds = max(0.0, start_seconds - visual_lead_in - _SPLIT_PADDING_SECONDS)
    adjusted_stop_seconds = stop_seconds + _SPLIT_PADDING_SECONDS
    source_duration = getattr(source, "duration_seconds", None)
    if isinstance(source_duration, (int, float)) and source_duration >= stop_seconds:
        adjusted_stop_seconds = min(adjusted_stop_seconds, source_duration)
    half_frame_seconds = 0.5 / source.source_fps
    output_start_seconds = max(0.0, adjusted_start_seconds - half_frame_seconds)
    output_stop_seconds = adjusted_stop_seconds - half_frame_seconds
    seek_seconds = max(0.0, output_start_seconds - 1.0)
    ffmpeg_path = _ffmpeg_copy_executable()
    return [
        str(ffmpeg_path),
        "-copyts",
        "-start_at_zero",
        "-ss",
        f"{seek_seconds:.6f}",
        "-i",
        str(input_path),
        "-ss",
        f"{output_start_seconds:.6f}",
        "-to",
        f"{output_stop_seconds:.6f}",
        "-map",
        "0:v:0",
        "-c",
        "copy",
        "-an",
        str(output_path),
    ]


def export_video_frame_range(
    source: FrameSource,
    input_path: Path,
    output_path: Path,
    *,
    first_frame: int,
    last_frame: int,
    lead_in_seconds: float = 0.0,
) -> Path:
    """Stream-copy frames ``first_frame..last_frame`` with the shared export padding."""
    command = video_frame_range_command(
        source,
        input_path,
        output_path,
        first_frame=first_frame,
        last_frame=last_frame,
        lead_in_seconds=lead_in_seconds,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(command, check=True, capture_output=True, text=True)
    return output_path
