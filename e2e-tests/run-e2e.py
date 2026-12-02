"""End-to-end test runner for VBS decoder.

Each e2e case is declared by a JSON sidecar in ``e2e-tests/fixtures/`` or its
local ``private/`` subdirectory.

The simplest form keeps the historic ``<video-stem>.json`` sidecar next to the
video file. A sidecar may also point at a shared video through ``"video":
"some-file.mkv"`` so multiple JSON cases can exercise the same input with
different decoder arguments.

Each sidecar declares the expected decoder result:

1. ADF MD5 or per-file MD5s for FileSystem fixtures
2. Exact expected quality counts (including known bad-sector fixtures)
3. Optional output assertions such as required log fragments or recognized tracks
4. Explicit decoder arguments and optional timeout override for that fixture
5. Optional host-specific ``total`` and ``sampling`` timing baselines stored inside the same sidecar

Timing is reported on every run. By default, regressions above 5 % are shown as
warnings and regressions at or above 10 % fail the fixture. Pass
``--strict-timing`` to turn any regression above the warn threshold into a hard
failure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
FIXTURES_DIR = SCRIPT_DIR / "fixtures"
PYTHON = REPO_ROOT / ".venv" / "Scripts" / "python.exe"

VIDEO_SUFFIXES = {".avi", ".mkv", ".mp4", ".mpeg", ".mpg", ".mov", ".wmv"}
# Timing thresholds
TIMING_TOLERANCE = 0.05
TIMING_FAIL_THRESHOLD = 0.10

# Default per-fixture timeout in seconds
DEFAULT_TIMEOUT = 120

_VBS_BLOCKS_SUMMARY_RE = re.compile(
    r"VBS Blocks:\s+(\d+)(?:/\d+)?\s+\((\d+)%\)\s+detected"
    r"(?:,\s+\d+\s+\(\d+%\)\s+bad CRC)?(?:,\s+(\d+)\s+\(\d+%\)\s+missed)?"
)
_VBS_CHECKSUMS_SUMMARY_RE = re.compile(r"VBS Block Checksums:\s+(\d+)\s+\((\d+)%\)\s+OK(?:,\s+(\d+)\s+\(\d+%\)\s+bad)?")
_MFM_SECTORS_SUMMARY_RE = re.compile(
    r"MFM Sectors CRC:\s+(\d+)\s+\((\d+)%\)\s+correct"
    r"(?:,\s+(\d+)\s+\(\d+%\)\s+bad)?(?:,\s+(\d+)\s+\(\d+%\)\s+missing)?"
)
_DISK_SECTORS_SUMMARY_RE = re.compile(
    r"Disk Sectors:\s+(\d+)\s+\((\d+)%\)\s+correct"
    r"(?:,\s+(\d+)\s+\(\d+%\)\s+bad)?(?:,\s+(\d+)\s+\(\d+%\)\s+missing)?"
)
_VBS_SLOTS_SAMPLED_RE = re.compile(r"VBS Slots sampled:\s+(\d+)\s+decoded,\s+(\d+)\s+OK,\s+(\d+)\s+bad CRC")
_SAMPLING_PROCESSING_TIME_RE = re.compile(r"Sampling Processing Time:\s+(?:(\d+)h\s+)?(\d+)m\s+(\d+)s\s+(\d+)ms")
_ADFW_ID_RE = re.compile(r"ADF-W ID:\s+.+?\s+\[(\d+(?:\.\d+)?)%\]")
_TOSEC_MATCH_RE = re.compile(r"^\s*TOSEC ID:\s+(?!no match\s*$)(.+?)\s*$", re.MULTILINE)
_BACKUP_HEADER_RE = re.compile(r"Backup header found \([^)]+\):\s*(.+?)\s*$", re.MULTILINE)
_MULTI_DISK_SUMMARY_RE = re.compile(r"Final multi-disk summary \((\d+) disks\):")
_MULTI_DISK_ROW_RE = re.compile(r"\s+(\d{3}):\s+(.+)\s+-\s+(.+)\s*$")
_FRAME_EVENT_RE = re.compile(
    r"^\[(?P<frame>[^,\]]+),\s+(?P<time>(?:\d{2}:)?\d{2}:\d{2}\.\d{3})s(?:,\s+[^\]]+)?\]\s+(?P<message>.+)$"
)

# Quality metric pattern for filesystem (FAST/COMPR) decodes.
_FILES_RESTORED_RE = re.compile(r"Files restored:\s*(\d+)")
_INTERRUPTED_BACKUP_RE = re.compile(r"Backup has been interrupted, stopping\.")
_RECOGNIZED_TRACK_RE = re.compile(
    r"^(?:\[[^\]]+\]\s+)?Track (\d{3}) \(T\d+\.\d\): VBS (?:Blocks|Slots): ",
    re.MULTILINE,
)

# ANSI escape stripper
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_QUALITY_FIELDS = (
    "vbs_ok_blocks",
    "vbs_missed_blocks",
    "vbs_blocks_ok_crc",
    "vbs_blocks_bad_crc",
    "vbs_slots_decoded",
    "vbs_slots_ok",
    "vbs_slots_bad_crc",
    "mfm_crc_ok",
    "mfm_bad_crc",
    "mfm_sectors_missing",
    "disk_sectors_ok",
    "disk_sectors_bad",
    "disk_sectors_missing",
    "disk_sectors_unrecovered",
)

_ANSI_RESET = "\x1b[0m"
_ANSI_COLORS = {
    "ok": "\x1b[32m",
    "warn": "\x1b[33m",
    "fail": "\x1b[31m",
    "title": "\x1b[96m",
    "muted": "\x1b[90m",
}
_WINDOWS_VT_ENABLED: set[int] = set()


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _enable_windows_virtual_terminal(stream) -> bool:
    if os.name != "nt":
        return True
    try:
        fileno = stream.fileno()
    except (AttributeError, OSError, ValueError):
        return False
    if fileno in _WINDOWS_VT_ENABLED:
        return True

    try:
        import ctypes
        import msvcrt

        kernel32 = ctypes.windll.kernel32
        handle = msvcrt.get_osfhandle(fileno)
        mode = ctypes.c_uint()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)) == 0:
            return False
        enabled_mode = mode.value | 0x0004
        if kernel32.SetConsoleMode(handle, enabled_mode) == 0:
            return False
    except (AttributeError, ImportError, OSError):
        return False

    _WINDOWS_VT_ENABLED.add(fileno)
    return True


def _supports_color(stream=None) -> bool:
    stream = sys.stdout if stream is None else stream
    if os.environ.get("NO_COLOR"):
        return False
    if not bool(getattr(stream, "isatty", lambda: False)()):
        return False
    if os.name == "nt":
        return _enable_windows_virtual_terminal(stream)
    return True


def _paint(text: str, role: str, *, stream=None) -> str:
    if not text or not _supports_color(stream):
        return text
    return f"{_ANSI_COLORS[role]}{text}{_ANSI_RESET}"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def discover_fixtures(fixtures_dir: Path = FIXTURES_DIR, name_filters: list[str] | None = None) -> list[Path]:
    if not fixtures_dir.is_dir():
        return []
    fixture_dirs = (fixtures_dir, fixtures_dir / "private")
    fixtures = sorted(
        path
        for fixture_dir in fixture_dirs
        if fixture_dir.is_dir()
        for path in fixture_dir.iterdir()
        if path.suffix.lower() == ".json"
    )
    if not name_filters:
        return fixtures
    lowered_filters = [token.lower() for token in name_filters]
    return [path for path in fixtures if all(token in path.name.lower() for token in lowered_filters)]


def metadata_path_for_video(video_path: Path) -> Path:
    return video_path.with_suffix(".json")


def _current_host_name() -> str:
    return socket.gethostname().lower().replace(" ", "-")


def _resolve_fixture_video_path(metadata_path: Path, metadata: dict[str, object]) -> Path:
    configured_video = metadata.get("video")
    if configured_video is not None:
        if not isinstance(configured_video, str) or not configured_video:
            raise ValueError(f"fixture field 'video' must be a non-empty string: {metadata_path}")
        video_path = (metadata_path.parent / configured_video).resolve()
        if not video_path.is_file() or video_path.suffix.lower() not in VIDEO_SUFFIXES:
            raise FileNotFoundError(f"fixture video not found: {video_path}")
        return video_path

    candidates = [
        metadata_path.with_suffix(suffix)
        for suffix in sorted(VIDEO_SUFFIXES)
        if metadata_path.with_suffix(suffix).is_file()
    ]
    if not candidates:
        raise FileNotFoundError(f"fixture video not found for metadata: {metadata_path}")
    if len(candidates) > 1:
        joined = ", ".join(str(candidate.name) for candidate in candidates)
        raise ValueError(f"fixture metadata matches multiple video files: {metadata_path} -> {joined}")
    return candidates[0]


def fixture_case_name(metadata_path: Path, video_path: Path) -> str:
    return video_path.name if metadata_path.stem == video_path.stem else metadata_path.name


def _normalize_fixture_md5(metadata: dict[str, object], metadata_path: Path) -> None:
    md5 = metadata.get("md5")
    if md5 is None:
        return
    if not isinstance(md5, str):
        raise ValueError(f"fixture md5 must be a string: {metadata_path}")
    metadata["md5"] = md5.lower()

    target_md5 = metadata.get("target_md5")
    if target_md5 is None:
        return
    if not isinstance(target_md5, str):
        raise ValueError(f"fixture target_md5 must be a string: {metadata_path}")
    metadata["target_md5"] = target_md5.lower()


def _count_restored_files(files: dict[str, object]) -> int:
    return sum(Path(path).parts[0] != "vbss" for path in files)


def _normalize_fixture_files(metadata: dict[str, object], metadata_path: Path) -> None:
    files = metadata.get("files")
    if files is None:
        return
    if not isinstance(files, dict):
        raise ValueError(f"fixture files manifest must be an object: {metadata_path}")
    metadata["files"] = {
        str(key): str(value).lower() for key, value in files.items() if Path(str(key)).parts[0] != "vbss"
    }
    metadata.setdefault("files_restored", _count_restored_files(metadata["files"]))


def _validate_fixture_args(metadata: dict[str, object], metadata_path: Path) -> None:
    if "args" not in metadata:
        raise ValueError(f"fixture field 'args' is required: {metadata_path}")
    fixture_args = metadata.get("args")
    if not isinstance(fixture_args, list) or any(not isinstance(arg, str) for arg in fixture_args):
        raise ValueError(f"fixture args must be a JSON array of strings: {metadata_path}")
    metadata["args"] = fixture_args


def _validate_fixture_integer_fields(metadata: dict[str, object], metadata_path: Path) -> None:
    for field in (*_QUALITY_FIELDS, "files_restored"):
        if field in metadata and type(metadata[field]) is not int:
            raise ValueError(f"fixture field {field!r} must be an integer: {metadata_path}")
    for field in _QUALITY_FIELDS:
        for suffix in ("min", "max"):
            bound_field = f"{field}_{suffix}"
            if bound_field in metadata and type(metadata[bound_field]) is not int:
                raise ValueError(f"fixture field {bound_field!r} must be an integer: {metadata_path}")

    for field in ("adfw_similarity_percent", "adfw_similarity_percent_min"):
        value = metadata.get(field)
        if value is not None and not isinstance(value, (int, float)):
            raise ValueError(f"fixture field {field!r} must be numeric: {metadata_path}")


def _validate_fixture_multi_backup(metadata: dict[str, object], metadata_path: Path) -> None:
    multi_backup = metadata.get("multi_backup")
    if multi_backup is None:
        return
    if not isinstance(multi_backup, dict):
        raise ValueError(f"fixture field 'multi_backup' must be an object: {metadata_path}")
    for field in (
        "disk_count",
        "total_vbs_blocks_detected",
        "total_vbs_blocks_missed",
        "total_correct_tracks",
        "total_bad_tracks",
        "total_correct_sectors",
        "total_bad_sectors",
    ):
        if field in multi_backup and type(multi_backup[field]) is not int:
            raise ValueError(f"fixture field 'multi_backup.{field}' must be an integer: {metadata_path}")
    for field in ("labels", "statuses"):
        value = multi_backup.get(field)
        if value is not None and (not isinstance(value, list) or any(not isinstance(item, str) for item in value)):
            raise ValueError(f"fixture field 'multi_backup.{field}' must be a JSON array of strings: {metadata_path}")
    for field in ("gap_video_seconds_max", "gap_video_seconds_min"):
        value = multi_backup.get(field)
        if value is not None and not isinstance(value, (int, float)):
            raise ValueError(f"fixture field 'multi_backup.{field}' must be numeric: {metadata_path}")
    gap_video_seconds = multi_backup.get("gap_video_seconds")
    if gap_video_seconds is not None and (
        not isinstance(gap_video_seconds, list)
        or any(not isinstance(value, (int, float)) for value in gap_video_seconds)
    ):
        raise ValueError(f"fixture field 'multi_backup.gap_video_seconds' must be numeric array: {metadata_path}")


def _normalize_fixture_timings(metadata: dict[str, object], metadata_path: Path) -> None:
    timings = metadata.get("timings")
    if timings is None:
        metadata["timings"] = {}
        return
    if not isinstance(timings, dict):
        raise ValueError(f"fixture field 'timings' must be an object: {metadata_path}")
    normalized_timings: dict[str, dict[str, float]] = {}
    for host_name, host_timings in timings.items():
        if not isinstance(host_name, str) or not host_name:
            raise ValueError(f"fixture field 'timings' keys must be non-empty strings: {metadata_path}")
        if not isinstance(host_timings, dict):
            raise ValueError(f"fixture field 'timings.{host_name}' must be an object: {metadata_path}")
        normalized_host_timings: dict[str, float] = {}
        for metric_name, elapsed in host_timings.items():
            if not isinstance(metric_name, str) or not metric_name:
                raise ValueError(f"fixture field 'timings.{host_name}' keys must be non-empty strings: {metadata_path}")
            if not isinstance(elapsed, (int, float)):
                raise ValueError(f"fixture field 'timings.{host_name}.{metric_name}' must be numeric: {metadata_path}")
            normalized_host_timings[metric_name] = float(elapsed)
        normalized_timings[host_name] = normalized_host_timings
    metadata["timings"] = normalized_timings


def _validate_fixture_string_list_field(metadata: dict[str, object], metadata_path: Path, field: str) -> None:
    values = metadata.get(field)
    if values is not None and (not isinstance(values, list) or any(not isinstance(value, str) for value in values)):
        raise ValueError(f"fixture field {field!r} must be a JSON array of strings: {metadata_path}")


def _validate_recognized_tracks(metadata: dict[str, object], metadata_path: Path) -> None:
    for field in ("recognized_tracks", "allowed_missing_tracks"):
        values = metadata.get(field)
        if values is not None and (not isinstance(values, list) or any(type(value) is not int for value in values)):
            raise ValueError(f"fixture field {field!r} must be a JSON array of integers: {metadata_path}")


def _validate_recognized_track_range(metadata: dict[str, object], metadata_path: Path) -> None:
    recognized_track_range = metadata.get("recognized_track_range")
    if recognized_track_range is None:
        return
    if not isinstance(recognized_track_range, dict):
        raise ValueError(f"fixture field 'recognized_track_range' must be an object: {metadata_path}")
    start = recognized_track_range.get("start")
    count = recognized_track_range.get("count")
    if type(start) is not int or type(count) is not int:
        raise ValueError(f"fixture field 'recognized_track_range' must contain integer start/count: {metadata_path}")


def load_fixture_metadata(fixture_path: Path) -> dict[str, object]:
    metadata_path = fixture_path if fixture_path.suffix.lower() == ".json" else metadata_path_for_video(fixture_path)
    if not metadata_path.is_file():
        raise FileNotFoundError(f"fixture metadata not found: {metadata_path}")

    data = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"fixture metadata must be a JSON object: {metadata_path}")

    metadata = dict(data)
    metadata["_metadata_path"] = str(metadata_path)
    metadata["_video_path"] = str(_resolve_fixture_video_path(metadata_path, metadata))
    _normalize_fixture_md5(metadata, metadata_path)
    _normalize_fixture_files(metadata, metadata_path)
    _validate_fixture_args(metadata, metadata_path)
    _validate_fixture_integer_fields(metadata, metadata_path)
    _validate_fixture_multi_backup(metadata, metadata_path)

    fixture_timeout = metadata.get("timeout")
    if fixture_timeout is not None and not isinstance(fixture_timeout, (int, float)):
        raise ValueError(f"fixture field 'timeout' must be numeric: {metadata_path}")
    _normalize_fixture_timings(metadata, metadata_path)

    interrupted = metadata.get("interrupted")
    if interrupted is not None and not isinstance(interrupted, bool):
        raise ValueError(f"fixture field 'interrupted' must be a boolean: {metadata_path}")

    tosec_match = metadata.get("tosec_match")
    if tosec_match is not None and not isinstance(tosec_match, str):
        raise ValueError(f"fixture field 'tosec_match' must be a string: {metadata_path}")

    timing_disabled = metadata.get("timing_disabled")
    if timing_disabled is not None and not isinstance(timing_disabled, bool):
        raise ValueError(f"fixture field 'timing_disabled' must be a boolean: {metadata_path}")

    for field in ("output_contains", "output_absent"):
        _validate_fixture_string_list_field(metadata, metadata_path, field)
    _validate_fixture_string_list_field(metadata, metadata_path, "backup_names")
    _validate_recognized_tracks(metadata, metadata_path)
    _validate_recognized_track_range(metadata, metadata_path)

    return metadata


def _public_fixture_metadata(metadata: dict[str, object]) -> dict[str, object]:
    return {key: value for key, value in metadata.items() if not key.startswith("_")}


def save_fixture_metadata(metadata: dict[str, object]) -> None:
    metadata_path = Path(str(metadata["_metadata_path"]))
    metadata_path.write_text(
        json.dumps(_public_fixture_metadata(metadata), indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )


def find_output_adfs(video_path: Path) -> list[Path]:
    """Return sorted ADF files that the CLI would have written next to the video."""
    output_dir = artifact_output_dir(video_path)
    if not output_dir.is_dir():
        return []
    return sorted(output_dir.rglob("*.adf"))


def _metadata_error_report_row(name: str, exc: Exception, *, strict_timing: bool) -> dict[str, object]:
    return {
        "name": name,
        "perfect": False,
        "timed_out": False,
        "quality_detail": f"metadata error: {exc}",
        "timing_ok": True,
        "timing_failed": False,
        "timing_strict": strict_timing,
        "timing_status": "NOT RUN",
        "elapsed": 0.0,
        "md5_ok": None,
        "md5_status": "N/A (metadata error)",
    }


def _load_fixture_case(fixture_path: Path) -> tuple[dict[str, object], Path, Path, str]:
    fixture_metadata = load_fixture_metadata(fixture_path)
    video_path = Path(str(fixture_metadata["_video_path"]))
    metadata_path = Path(str(fixture_metadata["_metadata_path"]))
    name = fixture_case_name(metadata_path, video_path)
    return fixture_metadata, video_path, metadata_path, name


def _coerce_console_output(text: str, *, encoding: str | None) -> str:
    target_encoding = encoding or "utf-8"
    return text.encode(target_encoding, errors="replace").decode(target_encoding, errors="replace")


def _ensure_known_repair_mode(fixture_metadata: dict[str, object]) -> None:
    args = list(fixture_metadata.get("args", []))
    for index, arg in enumerate(args[:-1]):
        if arg not in ("--repair-block", "--repair-blocks"):
            continue
        args[index] = "--repair-blocks"
        modes = [mode.strip() for mode in str(args[index + 1]).split(",") if mode.strip()]
        if "known" not in modes:
            modes.append("known")
        args[index + 1] = ",".join(modes)
        fixture_metadata["args"] = args
        return


def _prepare_fixture_baseline_update(fixture_metadata: dict[str, object]) -> None:
    fixture_metadata["timeout"] = 180 if "multi_backup" in fixture_metadata else DEFAULT_TIMEOUT
    fixture_metadata.pop("timing_disabled", None)
    _ensure_known_repair_mode(fixture_metadata)


def _set_artifact_baseline(
    fixture_metadata: dict[str, object],
    video_path: Path,
    *,
    fs_fixture: bool,
) -> None:
    if fs_fixture:
        output_dir = artifact_output_dir(video_path)
        restored_files = find_output_restored_files(video_path)
        fixture_metadata["files"] = {
            path.relative_to(output_dir).as_posix(): hashlib.md5(path.read_bytes()).hexdigest().lower()
            for path in restored_files
        }
        fixture_metadata["files_restored"] = _count_restored_files(fixture_metadata["files"])
        fixture_metadata.pop("md5", None)
        return

    adfs = find_output_adfs(video_path)
    if adfs:
        fixture_metadata["md5"] = compute_md5(adfs)


def _set_recognized_track_baseline(
    fixture_metadata: dict[str, object],
    output: str,
    *,
    interrupted_expected: bool,
) -> None:
    tracks = sorted(parse_recognized_tracks(output))
    fixture_metadata.pop("recognized_tracks", None)
    fixture_metadata.pop("recognized_track_range", None)
    if not tracks:
        return
    expected_tracks = set(range(tracks[0], tracks[-1] + 1))
    fixture_metadata["recognized_track_range"] = {"start": tracks[0], "count": len(expected_tracks)}
    if interrupted_expected:
        allowed_missing_tracks = sorted(expected_tracks - set(tracks))
        if allowed_missing_tracks:
            fixture_metadata["allowed_missing_tracks"] = allowed_missing_tracks
        else:
            fixture_metadata.pop("allowed_missing_tracks", None)


def _set_semantic_output_baseline(
    fixture_metadata: dict[str, object],
    output: str,
    *,
    interrupted_expected: bool,
) -> None:
    fixture_metadata.pop("sampling_processing_time_max_seconds", None)

    adfw_similarity = parse_adfw_similarity_percent(output)
    fixture_metadata.pop("adfw_similarity_percent_min", None)
    if adfw_similarity is None:
        fixture_metadata.pop("adfw_similarity_percent", None)
    else:
        fixture_metadata["adfw_similarity_percent"] = adfw_similarity

    backup_names = parse_backup_names(output)
    if backup_names:
        fixture_metadata["backup_names"] = backup_names
    else:
        fixture_metadata.pop("backup_names", None)

    tosec_match = parse_tosec_match(output)
    if tosec_match is None:
        fixture_metadata.pop("tosec_match", None)
    else:
        fixture_metadata["tosec_match"] = tosec_match

    _set_recognized_track_baseline(
        fixture_metadata,
        output,
        interrupted_expected=interrupted_expected,
    )
    output_contains = [
        fragment
        for fragment in fixture_metadata.get("output_contains", [])
        if "Backup header found" not in fragment and not fragment.startswith("VBS Slots sampled:")
    ]
    if output_contains:
        fixture_metadata["output_contains"] = output_contains
    else:
        fixture_metadata.pop("output_contains", None)


def _set_regular_quality_baseline(fixture_metadata: dict[str, object], output: str) -> bool:
    quality = parse_quality(output)
    for field in _QUALITY_FIELDS:
        fixture_metadata.pop(f"{field}_min", None)
        fixture_metadata.pop(f"{field}_max", None)
        value = quality.get(field, -1)
        if value >= 0:
            fixture_metadata[field] = value
        else:
            fixture_metadata.pop(field, None)
    return quality_is_perfect(quality)


def _set_multi_backup_baseline(fixture_metadata: dict[str, object], output: str) -> bool:
    summary = parse_multi_backup_summary(output)
    if summary is None:
        return False
    fields = (
        "disk_count",
        "labels",
        "statuses",
        "total_vbs_blocks_detected",
        "total_vbs_blocks_missed",
        "total_correct_tracks",
        "total_bad_tracks",
        "total_correct_sectors",
        "total_bad_sectors",
    )
    multi_backup = {field: summary[field] for field in fields if field in summary}
    multi_backup["gap_video_seconds"] = [round(value, 3) for value in parse_multi_backup_gap_video_seconds(output)]
    fixture_metadata["multi_backup"] = multi_backup
    return all(
        int(summary.get(field, -1)) == 0
        for field in ("total_vbs_blocks_missed", "total_bad_tracks", "total_bad_sectors")
    )


def _set_output_guard_baseline(
    fixture_metadata: dict[str, object],
    *,
    interrupted_expected: bool,
    perfect: bool,
) -> None:
    if interrupted_expected:
        fixture_metadata.pop("output_absent", None)
        return
    output_absent = [] if fixture_metadata.get("allowed_missing_tracks") else ["Tracks missing:"]
    if perfect:
        output_absent[:0] = ["Bad sector list:", "Missing full data frames:"]
    if output_absent:
        fixture_metadata["output_absent"] = output_absent
    else:
        fixture_metadata.pop("output_absent", None)


def _update_fixture_baseline(
    output: str,
    fixture_metadata: dict[str, object],
    video_path: Path,
    *,
    fs_fixture: bool,
    interrupted_expected: bool,
) -> None:
    _set_artifact_baseline(fixture_metadata, video_path, fs_fixture=fs_fixture)
    if fs_fixture:
        perfect = filesystem_quality_is_perfect(output, timed_out=False)
    elif "multi_backup" in fixture_metadata:
        perfect = _set_multi_backup_baseline(fixture_metadata, output)
    else:
        perfect = _set_regular_quality_baseline(fixture_metadata, output)
    _set_semantic_output_baseline(
        fixture_metadata,
        output,
        interrupted_expected=interrupted_expected,
    )
    _set_output_guard_baseline(fixture_metadata, interrupted_expected=interrupted_expected, perfect=perfect)


def _process_fixture(
    *,
    fixture_metadata: dict[str, object],
    video_path: Path,
    name: str,
    strict_timing: bool,
    update_baselines: bool,
    timeout_default: float,
    host_name: str,
    executable: Path | None = None,
    report_timing_only: bool = False,
) -> dict[str, object]:
    fs_fixture = "files" in fixture_metadata
    interrupted_expected = bool(fixture_metadata.get("interrupted", False))
    if update_baselines:
        _prepare_fixture_baseline_update(fixture_metadata)
    fixture_timeout = float(fixture_metadata.get("timeout", timeout_default))

    if (output_dir := artifact_output_dir(video_path)).is_dir():
        if fs_fixture:
            shutil.rmtree(output_dir)
        else:
            for old_adf in output_dir.glob("*.adf"):
                old_adf.unlink()

    timed_out = False
    try:
        output, elapsed = run_decoder(
            video_path,
            timeout=fixture_timeout,
            fixture_metadata=fixture_metadata,
            executable=executable,
        )
    except subprocess.TimeoutExpired:
        timed_out = True
        elapsed = fixture_timeout
        output = f"TIMEOUT after {fixture_timeout:.0f}s"
        print(f"  TIMEOUT after {fixture_timeout:.0f}s")
    print(_coerce_console_output(output.strip(), encoding=getattr(sys.stdout, "encoding", None)))

    if update_baselines and not timed_out:
        _update_fixture_baseline(
            output,
            fixture_metadata,
            video_path,
            fs_fixture=fs_fixture,
            interrupted_expected=interrupted_expected,
        )

    perfect, quality_detail_str = _evaluate_fixture_quality(
        output,
        fixture_metadata,
        video_path,
        fs_fixture=fs_fixture,
        interrupted_expected=interrupted_expected,
        timed_out=timed_out,
    )
    timing_measurements = {"total": elapsed}
    if (sampling_elapsed := parse_sampling_processing_time(output)) is not None:
        timing_measurements["sampling"] = sampling_elapsed
    timing_ok, timing_failed, timing_status = _evaluate_fixture_timing(
        fixture_metadata,
        timing_measurements,
        host_name=host_name,
        strict_timing=strict_timing,
        update_baselines=update_baselines and not timed_out,
    )
    md5_status, md5_ok = _evaluate_fixture_md5(output, fixture_metadata, video_path, fs_fixture=fs_fixture)
    target = None if fs_fixture else _evaluate_fixture_target(fixture_metadata, video_path)

    return {
        "target_status": None if target is None else target[0],
        "target_reached": None if target is None else target[1],
        "name": name,
        "perfect": perfect,
        "timed_out": timed_out,
        "quality_detail": quality_detail_str,
        "timing_ok": timing_ok,
        "timing_failed": timing_failed and not report_timing_only,
        "timing_strict": strict_timing,
        "timing_status": timing_status,
        "elapsed": elapsed,
        "md5_ok": md5_ok,
        "md5_status": md5_status,
    }


def _evaluate_fixture_quality(
    output: str,
    fixture_metadata: dict[str, object],
    video_path: Path,
    *,
    fs_fixture: bool,
    interrupted_expected: bool,
    timed_out: bool,
) -> tuple[bool, str]:
    if "multi_backup" in fixture_metadata:
        return _evaluate_fixture_multi_backup(output, fixture_metadata, timed_out=timed_out)

    if fs_fixture:
        files_restored = parse_filesystem_quality(output)
        expected_files_restored = fixture_metadata.get("files_restored")
        filesystem_mismatches: list[str] = []
        if expected_files_restored is not None and files_restored != expected_files_restored:
            filesystem_mismatches.append(f"files_restored={files_restored} expected {expected_files_restored}")
        output_mismatches = _output_mismatches(output, fixture_metadata)
        perfect = (not timed_out) and files_restored is not None and not filesystem_mismatches and not output_mismatches
        quality_detail_str = f"files={files_restored}" if not timed_out else "no output"
        if filesystem_mismatches:
            quality_detail_str += " expected " + "; ".join(filesystem_mismatches)
        if output_mismatches:
            quality_detail_str += " expected " + "; ".join(output_mismatches)
        return perfect, quality_detail_str

    quality = parse_quality(output)
    mismatches = _quality_mismatches(quality, fixture_metadata)
    mismatches.extend(_output_mismatches(output, fixture_metadata))
    interrupted = interruption_detected(output)
    if interrupted_expected:
        partial_output_written = bool(find_output_adfs(video_path))
        perfect = (not timed_out) and interrupted and partial_output_written and not mismatches
        quality_detail_str = (
            f"interrupted={interrupted} partial_adf={partial_output_written} {_quality_detail(quality)}"
        )
    else:
        if interrupted:
            mismatches.append("interrupted=True expected False")
        perfect = (not timed_out) and not mismatches
        quality_detail_str = _quality_detail(quality)
    if mismatches:
        quality_detail_str += " expected " + "; ".join(mismatches)
    return perfect, quality_detail_str


def _evaluate_fixture_multi_backup(
    output: str,
    fixture_metadata: dict[str, object],
    *,
    timed_out: bool,
) -> tuple[bool, str]:
    multi_backup = fixture_metadata.get("multi_backup")
    if not isinstance(multi_backup, dict):
        return False, "multi_backup metadata invalid"

    summary = parse_multi_backup_summary(output)
    mismatches = _output_mismatches(output, fixture_metadata)
    mismatches.extend(_multi_backup_summary_mismatches(summary, multi_backup))

    gaps = parse_multi_backup_gap_video_seconds(output)
    mismatches.extend(_multi_backup_gap_mismatches(gaps, multi_backup))

    interrupted = interruption_detected(output)
    if interrupted:
        mismatches.append("interrupted=True expected False")

    perfect = (not timed_out) and not mismatches
    if summary is None:
        quality_detail_str = "multi=missing"
    else:
        quality_detail_str = (
            f"multi={summary.get('disk_count')} disks "
            f"tracks={summary.get('total_correct_tracks')}/{summary.get('total_bad_tracks')} "
            f"sectors={summary.get('total_correct_sectors')}/{summary.get('total_bad_sectors')}"
        )
    if gaps:
        quality_detail_str += " gaps=" + ",".join(f"{gap:.3f}s" for gap in gaps)
    if mismatches:
        quality_detail_str += " expected " + "; ".join(mismatches)
    return perfect, quality_detail_str


def _multi_backup_summary_mismatches(summary: dict[str, object] | None, multi_backup: dict[str, object]) -> list[str]:
    if summary is None:
        return ["missing final multi-disk summary"]

    mismatches: list[str] = []
    for field in (
        "disk_count",
        "total_vbs_blocks_detected",
        "total_vbs_blocks_missed",
        "total_correct_tracks",
        "total_bad_tracks",
        "total_correct_sectors",
        "total_bad_sectors",
    ):
        expected = multi_backup.get(field)
        if expected is not None and summary.get(field) != expected:
            mismatches.append(f"{field}={summary.get(field)} expected {expected}")
    for field in ("labels", "statuses"):
        expected = multi_backup.get(field)
        if expected is not None and summary.get(field) != expected:
            mismatches.append(f"{field}={summary.get(field)} expected {expected}")
    return mismatches


def _multi_backup_gap_mismatches(gaps: list[float], multi_backup: dict[str, object]) -> list[str]:
    mismatches: list[str] = []
    disk_count = multi_backup.get("disk_count")
    expected_gap_count = int(disk_count) - 1 if type(disk_count) is int else None
    if expected_gap_count is not None and len(gaps) != expected_gap_count:
        mismatches.append(f"gap_count={len(gaps)} expected {expected_gap_count}")

    gap_max = multi_backup.get("gap_video_seconds_max")
    if gap_max is not None:
        if not gaps:
            mismatches.append("missing gap video timing")
        elif max(gaps) > float(gap_max):
            mismatches.append(f"gap_video_seconds={max(gaps):.3f}s max {float(gap_max):.3f}s")

    gap_min = multi_backup.get("gap_video_seconds_min")
    if gap_min is not None and gaps and min(gaps) < float(gap_min):
        mismatches.append(f"gap_video_seconds={min(gaps):.3f}s min {float(gap_min):.3f}s")
    expected_gaps = multi_backup.get("gap_video_seconds")
    rounded_gaps = [round(value, 3) for value in gaps]
    if isinstance(expected_gaps, list) and rounded_gaps != [round(float(value), 3) for value in expected_gaps]:
        mismatches.append(f"gap_video_seconds={gaps!r} expected {expected_gaps!r}")
    return mismatches


def _evaluate_fixture_timing(
    fixture_metadata: dict[str, object],
    measurements: dict[str, float],
    *,
    host_name: str,
    strict_timing: bool,
    update_baselines: bool,
) -> tuple[bool, bool, str]:
    if fixture_metadata.get("timing_disabled") is True:
        return True, False, "DISABLED"

    timings = dict(fixture_metadata.get("timings", {}))
    host_baseline = timings.get(host_name)
    if host_baseline is None or update_baselines:
        timings[host_name] = dict(measurements)
        fixture_metadata["timings"] = timings
        save_fixture_metadata(fixture_metadata)
        timing_status = "NEW BASELINE" if host_baseline is None else "BASELINE UPDATED"
        return True, False, timing_status

    if not isinstance(host_baseline, dict):
        raise ValueError(f"fixture field 'timings.{host_name}' must be an object")
    new_metrics = {name: elapsed for name, elapsed in measurements.items() if name not in host_baseline}
    if new_metrics:
        host_baseline = {**host_baseline, **new_metrics}
        timings[host_name] = host_baseline
        fixture_metadata["timings"] = timings
        save_fixture_metadata(fixture_metadata)

    timing_ok = True
    timing_failed = False
    status_parts = [f"{metric_name} NEW BASELINE" for metric_name in new_metrics]
    fail_threshold = TIMING_TOLERANCE if strict_timing else TIMING_FAIL_THRESHOLD
    for metric_name, baseline in host_baseline.items():
        if metric_name in new_metrics:
            continue
        elapsed = measurements.get(metric_name)
        if elapsed is None:
            timing_ok = False
            timing_failed = True
            status_parts.append(f"{metric_name} missing")
            continue
        ratio = elapsed / baseline
        pct_diff = (ratio - 1.0) * 100.0
        timing_ok = timing_ok and ratio <= (1.0 + TIMING_TOLERANCE)
        timing_failed = timing_failed or ratio >= (1.0 + fail_threshold)
        status_parts.append(f"{metric_name} {elapsed:.1f}s vs {baseline:.1f}s ({pct_diff:+.1f}%)")
    return timing_ok, timing_failed, "; ".join(status_parts)


def _evaluate_fixture_md5(
    output: str,
    fixture_metadata: dict[str, object],
    video_path: Path,
    *,
    fs_fixture: bool,
) -> tuple[str, bool | None]:
    if fs_fixture:
        md5_status, md5_ok, file_mismatches = verify_restored_files(video_path, fixture_metadata)
        if file_mismatches:
            for mismatch in file_mismatches:
                print(f"  MD5 mismatch: {mismatch}")
        return md5_status, md5_ok

    adfs = find_output_adfs(video_path)
    actual_md5 = compute_md5(adfs) if adfs else None
    exp_md5 = fixture_metadata.get("md5")
    if exp_md5 is None:
        return "N/A (no md5 in metadata)", None
    if actual_md5 is None:
        return f"FAIL (no ADF output found; expected {exp_md5})", False
    md5_ok = actual_md5 == exp_md5
    md5_status = f"OK  ({actual_md5})" if md5_ok else f"FAIL (got {actual_md5}, expected {exp_md5})"
    return md5_status, md5_ok


def _evaluate_fixture_target(fixture_metadata: dict[str, object], video_path: Path) -> tuple[str, bool] | None:
    """Report progress towards an informational ``target_md5`` (for example a TOSEC checksum).

    The target never affects the fixture result; ``md5`` stays the regression baseline.
    """
    target_md5 = fixture_metadata.get("target_md5")
    if target_md5 is None:
        return None
    adfs = find_output_adfs(video_path)
    actual_md5 = compute_md5(adfs) if adfs else None
    if actual_md5 == target_md5:
        return f"REACHED ({target_md5})", True
    return f"NOT YET (got {actual_md5}, target {target_md5})", False


def find_output_restored_files(video_path: Path) -> list[Path]:
    """Return all recursively restored files for filesystem (FAST/COMPR) fixtures.

    The CLI writes restored files into a sub-directory tree inside the output
    directory. Exclude generated dumps and CLI logs from the MD5 manifest.
    """
    output_dir = artifact_output_dir(video_path)
    if not output_dir.is_dir():
        return []
    return sorted(
        path
        for path in output_dir.rglob("*")
        if path.is_file() and path.suffix.lower() != ".log" and path.relative_to(output_dir).parts[0] != "vbss"
    )


def verify_restored_files(video_path: Path, fixture_metadata: dict[str, object]) -> tuple[str, bool, list[str]]:
    """Compare each restored file against the manifest.

    Returns ``(status_string, all_ok, list_of_mismatches)``.
    ``all_ok`` is True when every expected file is present and matches its MD5.
    """
    manifest = fixture_metadata.get("files")
    if manifest is None:
        return "N/A (no files metadata)", None, []
    manifest = {path: checksum for path, checksum in manifest.items() if Path(path).parts[0] != "vbss"}

    output_dir = artifact_output_dir(video_path)
    mismatches: list[str] = []
    for rel_path, expected_md5_hex in sorted(manifest.items()):
        full_path = output_dir / rel_path
        if not full_path.is_file():
            mismatches.append(f"MISSING {rel_path}")
            continue
        actual = hashlib.md5(full_path.read_bytes()).hexdigest().lower()
        if actual != expected_md5_hex:
            mismatches.append(f"BAD {rel_path} (got {actual}, expected {expected_md5_hex})")

    if mismatches:
        return f"FAIL ({len(mismatches)} file(s) wrong)", False, mismatches
    return f"OK  ({len(manifest)} files verified)", True, []


def interruption_detected(output: str) -> bool:
    return bool(_INTERRUPTED_BACKUP_RE.search(output))


def artifact_output_dir(video_path: Path) -> Path:
    return video_path.parent / video_path.stem


def cleanup_fixture_artifacts(video_path: Path) -> None:
    output_dir = artifact_output_dir(video_path)
    if output_dir.is_dir():
        last_error: PermissionError | None = None
        for _ in range(10):
            try:
                shutil.rmtree(output_dir)
                return
            except PermissionError as exc:
                last_error = exc
                time.sleep(0.1)
        if last_error is not None:
            print(f"Warning: could not remove fixture artifacts at {output_dir}: {last_error}", file=sys.stderr)


def compute_md5(paths: list[Path]) -> str:
    """MD5 over concatenated file bytes (sorted by path for determinism)."""
    h = hashlib.md5()
    for p in sorted(paths):
        h.update(p.read_bytes())
    return h.hexdigest().lower()


def parse_quality(output: str) -> dict[str, int]:
    result: dict[str, int] = {field: -1 for field in _QUALITY_FIELDS}
    result.update(
        {
            "blocks_detected_pct": -1,
            "blocks_missed": -1,
            "correct_sectors_pct": -1,
            "bad_sectors": -1,
        }
    )

    blocks_summary = _VBS_BLOCKS_SUMMARY_RE.search(output)
    if blocks_summary is not None:
        result["vbs_ok_blocks"] = int(blocks_summary.group(1))
        result["blocks_detected_pct"] = int(blocks_summary.group(2))
        if blocks_summary.group(3) is not None:
            result["vbs_missed_blocks"] = int(blocks_summary.group(3))
        else:
            result["vbs_missed_blocks"] = 0
        result["blocks_missed"] = result["vbs_missed_blocks"]

    checksums_summary = _VBS_CHECKSUMS_SUMMARY_RE.search(output)
    if checksums_summary is not None:
        result["vbs_blocks_ok_crc"] = int(checksums_summary.group(1))
        if checksums_summary.group(3) is not None:
            result["vbs_blocks_bad_crc"] = int(checksums_summary.group(3))
        else:
            result["vbs_blocks_bad_crc"] = 0

    mfm_summary = _MFM_SECTORS_SUMMARY_RE.search(output)
    if mfm_summary is not None:
        result["mfm_crc_ok"] = int(mfm_summary.group(1))
        if mfm_summary.group(3) is not None:
            result["mfm_bad_crc"] = int(mfm_summary.group(3))
        else:
            result["mfm_bad_crc"] = 0
        if mfm_summary.group(4) is not None:
            result["mfm_sectors_missing"] = int(mfm_summary.group(4))
        else:
            result["mfm_sectors_missing"] = 0

    sectors_summary = _DISK_SECTORS_SUMMARY_RE.search(output)
    if sectors_summary is not None:
        result["disk_sectors_ok"] = int(sectors_summary.group(1))
        result["correct_sectors_pct"] = int(sectors_summary.group(2))
        if sectors_summary.group(3) is not None:
            result["disk_sectors_bad"] = int(sectors_summary.group(3))
        else:
            result["disk_sectors_bad"] = 0
        if sectors_summary.group(4) is not None:
            result["disk_sectors_missing"] = int(sectors_summary.group(4))
        else:
            result["disk_sectors_missing"] = 0
        result["disk_sectors_unrecovered"] = result["disk_sectors_bad"] + result["disk_sectors_missing"]
        result["bad_sectors"] = result["disk_sectors_bad"]

    slots_summary = _VBS_SLOTS_SAMPLED_RE.search(output)
    if slots_summary is not None:
        result["vbs_slots_decoded"] = int(slots_summary.group(1))
        result["vbs_slots_ok"] = int(slots_summary.group(2))
        result["vbs_slots_bad_crc"] = int(slots_summary.group(3))

    return result


def _parse_video_timestamp_seconds(timestamp: str) -> float:
    parts = timestamp.split(":")
    if len(parts) == 2:
        hours = 0
        minutes_text, seconds_text = parts
    else:
        hours = int(parts[0])
        minutes_text, seconds_text = parts[1:]
    return hours * 3600 + int(minutes_text) * 60 + float(seconds_text)


def parse_multi_backup_summary(output: str) -> dict[str, object] | None:
    lines = output.splitlines()
    for index, line in enumerate(lines):
        summary_match = _MULTI_DISK_SUMMARY_RE.search(line)
        if summary_match is None:
            continue

        summary: dict[str, object] = {"disk_count": int(summary_match.group(1)), "labels": [], "statuses": []}
        for summary_line in lines[index + 1 :]:
            row_match = _MULTI_DISK_ROW_RE.match(summary_line)
            if row_match is not None:
                labels = summary["labels"]
                statuses = summary["statuses"]
                if isinstance(labels, list) and isinstance(statuses, list):
                    labels.append(row_match.group(2).strip())
                    statuses.append(row_match.group(3).strip())
                continue
            if not summary_line.strip():
                continue
            if ":" not in summary_line:
                break
            label, value_text = summary_line.strip().split(":", 1)
            first_number_match = re.search(r"\d+", value_text)
            if first_number_match is not None:
                key = label.lower().replace(" ", "_")
                summary[key] = int(first_number_match.group(0))
        return summary
    return None


def parse_multi_backup_gap_video_seconds(output: str) -> list[float]:
    gaps: list[float] = []
    last_sampling_finished: float | None = None
    for line in output.splitlines():
        match = _FRAME_EVENT_RE.match(_ANSI_RE.sub("", line))
        if match is None:
            continue
        message = match.group("message")
        video_seconds = _parse_video_timestamp_seconds(match.group("time"))
        if "Sampling VBS Blocks from video finished" in message:
            last_sampling_finished = video_seconds
        elif "Backup header found" in message and last_sampling_finished is not None:
            gap_seconds = video_seconds - last_sampling_finished
            if gap_seconds >= 0:
                gaps.append(gap_seconds)
            last_sampling_finished = None
    return gaps


def parse_sampling_processing_time(output: str) -> float | None:
    matches = list(_SAMPLING_PROCESSING_TIME_RE.finditer(output))
    if not matches:
        return None
    durations = []
    for match in matches:
        hours = int(match.group(1) or 0)
        minutes = int(match.group(2))
        seconds = int(match.group(3))
        milliseconds = int(match.group(4))
        durations.append(hours * 3600 + minutes * 60 + seconds + milliseconds / 1000)
    return max(durations)


def parse_adfw_similarity_percent(output: str) -> float | None:
    match = _ADFW_ID_RE.search(output)
    if match is None:
        return None
    return float(match.group(1))


def parse_tosec_match(output: str) -> str | None:
    match = _TOSEC_MATCH_RE.search(output)
    return match.group(1) if match is not None else None


def parse_backup_names(output: str) -> list[str]:
    return list(dict.fromkeys(match.group(1) for match in _BACKUP_HEADER_RE.finditer(output)))


def parse_recognized_tracks(output: str) -> set[int]:
    return {int(match.group(1)) for match in _RECOGNIZED_TRACK_RE.finditer(output)}


def _expected_recognized_tracks(fixture_metadata: dict[str, object]) -> set[int] | None:
    recognized_tracks = fixture_metadata.get("recognized_tracks")
    if isinstance(recognized_tracks, list):
        return {int(value) for value in recognized_tracks}

    recognized_track_range = fixture_metadata.get("recognized_track_range")
    if not isinstance(recognized_track_range, dict):
        return None
    start = int(recognized_track_range["start"])
    count = int(recognized_track_range["count"])
    return set(range(start, start + count))


def _identification_mismatches(output: str, fixture_metadata: dict[str, object]) -> list[str]:
    mismatches: list[str] = []
    adfw_similarity = parse_adfw_similarity_percent(output)
    expected_adfw_similarity = fixture_metadata.get("adfw_similarity_percent")
    if expected_adfw_similarity is not None:
        if adfw_similarity is None:
            mismatches.append("missing ADF-W similarity")
        elif adfw_similarity != float(expected_adfw_similarity):
            mismatches.append(
                f"adfw_similarity_percent={adfw_similarity:.1f} expected {float(expected_adfw_similarity):.1f}"
            )

    adfw_similarity_min = fixture_metadata.get("adfw_similarity_percent_min")
    if adfw_similarity_min is not None:
        if adfw_similarity is None:
            mismatches.append("missing ADF-W similarity")
        elif adfw_similarity < float(adfw_similarity_min):
            mismatches.append(f"adfw_similarity_percent={adfw_similarity:.1f} min {float(adfw_similarity_min):.1f}")

    expected_tosec_match = fixture_metadata.get("tosec_match")
    if expected_tosec_match is not None:
        actual_tosec_match = parse_tosec_match(output)
        if actual_tosec_match != expected_tosec_match:
            mismatches.append(f"tosec_match={actual_tosec_match!r} expected {expected_tosec_match!r}")

    expected_backup_names = fixture_metadata.get("backup_names")
    if isinstance(expected_backup_names, list):
        actual_backup_names = parse_backup_names(output)
        if actual_backup_names != expected_backup_names:
            mismatches.append(f"backup_names={actual_backup_names!r} expected {expected_backup_names!r}")
    return mismatches


def _output_mismatches(output: str, fixture_metadata: dict[str, object]) -> list[str]:
    mismatches: list[str] = []

    for fragment in fixture_metadata.get("output_contains", []):
        if fragment not in output:
            mismatches.append(f"missing output fragment: {fragment!r}")

    for fragment in fixture_metadata.get("output_absent", []):
        if fragment in output:
            mismatches.append(f"unexpected output fragment: {fragment!r}")

    expected_tracks = _expected_recognized_tracks(fixture_metadata)
    if expected_tracks is not None:
        actual_tracks = parse_recognized_tracks(output)
        allowed_missing_tracks = {int(value) for value in fixture_metadata.get("allowed_missing_tracks", [])}
        missing = expected_tracks - actual_tracks
        extra = actual_tracks - expected_tracks
        if missing - allowed_missing_tracks or extra:
            details: list[str] = []
            if missing:
                details.append(f"missing={sorted(missing)[:8]}")
            if extra:
                details.append(f"extra={sorted(extra)[:8]}")
            mismatches.append("recognized_tracks mismatch" + (f" ({'; '.join(details)})" if details else ""))

    mismatches.extend(_identification_mismatches(output, fixture_metadata))

    return mismatches


def quality_is_perfect(q: dict[str, int]) -> bool:
    return (
        q.get("vbs_missed_blocks") == 0
        and q.get("vbs_blocks_bad_crc", 0) in (-1, 0)
        and q.get("mfm_bad_crc", 0) in (-1, 0)
        and q.get("mfm_sectors_missing", 0) in (-1, 0)
        and q.get("disk_sectors_bad", 0) in (-1, 0)
        and q.get("disk_sectors_missing", 0) in (-1, 0)
    )


def parse_filesystem_quality(output: str) -> int | None:
    """Return the number of restored files reported in FAST/COMPR CLI output, or None."""
    m = _FILES_RESTORED_RE.search(output)
    return int(m.group(1)) if m else None


def filesystem_quality_is_perfect(output: str, timed_out: bool) -> bool:
    """A filesystem decode is considered perfect when it completed without a
    timeout and reported at least one restored file.
    """
    if timed_out:
        return False
    files_restored = parse_filesystem_quality(output)
    return files_restored is not None and files_restored > 0


def run_decoder(
    video_path: Path,
    timeout: float = DEFAULT_TIMEOUT,
    *,
    fixture_metadata: dict[str, object] | None = None,
    executable: Path | None = None,
) -> tuple[str, float]:
    """Run the decoder and return (combined stdout+stderr text, wall seconds).

    Raises subprocess.TimeoutExpired if the process runs longer than *timeout* seconds.
    """
    cmd = [str(PYTHON), str(REPO_ROOT / "vbss.py")] if executable is None else [str(executable)]
    cmd.append(str(video_path))
    if fixture_metadata is not None:
        cmd.extend(str(arg) for arg in fixture_metadata.get("args", []))
    cmd.extend(("--output-dir", str(artifact_output_dir(video_path))))
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    elapsed = time.perf_counter() - t0
    output = _strip_ansi(proc.stdout + "\n" + proc.stderr)
    return output, elapsed


# ---------------------------------------------------------------------------
# Report helpers
# ---------------------------------------------------------------------------


def _col(text: str, width: int) -> str:
    return text[:width].ljust(width)


OK = "OK     "
WARN = "WARN   "
FAIL = "FAIL   "


def _status_text(kind: str) -> str:
    return {
        "ok": "PASS",
        "warn": "WARN",
        "fail": "FAIL",
        "timeout": "TIMEOUT",
        "na": "N/A",
    }[kind]


def _status_badge(kind: str) -> str:
    text = _status_text(kind)
    if kind == "na":
        return text
    role = "ok" if kind == "ok" else "warn" if kind == "warn" else "fail"
    return _paint(text, role)


def _render_report_row(row: dict[str, object], *, name_width: int) -> list[str]:
    quality_kind = "timeout" if row["timed_out"] else "ok" if row["perfect"] else "fail"
    md5_kind = "na" if row["md5_ok"] is None else "ok" if row["md5_ok"] else "fail"
    timing_kind = "ok" if row["timing_ok"] else "fail" if row["timing_failed"] else "warn"

    title = f"{str(row['name']):<{name_width}}  [{_status_text(quality_kind)}]"
    title_role = "ok" if quality_kind == "ok" else "fail"

    lines = [
        _paint(title, title_role) if quality_kind != "na" else title,
        f"  Quality: {_status_badge(quality_kind):<7} {row['quality_detail']}",
        f"  Timing : {_status_badge(timing_kind):<7} {row['timing_status']}",
        f"  MD5    : {_status_badge(md5_kind):<7} {row['md5_status']}",
    ]
    if row.get("target_status") is not None:
        target_kind = "ok" if row.get("target_reached") else "warn"
        lines.append(f"  Target : {_status_badge(target_kind):<7} {row['target_status']}")
    return lines


def _suite_timing_summary(report_rows: list[dict[str, object]], *, wall_elapsed: float) -> str:
    decode_elapsed = sum(float(row["elapsed"]) for row in report_rows)
    return f"{wall_elapsed:.1f}s total (decode sum {decode_elapsed:.1f}s)"


def _quality_mismatches(actual: dict[str, int], fixture_metadata: dict[str, object]) -> list[str]:
    mismatches: list[str] = []
    for field in _QUALITY_FIELDS:
        actual_value = actual.get(field, -1)
        expected_value = fixture_metadata.get(field)
        if expected_value is not None and actual_value != expected_value:
            mismatches.append(f"{field}={actual_value} expected {expected_value}")
        minimum_value = fixture_metadata.get(f"{field}_min")
        if minimum_value is not None and actual_value < int(minimum_value):
            mismatches.append(f"{field}={actual_value} min {minimum_value}")
        maximum_value = fixture_metadata.get(f"{field}_max")
        if maximum_value is not None and actual_value > int(maximum_value):
            mismatches.append(f"{field}={actual_value} max {maximum_value}")
    return mismatches


def _quality_detail(actual: dict[str, int]) -> str:
    if actual.get("vbs_ok_blocks", -1) < 0:
        return "no output"
    return (
        f"vbs={actual.get('vbs_ok_blocks')}/{actual.get('vbs_missed_blocks')} "
        f"vbs_crc={actual.get('vbs_blocks_ok_crc')}/{actual.get('vbs_blocks_bad_crc')} "
        f"mfm={actual.get('mfm_crc_ok')}/{actual.get('mfm_bad_crc')} "
        f"disk={actual.get('disk_sectors_ok')}/{actual.get('disk_sectors_bad')}"
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description="VBS e2e test runner")
    parser.add_argument(
        "name_filters",
        nargs="*",
        help="Only run fixtures whose filenames contain all given substrings",
    )
    parser.add_argument(
        "--update-baselines",
        action="store_true",
        help="Overwrite stored timing baselines with current measurements",
    )
    timing_options = parser.add_mutually_exclusive_group()
    timing_options.add_argument(
        "--strict-timing",
        action="store_true",
        help="Treat timing regressions above 5%% against stored baselines as test failures",
    )
    timing_options.add_argument(
        "--report-timing-only",
        action="store_true",
        help="Report timing regressions without failing the suite",
    )
    parser.add_argument(
        "--fixtures-dir",
        type=Path,
        default=FIXTURES_DIR,
        help="Override fixtures directory",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT,
        metavar="SECONDS",
        help=f"Per-fixture decode timeout in seconds (default: {DEFAULT_TIMEOUT})",
    )
    parser.add_argument(
        "--extra-args",
        default="",
        metavar="ARGS",
        help='Decoder arguments appended to every fixture\'s sidecar args, e.g. --extra-args "--probing raw"',
    )
    parser.add_argument("--exe", type=Path, help="Use an existing vbss executable instead of vbss.py")
    args = parser.parse_args()
    executable = args.exe.resolve() if args.exe is not None else None
    if executable is not None and not executable.is_file():
        parser.error(f"VBSS executable not found: {executable}")
    extra_args = shlex.split(args.extra_args)
    if extra_args and args.update_baselines:
        parser.error("--extra-args cannot be combined with --update-baselines")

    fixtures_dir: Path = args.fixtures_dir
    if not fixtures_dir.is_dir():
        print(f"Fixtures directory not found: {fixtures_dir}", file=sys.stderr)
        return 2

    fixtures = discover_fixtures(fixtures_dir, args.name_filters)
    if not fixtures:
        if args.name_filters:
            joined_filters = ", ".join(args.name_filters)
            print(
                f"No fixture sidecars found in {fixtures_dir} matching: {joined_filters}",
                file=sys.stderr,
            )
        else:
            print(f"No fixture sidecars found in {fixtures_dir}", file=sys.stderr)
        return 2 if executable is not None else 0

    # Result record per fixture
    report_rows: list[dict] = []
    suite_start = time.perf_counter()

    total = len(fixtures)
    host_name = _current_host_name()
    for idx, fixture_path in enumerate(fixtures, 1):
        name = fixture_path.name
        print(f"\n[{idx}/{total}] {name}")
        print("-" * 70)

        try:
            fixture_metadata, video_path, _metadata_path, name = _load_fixture_case(fixture_path)
        except (FileNotFoundError, OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"  Fixture metadata error: {exc}")
            report_rows.append(_metadata_error_report_row(name, exc, strict_timing=args.strict_timing))
            continue
        if extra_args:
            fixture_metadata = {**fixture_metadata, "args": [*fixture_metadata.get("args", []), *extra_args]}
        try:
            report_rows.append(
                _process_fixture(
                    fixture_metadata=fixture_metadata,
                    video_path=video_path,
                    name=name,
                    strict_timing=args.strict_timing,
                    update_baselines=args.update_baselines,
                    timeout_default=args.timeout,
                    host_name=host_name,
                    executable=executable,
                    report_timing_only=args.report_timing_only,
                )
            )
        finally:
            cleanup_fixture_artifacts(video_path)

    # ---------------------------------------------------------------------------
    # Final report
    # ---------------------------------------------------------------------------
    print("\n" + "=" * 90)
    print(_paint("E2E TEST REPORT", "title"))
    print("=" * 90)

    name_w = min(60, max((len(r["name"]) for r in report_rows), default=20))

    all_passed = True
    for r in report_rows:
        if not r["perfect"] or r["timed_out"]:
            all_passed = False

        if r["timing_failed"]:
            all_passed = False

        if r["md5_ok"] is None or r["md5_ok"]:
            pass
        else:
            all_passed = False

        for line in _render_report_row(r, name_width=name_w):
            print(line)
        print(_paint("-" * 90, "muted"))

    overall = "ALL PASSED" if all_passed else "SOME TESTS FAILED"
    overall_role = "ok" if all_passed else "fail"
    suite_elapsed = time.perf_counter() - suite_start
    print(f"Suite Time: {_suite_timing_summary(report_rows, wall_elapsed=suite_elapsed)}")
    print(f"Result: {_paint(overall, overall_role)}  ({total} fixture(s))")
    print("=" * 90)

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
