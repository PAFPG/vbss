from __future__ import annotations

import argparse
import glob
import hashlib
import math
import re
import sys
import zlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from ._ambiguity_outputs import _problem_sector_suffix_tag
from ._disk_identification_helpers import (
    _disk_identification_label,
    _disk_identification_output_label,
    _disk_identification_payload,
    _effective_adfw_similarity_threshold,
    _format_disk_identification_summary,
    _print_adfw_top_candidates,
)
from ._identification_preload import (
    _AdfwIndexBuildProgressReporter,
    _preload_identification_indexes,
    _TosecIndexBuildProgressReporter,
)
from ._merge_disk_identification import (
    _ADFW_LABEL_OVERRIDE_SIMILARITY_THRESHOLD,
    _identify_merged_disk,
    _MergedDiskIdentificationRequest,
)
from ._output_paths import (
    _append_output_label_tag,
    _output_suffix,
    _sanitize_output_component,
    _special_disk_type_tag,
    _strip_special_disk_type_tag,
    _unique_output_path,
)
from .adfw_identification import (
    AdfwIndex,
    AdfwQueryTimings,
    build_adf_identification_metadata,
    identify_adf_with_adfw,
    load_or_build_adfw_index,
)
from .amigados_verify import normalize_disk_label
from .console_colors import _paint
from .constants import SECTORS_PER_TRACK
from .disk_identification import TosecIndex, TosecQueryTimings, identify_adf_by_md5

_BAD_SECTOR_MARKER = b"-=[BAD SECTOR]=-"
_GLOB_PATTERN_CHARS = frozenset("*?[]")
_ADF_SECTOR_SIZE = 512
_FULL_ADF_TRACK_COUNT = 160
_FULL_ADF_SIZE = _FULL_ADF_TRACK_COUNT * SECTORS_PER_TRACK * _ADF_SECTOR_SIZE
# Strip trailing quality tags, preserving only bad sectors "[b ...]" in output names.
_TRAILING_BAD_SUFFIX_PATTERN = re.compile(
    r"\s*(?:\[nc [^\]]+\]\s*)?(?P<bad_tag>(?:\[bu? [^\]]+\])+)?\s*$",
    re.IGNORECASE,
)
_LEADING_INDEX_PREFIX_PATTERN = re.compile(r"^(?:\d+\s+-\s+)+")
_SPECIAL_BACKUP_LABEL_KEYS = frozenset({"unknown", "ndos"})


@dataclass(frozen=True)
class _AdfIdentifyResult:
    input_path: Path
    label: str
    output_label: str
    disk_identification: dict[str, object] | None
    bad_sector_list: tuple[tuple[int, int], ...]
    underdumped: bool
    tosec_timings: TosecQueryTimings = field(default_factory=TosecQueryTimings)
    adfw_timings: AdfwQueryTimings = field(default_factory=AdfwQueryTimings)


def _format_timing_seconds(seconds: float) -> str:
    return f"{seconds:.3f}s"


def _format_optional_timing(*, seconds: float, measured: bool, compact_zero: bool = False) -> str:
    if not measured:
        return "skipped"
    if compact_zero and abs(seconds) < 0.0005:
        return "0s"
    return _format_timing_seconds(seconds)


def _print_preload_timings(*, tosec_timings: TosecQueryTimings, adfw_timings: AdfwQueryTimings) -> None:
    if not tosec_timings.load_measured and not adfw_timings.load_measured:
        return
    tosec_ready = _format_optional_timing(
        seconds=tosec_timings.load_seconds,
        measured=tosec_timings.load_measured,
    )
    adfw_ready = _format_optional_timing(
        seconds=adfw_timings.load_seconds,
        measured=adfw_timings.load_measured,
    )
    print("Identification DB preload:")
    print(f"  TOSEC ready: {tosec_ready}")
    print(f"  ADF-W ready: {adfw_ready}")


def _print_query_timings(*, tosec_timings: TosecQueryTimings, adfw_timings: AdfwQueryTimings) -> None:
    tosec_load = _format_optional_timing(
        seconds=tosec_timings.load_seconds,
        measured=tosec_timings.load_measured,
        compact_zero=True,
    )
    tosec_query = _format_optional_timing(
        seconds=tosec_timings.query_seconds,
        measured=tosec_timings.query_measured,
        compact_zero=True,
    )
    print(f"  TOSEC: load db {tosec_load}, query {tosec_query}")
    if not (
        adfw_timings.total_measured
        or adfw_timings.postprocess_measured
        or adfw_timings.prepare_measured
        or adfw_timings.adf_crc32_query_measured
        or adfw_timings.doscopy_crc32_query_measured
        or adfw_timings.bamcopy_crc32_query_measured
        or adfw_timings.similarity_query_measured
    ):
        print("  ADF-W: skipped (TOSEC exact match)")
        return
    adfw_total = _format_timing_seconds(adfw_timings.total_seconds) if adfw_timings.total_measured else "skipped"
    adfw_load = _format_optional_timing(
        seconds=adfw_timings.load_seconds,
        measured=adfw_timings.load_measured,
        compact_zero=True,
    )
    print(f"  ADF-W: load db {adfw_load}, total {adfw_total}")
    adfw_prep_total = _format_optional_timing(
        seconds=adfw_timings.prepare_seconds,
        measured=adfw_timings.prepare_measured,
    )
    adf_crc32_prep = _format_optional_timing(
        seconds=adfw_timings.prepare_adf_crc32_seconds,
        measured=adfw_timings.prepare_adf_crc32_measured,
    )
    doscopy_prep = _format_optional_timing(
        seconds=adfw_timings.prepare_doscopy_crc32_seconds,
        measured=adfw_timings.prepare_doscopy_crc32_measured,
    )
    bamcopy_prep = _format_optional_timing(
        seconds=adfw_timings.prepare_bamcopy_crc32_seconds,
        measured=adfw_timings.prepare_bamcopy_crc32_measured,
    )
    track_signatures_prep = _format_optional_timing(
        seconds=adfw_timings.prepare_track_signatures_seconds,
        measured=adfw_timings.prepare_track_signatures_measured,
    )
    print(
        "  ADF-W prep: "
        f"total={adfw_prep_total} "
        f"(adf_crc32={adf_crc32_prep}, "
        f"doscopy={doscopy_prep}, "
        f"bamcopy={bamcopy_prep}, "
        f"track_signatures={track_signatures_prep})"
    )
    adf_crc32_query = _format_optional_timing(
        seconds=adfw_timings.adf_crc32_query_seconds,
        measured=adfw_timings.adf_crc32_query_measured,
    )
    doscopy_query = _format_optional_timing(
        seconds=adfw_timings.doscopy_crc32_query_seconds,
        measured=adfw_timings.doscopy_crc32_query_measured,
    )
    bamcopy_query = _format_optional_timing(
        seconds=adfw_timings.bamcopy_crc32_query_seconds,
        measured=adfw_timings.bamcopy_crc32_query_measured,
    )
    similarity_query = _format_optional_timing(
        seconds=adfw_timings.similarity_query_seconds,
        measured=adfw_timings.similarity_query_measured,
    )
    print(
        "  ADF-W query: "
        f"adf_crc32={adf_crc32_query}, "
        f"doscopy={doscopy_query}, "
        f"bamcopy={bamcopy_query}, "
        f"track_similarity={similarity_query}"
    )
    adfw_post_total = _format_optional_timing(
        seconds=adfw_timings.postprocess_seconds,
        measured=adfw_timings.postprocess_measured,
    )
    adfw_filter = _format_optional_timing(
        seconds=adfw_timings.filter_threshold_seconds,
        measured=adfw_timings.filter_threshold_measured,
    )
    adfw_extend = _format_optional_timing(
        seconds=adfw_timings.candidate_extension_seconds,
        measured=adfw_timings.candidate_extension_measured,
    )
    adfw_payload = _format_optional_timing(
        seconds=adfw_timings.payload_seconds,
        measured=adfw_timings.payload_measured,
    )
    adfw_summary = _format_optional_timing(
        seconds=adfw_timings.summary_seconds,
        measured=adfw_timings.summary_measured,
    )
    print(
        "  ADF-W post: "
        f"total={adfw_post_total} "
        f"(filter={adfw_filter}, "
        f"extend={adfw_extend}, "
        f"payload={adfw_payload}, "
        f"summary={adfw_summary})"
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="adfid",
        description="Identify ADF images with the same TOSEC/ADF-W naming logic used by vbss.",
    )
    parser.add_argument(
        "adf_path",
        nargs="+",
        metavar="adf-file",
        help="ADF file path(s) or wildcard pattern(s)",
    )
    parser.add_argument(
        "--label",
        help="Override input label for a single ADF file",
    )
    parser.add_argument(
        "--brief",
        action="store_true",
        help="Reduce cache-loading chatter",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show ADF-W top candidates when available",
    )
    parser.add_argument(
        "--time",
        action="store_true",
        help="Show identification database and query timings",
    )
    parser.add_argument(
        "--rename",
        action="store_true",
        help="Rename input ADF file(s) to the identified output label",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        metavar="PCT",
        help=(
            "Minimum ADF-W similarity percent (0-100) required to adopt the identified name "
            f"over the backup label (default {_ADFW_LABEL_OVERRIDE_SIMILARITY_THRESHOLD * 100:.0f})"
        ),
    )
    return parser


def _has_glob_pattern(path_text: str) -> bool:
    return any(char in path_text for char in _GLOB_PATTERN_CHARS)


def _expand_input_patterns(raw_paths: Sequence[str]) -> tuple[tuple[Path, ...], tuple[str, ...]]:
    expanded_paths: list[Path] = []
    unmatched_patterns: list[str] = []
    for raw_path in raw_paths:
        literal_path = Path(raw_path).resolve()
        if literal_path.exists():
            expanded_paths.append(literal_path)
            continue
        if _has_glob_pattern(raw_path):
            matches = [Path(path).resolve() for path in sorted(glob.glob(raw_path))]
            if not matches:
                unmatched_patterns.append(raw_path)
                continue
            expanded_paths.extend(matches)
            continue
        expanded_paths.append(literal_path)
    return tuple(expanded_paths), tuple(unmatched_patterns)


def _detect_bad_sectors(adf_bytes: bytes) -> tuple[tuple[int, int], ...]:
    bad_sectors: list[tuple[int, int]] = []
    total_sectors = len(adf_bytes) // _ADF_SECTOR_SIZE
    for absolute_sector in range(total_sectors):
        start = absolute_sector * _ADF_SECTOR_SIZE
        stop = start + _ADF_SECTOR_SIZE
        if _BAD_SECTOR_MARKER in adf_bytes[start:stop]:
            track_nr = absolute_sector // SECTORS_PER_TRACK
            sector_nr = absolute_sector % SECTORS_PER_TRACK
            bad_sectors.append((track_nr, sector_nr))
    return tuple(bad_sectors)


def _total_tracks_from_adf_size(adf_size: int) -> int:
    track_size = SECTORS_PER_TRACK * _ADF_SECTOR_SIZE
    if adf_size <= 0:
        return 0
    return math.ceil(adf_size / track_size)


def _is_underdumped_adf(adf_size: int) -> bool:
    return 0 < adf_size < _FULL_ADF_SIZE


def _identify_adf_path(
    input_path: Path,
    *,
    label_override: str | None,
    brief: bool,
    verbose: bool,
    preloaded_tosec_index: TosecIndex | None,
    preloaded_adfw_index: AdfwIndex | None,
    label_override_similarity_threshold: float = _ADFW_LABEL_OVERRIDE_SIMILARITY_THRESHOLD,
    adf_bytes: bytes | None = None,
) -> _AdfIdentifyResult:
    tosec_timings = TosecQueryTimings()
    adfw_timings = AdfwQueryTimings()
    if adf_bytes is None:
        adf_bytes = input_path.read_bytes()
    bad_sector_list = _detect_bad_sectors(adf_bytes)
    bad_tracks = len({track_nr for track_nr, _sector_nr in bad_sector_list})
    total_tracks = _total_tracks_from_adf_size(len(adf_bytes))
    correct_tracks = max(0, total_tracks - bad_tracks)
    label = normalize_disk_label(label_override or input_path.stem)
    adf_md5 = hashlib.md5(adf_bytes).hexdigest()
    adf_crc32 = zlib.crc32(adf_bytes) & 0xFFFFFFFF
    result = _identify_merged_disk(
        request=_MergedDiskIdentificationRequest(
            identify_disk=True,
            brief=brief,
            verbose=verbose,
            stream=sys.stdout,
            label=label,
            output_label=label,
            disk_identification=None,
            adfw_index=preloaded_adfw_index,
            adf_data=adf_bytes,
            adfw_query_metadata=None,
            build_adfw_query_metadata=lambda: build_adf_identification_metadata(adf_bytes, timings=adfw_timings),
            adfw_present_track_nrs=tuple(range(total_tracks)),
            adfw_ignored_track_nrs=tuple(sorted({track_nr for track_nr, _sector_nr in bad_sector_list})),
            adf_md5=adf_md5,
            adf_crc32=adf_crc32,
            correct_tracks=correct_tracks,
            bad_tracks=bad_tracks,
            preloaded_tosec_index=preloaded_tosec_index,
            paint=_paint,
            tosec_reporter_type=_TosecIndexBuildProgressReporter,
            adfw_reporter_type=_AdfwIndexBuildProgressReporter,
            identify_adf_by_md5=identify_adf_by_md5,
            load_or_build_adfw_index=load_or_build_adfw_index,
            identify_adf_with_adfw=identify_adf_with_adfw,
            effective_adfw_similarity_threshold=_effective_adfw_similarity_threshold,
            disk_identification_payload=_disk_identification_payload,
            disk_identification_label=_disk_identification_label,
            disk_identification_output_label=_disk_identification_output_label,
            format_disk_identification_summary=_format_adfid_disk_identification_summary,
            print_adfw_top_candidates=_print_adfw_top_candidates,
            top_candidate_limit=100,
            label_override_similarity_threshold=label_override_similarity_threshold,
            tosec_timings=tosec_timings,
            adfw_timings=adfw_timings,
        )
    )
    special_disk_type_tag = _special_disk_type_tag(adf_bytes)
    return _AdfIdentifyResult(
        input_path=input_path,
        label=_label_with_special_disk_type(
            result.label,
            source_label=label,
            special_disk_type_tag=special_disk_type_tag,
            use_source_label=result.label == label,
        ),
        output_label=_label_with_special_disk_type(
            result.output_label,
            source_label=label,
            special_disk_type_tag=special_disk_type_tag,
            use_source_label=result.output_label == label,
        ),
        disk_identification=result.disk_identification,
        bad_sector_list=bad_sector_list,
        underdumped=_is_underdumped_adf(len(adf_bytes)),
        tosec_timings=tosec_timings,
        adfw_timings=adfw_timings,
    )


def _numeric_index_prefix(stem: str) -> str | None:
    prefix, separator, _rest = stem.partition(" - ")
    if separator and prefix.isdigit():
        return prefix
    return None


def _rename_identified_adf(input_path: Path, output_label: str) -> Path | None:
    # output_label already carries the numeric "NNN - " prefix (when present), so
    # the target is built directly from it instead of re-deriving the prefix.
    target_path = input_path.with_name(f"{_sanitize_output_component(output_label)}{_output_suffix(input_path)}")
    if target_path == input_path:
        return None
    final_target_path = _unique_output_path(target_path)
    input_path.rename(final_target_path)
    return final_target_path


def _existing_bad_sector_tag(label: str) -> str | None:
    match = _TRAILING_BAD_SUFFIX_PATTERN.search(label)
    if match is None:
        return None
    return match.group("bad_tag")


def _special_disk_source_label(label: str) -> str:
    candidate = _TRAILING_BAD_SUFFIX_PATTERN.sub("", label)
    candidate = _strip_special_disk_type_tag(candidate)
    candidate = _LEADING_INDEX_PREFIX_PATTERN.sub("", candidate).strip()
    return candidate


def _label_with_special_disk_type(
    label: str,
    *,
    source_label: str,
    special_disk_type_tag: str | None,
    use_source_label: bool,
) -> str:
    if special_disk_type_tag is None:
        return label
    if use_source_label:
        source_base = _special_disk_source_label(source_label)
        if normalize_disk_label(source_base).casefold() in _SPECIAL_BACKUP_LABEL_KEYS:
            return f"Backup volume {special_disk_type_tag}"
        return _append_output_label_tag(source_base, special_disk_type_tag)
    return _append_output_label_tag(_strip_special_disk_type_tag(label).strip(), special_disk_type_tag)


def _final_output_label(
    output_label: str,
    bad_sector_list: tuple[tuple[int, int], ...],
    *,
    underdumped: bool = False,
    preserved_bad_tag: str | None = None,
    index_prefix: str | None = None,
) -> str:
    output_label = _TRAILING_BAD_SUFFIX_PATTERN.sub("", output_label)
    # When ADF-W keeps the backup label, output_label may already carry the
    # numeric "NNN - " prefix (one or more, from earlier runs); drop them so the
    # canonical prefix is re-applied exactly once below.
    if index_prefix is not None:
        output_label = _LEADING_INDEX_PREFIX_PATTERN.sub("", output_label)
    if underdumped:
        output_label = _append_output_label_tag(output_label, "[u]")
    # vbss records bad sectors in the input filename's [b ...] tag, including
    # corrupt sectors that carry no in-image marker. adfid can only re-detect the
    # marked ones, so an existing tag is preserved verbatim rather than recomputed.
    if preserved_bad_tag is not None:
        suffix_tag: str | None = preserved_bad_tag
    else:
        suffix_tag = _problem_sector_suffix_tag(
            all_bad_sectors=bad_sector_list,
            missing_track_nrs=(),
            interrupted=False,
            compact_suffix=True,
        )
    final_label = _append_output_label_tag(output_label, suffix_tag)
    # Keep the input's numeric disk-sequence prefix (e.g. "049 - ") on the
    # identified name so renamed files stay ordered alongside their siblings.
    if index_prefix is not None:
        final_label = f"{index_prefix} - {final_label}"
    return final_label


def _adfw_similarity_ratio(disk_identification: dict[str, object] | None) -> float | None:
    if not isinstance(disk_identification, dict):
        return None
    ratio = disk_identification.get("selected_similarity_ratio")
    if isinstance(ratio, int | float):
        return float(ratio)
    adfw = disk_identification.get("adfw")
    best_match = adfw.get("best_match") if isinstance(adfw, dict) else None
    ratio = best_match.get("similarity_ratio") if isinstance(best_match, dict) else None
    if isinstance(ratio, int | float):
        return float(ratio)
    return None


def _format_adfid_disk_identification_summary(payload: dict[str, object] | None) -> str | None:
    label = _disk_identification_label(payload)
    if label is None:
        return None
    if isinstance(payload, dict) and payload.get("selected_source") == "adfw":
        ratio = _adfw_similarity_ratio(payload)
        if ratio is not None:
            return f"[{ratio * 100:.1f}%] {label}"
    return _format_disk_identification_summary(payload)


def _output_filename(input_path: Path, output_label: str) -> str:
    return f"{_sanitize_output_component(output_label)}{_output_suffix(input_path)}"


def _print_unapplied_adfw_notice(
    *,
    disk_identification: dict[str, object] | None,
    resolved_label: str,
    threshold: float,
) -> bool:
    """Explain why a found ADF-W name was not adopted, and how to force it."""
    if not isinstance(disk_identification, dict) or disk_identification.get("selected_source") != "adfw":
        return False
    identified = _disk_identification_label(disk_identification)
    if identified is None or identified == resolved_label:
        return False
    ratio = _adfw_similarity_ratio(disk_identification)
    if ratio is None or ratio >= threshold:
        return False
    print(
        f"    Not renamed, {ratio * 100:.1f}% is below the {threshold * 100:.1f}% apply threshold "
        f"(rerun with --threshold {int(ratio * 100)})"
    )
    return True


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    input_paths, unmatched_patterns = _expand_input_patterns(args.adf_path)
    if unmatched_patterns:
        print(
            _paint(
                "Error: ADF wildcard(s) matched no files: " + ", ".join(unmatched_patterns),
                "light-red",
                stream=sys.stderr,
            ),
            file=sys.stderr,
        )
        return 1
    if not input_paths:
        print(_paint("Error: no ADF files matched", "light-red", stream=sys.stderr), file=sys.stderr)
        return 1
    if args.label and len(input_paths) != 1:
        parser.error("--label requires exactly one resolved input file")
    if args.threshold is not None and not (0.0 <= args.threshold <= 100.0):
        parser.error("--threshold must be a percent between 0 and 100")
    label_override_threshold = (
        _ADFW_LABEL_OVERRIDE_SIMILARITY_THRESHOLD if args.threshold is None else args.threshold / 100.0
    )

    missing = [path for path in input_paths if not path.exists()]
    if missing:
        print(
            _paint(
                "Error: ADF file(s) do not exist: " + ", ".join(str(path) for path in missing),
                "light-red",
                stream=sys.stderr,
            ),
            file=sys.stderr,
        )
        return 1

    preloaded_tosec_index = None
    preloaded_adfw_index = None
    preload_tosec_timings = TosecQueryTimings()
    preload_adfw_timings = AdfwQueryTimings()
    if len(input_paths) > 1:
        preloaded_tosec_index, preloaded_adfw_index = _preload_identification_indexes(
            identify_disk=True,
            brief=args.brief,
            preload_adfw=True,
            stream=sys.stdout,
            tosec_timings=preload_tosec_timings,
            adfw_timings=preload_adfw_timings,
        )
        if args.time:
            _print_preload_timings(tosec_timings=preload_tosec_timings, adfw_timings=preload_adfw_timings)

    for index, input_path in enumerate(input_paths, start=1):
        if len(input_paths) > 1:
            if index > 1:
                print()
            print(_paint(f"[{index}/{len(input_paths)}] Identifying {input_path}", "track"))
        label_override = args.label if len(input_paths) == 1 else None
        result = _identify_adf_path(
            input_path,
            label_override=label_override,
            brief=args.brief,
            verbose=args.verbose,
            preloaded_tosec_index=preloaded_tosec_index,
            preloaded_adfw_index=preloaded_adfw_index,
            label_override_similarity_threshold=label_override_threshold,
        )
        final_output_label = _final_output_label(
            result.output_label,
            result.bad_sector_list,
            underdumped=result.underdumped,
            preserved_bad_tag=_existing_bad_sector_tag(input_path.stem),
            index_prefix=_numeric_index_prefix(input_path.stem),
        )
        candidate_output_label = _disk_identification_output_label(result.disk_identification) or result.output_label
        candidate_final_output_label = _final_output_label(
            candidate_output_label,
            result.bad_sector_list,
            underdumped=result.underdumped,
            preserved_bad_tag=_existing_bad_sector_tag(input_path.stem),
            index_prefix=_numeric_index_prefix(input_path.stem),
        )
        print(f"  New filename: {_output_filename(input_path, candidate_final_output_label)}")
        name_not_adopted = _print_unapplied_adfw_notice(
            disk_identification=result.disk_identification,
            resolved_label=result.label,
            threshold=label_override_threshold,
        )
        if args.time:
            print()
            _print_query_timings(tosec_timings=result.tosec_timings, adfw_timings=result.adfw_timings)
        if args.rename:
            renamed_path = _rename_identified_adf(input_path, final_output_label)
            if renamed_path is None:
                print("  Rename: skipped (name unchanged)")
            else:
                print(f"  Renamed to: {renamed_path}")
        elif not name_not_adopted and input_path.name != _output_filename(input_path, final_output_label):
            print("    Not renamed (rerun with --rename to apply)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
