from __future__ import annotations

import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ._disk_identification_helpers import (
    _adfw_signature_blobs_for_matches,
    _expected_adfw_track_signatures,
    _format_track_position,
    _track_signature_for_disk_state,
)
from .adfw_identification import AdfIdentificationMetadata, AdfwIndex, AdfwMatch, AdfwQueryTimings
from .constants import SECTORS_PER_TRACK
from .disk_identification import TosecQueryTimings
from .floppy_restore import ChecksumTrackVariant

_ADFW_MISMATCH_REPORT_THRESHOLD = 0.9
_ADFW_LABEL_OVERRIDE_SIMILARITY_THRESHOLD = 0.85
_ADFW_LABEL_OVERRIDE_PREFIX_MATCH_LENGTH = 6
_PLACEHOLDER_DISK_LABEL_KEYS = {"unknown", "unknowndisk", "testdisk"}
# A backup label whose only content is a generic medium word plus an optional
# number (e.g. "Disk5", "Disk 5", "Dysk2", "Side A", "DF0") carries no title and
# behaves like a placeholder, so an ADF-W description should override it.
_GENERIC_DISK_PLACEHOLDER_PATTERN = re.compile(
    r"^(?:disk|disc|dysk|side|df\d|adf|track)\s*[0-9a-z]*$",
    re.IGNORECASE,
)
_COMPACT_DISK_ALIAS_PATTERN = re.compile(r"^(?P<prefix>[A-Za-z][A-Za-z0-9 _.-]*?)(?P<disk_nr>\d+)$")
_IDENTIFIED_DISK_NR_PATTERN = re.compile(r"\bDisk\s+(?P<disk_nr>\d+)\s+of\s+\d+\b", re.IGNORECASE)
_NUMERIC_DUMP_PREFIX_PATTERN = re.compile(r"^\d+\s+-\s*")
_TRAILING_LABEL_TAG_PATTERN = re.compile(r"\s*\[[^\]]+\]\s*$")


def _build_reliable_adfw_query_data(
    *,
    adf_data: bytes | bytearray,
    present_track_nrs: Sequence[int],
    bad_sector_list: Sequence[tuple[int, int]],
    adf_sector_size: int = 512,
) -> bytes:
    if not adf_data:
        return b""

    track_size = SECTORS_PER_TRACK * adf_sector_size
    reliable = bytearray(len(adf_data))
    valid_present_track_nrs = {track_nr for track_nr in present_track_nrs if track_nr >= 0}
    bad_track_nrs = {track_nr for track_nr, _sector_nr in bad_sector_list if track_nr >= 0}

    for track_nr in valid_present_track_nrs - bad_track_nrs:
        base_offset = track_nr * track_size
        end_offset = base_offset + track_size
        if end_offset > len(adf_data):
            continue
        reliable[base_offset:end_offset] = adf_data[base_offset:end_offset]

    return bytes(reliable)


@dataclass(frozen=True)
class _MergedDiskIdentificationResult:
    label: str
    output_label: str
    disk_identification: dict[str, object] | None
    adfw_index: AdfwIndex | None
    adfw_best_match: AdfwMatch | None = None


@dataclass(frozen=True)
class _AdfwAmbiguityResolutionRequest:
    identify_disk: bool
    brief: bool
    show_resolution_messages: bool
    stream: object
    adf_data: bytearray
    raw_tracks_by_track_nr: dict[int, bytes]
    ambiguity_variants_by_track: dict[int, tuple[ChecksumTrackVariant, ...]]
    adfw_index: AdfwIndex | None
    paint: object
    adfw_reporter_type: object
    load_or_build_adfw_index: object
    identify_adf_with_adfw: object
    top_adfw_similarity_group: object
    resolve_ambiguity_tracks_with_adfw: object
    ambiguity_top_match_limit: int


def _resolve_adfw_ambiguity(
    *, request: _AdfwAmbiguityResolutionRequest
) -> tuple[dict[int, tuple[ChecksumTrackVariant, ...]], AdfwIndex | None]:
    if not request.identify_disk or not request.ambiguity_variants_by_track:
        return request.ambiguity_variants_by_track, request.adfw_index

    active_adfw_index = request.adfw_index
    if active_adfw_index is None:
        ambiguity_reporter = request.adfw_reporter_type(stream=request.stream, enabled=not request.brief)
        try:
            active_adfw_index = request.load_or_build_adfw_index(
                progress=ambiguity_reporter,
                on_cache_load=ambiguity_reporter.notify_loading,
            )
        except Exception:
            ambiguity_reporter.finish()
            raise
        else:
            ambiguity_reporter.finish()

    adfw_top_matches = request.top_adfw_similarity_group(
        request.identify_adf_with_adfw(bytes(request.adf_data), index=active_adfw_index, similarity_threshold=0.0),
        limit=request.ambiguity_top_match_limit,
    )
    ambiguity_variants_by_track, resolution_messages = request.resolve_ambiguity_tracks_with_adfw(
        adf_data=request.adf_data,
        raw_tracks_by_track_nr=request.raw_tracks_by_track_nr,
        ambiguity_variants_by_track=request.ambiguity_variants_by_track,
        adfw_top_matches=adfw_top_matches,
        adfw_index=active_adfw_index,
    )
    if not request.show_resolution_messages:
        return ambiguity_variants_by_track, active_adfw_index

    if resolution_messages:
        print("  ADF-W ambiguity resolution:")
        for message in resolution_messages:
            print(f"    {request.paint(message, 'track')}")
    elif adfw_top_matches:
        print(f"  ADF-W ambiguity resolution: {request.paint('no tracks resolved', 'track')}")

    return ambiguity_variants_by_track, active_adfw_index


@dataclass(frozen=True)
class _MergedDiskIdentificationRequest:
    identify_disk: bool
    brief: bool
    verbose: bool
    stream: object
    label: str
    output_label: str
    disk_identification: dict[str, object] | None
    adfw_index: AdfwIndex | None
    adf_data: bytes
    adfw_query_metadata: AdfIdentificationMetadata | None
    adfw_present_track_nrs: tuple[int, ...] | None
    adfw_ignored_track_nrs: tuple[int, ...] | None
    adf_md5: str
    adf_crc32: int
    correct_tracks: int
    bad_tracks: int
    preloaded_tosec_index: object
    paint: object
    tosec_reporter_type: object
    adfw_reporter_type: object
    identify_adf_by_md5: object
    load_or_build_adfw_index: object
    identify_adf_with_adfw: object
    effective_adfw_similarity_threshold: object
    disk_identification_payload: object
    disk_identification_label: object
    disk_identification_output_label: object
    format_disk_identification_summary: object
    print_adfw_top_candidates: object
    top_candidate_limit: int
    build_adfw_query_metadata: Callable[[], AdfIdentificationMetadata] | None = None
    label_override_similarity_threshold: float = _ADFW_LABEL_OVERRIDE_SIMILARITY_THRESHOLD
    tosec_timings: TosecQueryTimings | None = None
    adfw_timings: AdfwQueryTimings | None = None
    previous_backup_label: str | None = None


def _adfw_mismatched_track_labels(
    *,
    adf_data: bytes,
    best_match: AdfwMatch | None,
    adfw_index: AdfwIndex | None,
) -> tuple[str, ...]:
    if best_match is None or adfw_index is None or best_match.similarity_ratio <= _ADFW_MISMATCH_REPORT_THRESHOLD:
        return ()
    signature_blobs = _adfw_signature_blobs_for_matches((best_match,), index=adfw_index)
    if not signature_blobs:
        return ()
    track_count = len(signature_blobs[0]) // 2
    mismatched_tracks: list[str] = []
    for track_nr in range(track_count):
        expected_signatures = _expected_adfw_track_signatures(signature_blobs, track_nr=track_nr)
        if not expected_signatures:
            continue
        actual_signature = _track_signature_for_disk_state(adf_data, track_nr=track_nr)
        if actual_signature not in expected_signatures:
            mismatched_tracks.append(_format_track_position(track_nr))
    return tuple(mismatched_tracks)


def _build_merged_disk_identification(
    *,
    request: _MergedDiskIdentificationRequest,
    active_adfw_index: AdfwIndex | None,
    full_adfw_matches: tuple[AdfwMatch, ...],
    adfw_query_metadata: AdfIdentificationMetadata,
    adfw_similarity_threshold: float,
) -> dict[str, object] | None:
    """Build the identification payload from the already-queried matches.

    ADF-W matches are reused from the request rather than re-run, so a single
    query feeds both the displayed candidates and the selected label. TOSEC has
    already been checked before this fallback path is entered.
    """
    considered_adfw_matches = _filter_adfw_matches_by_threshold(
        full_adfw_matches,
        similarity_threshold=adfw_similarity_threshold,
    )
    return request.disk_identification_payload(
        request.adf_md5,
        adf_crc32=request.adf_crc32,
        adfw_matches=considered_adfw_matches,
        adfw_prefixes=getattr(active_adfw_index, "frequent_prefixes", ()),
        rootblock_disk_name=adfw_query_metadata.rootblock_disk_name,
        previous_backup_label=request.previous_backup_label,
    )


def _label_comparison_key(label: str) -> str:
    return "".join(char for char in label.casefold() if char.isalnum())


def _is_placeholder_disk_label(label: str) -> bool:
    if _label_comparison_key(label) in _PLACEHOLDER_DISK_LABEL_KEYS:
        return True
    generic_candidate = _compact_disk_alias_candidate(label).strip()
    return _GENERIC_DISK_PLACEHOLDER_PATTERN.fullmatch(generic_candidate) is not None


def _selected_adfw_similarity_ratio(disk_identification: dict[str, object] | None) -> float | None:
    if not isinstance(disk_identification, dict):
        return None
    selected_ratio = disk_identification.get("selected_similarity_ratio")
    if isinstance(selected_ratio, int | float):
        return float(selected_ratio)
    adfw_payload = disk_identification.get("adfw")
    if not isinstance(adfw_payload, dict):
        return None
    best_match = adfw_payload.get("best_match")
    if not isinstance(best_match, dict):
        return None
    best_ratio = best_match.get("similarity_ratio")
    if isinstance(best_ratio, int | float):
        return float(best_ratio)
    return None


def _shared_prefix_length(left: str, right: str) -> int:
    prefix_length = 0
    for left_char, right_char in zip(left, right, strict=False):
        if left_char != right_char:
            break
        prefix_length += 1
    return prefix_length


def _filter_adfw_matches_by_threshold(
    adfw_matches: tuple[AdfwMatch, ...],
    *,
    similarity_threshold: float,
) -> tuple[AdfwMatch, ...]:
    if similarity_threshold <= 0.0:
        return adfw_matches
    return tuple(match for match in adfw_matches if match.similarity_ratio > similarity_threshold)


def _require_adfw_query_metadata(request: _MergedDiskIdentificationRequest) -> AdfIdentificationMetadata:
    if request.adfw_query_metadata is not None:
        return request.adfw_query_metadata
    if request.build_adfw_query_metadata is None:
        raise ValueError("adfw_query_metadata is required when identify_disk is enabled")
    return request.build_adfw_query_metadata()


def _record_merge_timing(
    func,
    *,
    timings: AdfwQueryTimings | None,
    seconds_attr: str,
    measured_attr: str,
    counts_as_postprocess: bool = False,
):
    started = time.perf_counter() if timings is not None else 0.0
    result = func()
    if timings is None:
        return result
    elapsed = time.perf_counter() - started
    setattr(timings, seconds_attr, getattr(timings, seconds_attr) + elapsed)
    setattr(timings, measured_attr, True)
    if counts_as_postprocess:
        timings.postprocess_seconds += elapsed
        timings.postprocess_measured = True
    return result


def _has_prefixed_dump_label(current_label: str, identified_label: str) -> bool:
    _prefix, separator, suffix = current_label.rpartition(" - ")
    if not separator:
        return False
    return _label_comparison_key(suffix) == _label_comparison_key(identified_label)


def _compact_disk_alias_candidate(label: str) -> str:
    candidate = _NUMERIC_DUMP_PREFIX_PATTERN.sub("", label.strip())
    while True:
        stripped = _TRAILING_LABEL_TAG_PATTERN.sub("", candidate).strip()
        if stripped == candidate:
            return candidate
        candidate = stripped


def _has_matching_compact_disk_alias(current_label: str, identified_label: str) -> bool:
    current_match = _COMPACT_DISK_ALIAS_PATTERN.fullmatch(_compact_disk_alias_candidate(current_label))
    if current_match is None:
        return False
    identified_match = _IDENTIFIED_DISK_NR_PATTERN.search(identified_label)
    if identified_match is None:
        return False

    current_disk_nr = int(current_match.group("disk_nr"))
    identified_disk_nr = int(identified_match.group("disk_nr"))
    if current_disk_nr != identified_disk_nr:
        return False

    prefix_key = "".join(char for char in current_match.group("prefix").casefold() if char.isalpha())
    identified_key = "".join(char for char in identified_label.casefold() if char.isalpha())
    return len(prefix_key) >= 3 and identified_key.startswith(prefix_key)


def _should_apply_identified_label(
    current_label: str,
    identified_label: str | None,
    *,
    disk_identification: dict[str, object] | None,
    override_similarity_threshold: float = _ADFW_LABEL_OVERRIDE_SIMILARITY_THRESHOLD,
) -> bool:
    if identified_label is None or identified_label == current_label:
        return identified_label is not None
    if not current_label:
        return True
    if not isinstance(disk_identification, dict) or disk_identification.get("selected_source") != "adfw":
        return True
    similarity_ratio = _selected_adfw_similarity_ratio(disk_identification)
    if similarity_ratio is not None and similarity_ratio >= 1.0:
        return True

    current_key = _label_comparison_key(current_label)
    identified_key = _label_comparison_key(identified_label)
    if not current_key or not identified_key:
        return True
    if _has_prefixed_dump_label(current_label, identified_label):
        return True
    if _has_matching_compact_disk_alias(current_label, identified_label):
        return True
    if len(current_key) > len(identified_key) and identified_key in current_key:
        return False
    if _is_placeholder_disk_label(current_label):
        return True
    if _shared_prefix_length(current_key, identified_key) >= _ADFW_LABEL_OVERRIDE_PREFIX_MATCH_LENGTH:
        return True
    return not (similarity_ratio is not None and similarity_ratio < override_similarity_threshold)


def _resolve_adfw_result_metadata(
    *,
    request: _MergedDiskIdentificationRequest,
    active_label: str,
    active_disk_identification: dict[str, object] | None,
) -> tuple[str | None, bool, str | None, str | None]:
    identified_label = request.disk_identification_label(active_disk_identification)
    use_identified_label = identified_label is not None and _should_apply_identified_label(
        active_label,
        identified_label,
        disk_identification=active_disk_identification,
        override_similarity_threshold=request.label_override_similarity_threshold,
    )
    output_identified_label = request.disk_identification_output_label(active_disk_identification)
    adfw_summary = request.format_disk_identification_summary(active_disk_identification)
    return identified_label, use_identified_label, output_identified_label, adfw_summary


def _try_identify_tosec_disk(
    *,
    request: _MergedDiskIdentificationRequest,
    active_label: str,
    active_output_label: str,
    active_adfw_index: AdfwIndex | None,
) -> _MergedDiskIdentificationResult | None:
    tosec_reporter = request.tosec_reporter_type(stream=request.stream, enabled=not request.brief)
    try:
        tosec_matches = request.identify_adf_by_md5(
            request.adf_md5,
            index=request.preloaded_tosec_index,
            timings=request.tosec_timings,
        )
    except Exception as exc:
        tosec_reporter.finish()
        print(f"  TOSEC ID: {request.paint(f'skipped ({exc})', 'track')}")
        return None

    tosec_reporter.finish()
    if not tosec_matches:
        print(f"  TOSEC ID: {request.paint('no match', 'track')}")
        return None

    active_disk_identification = request.disk_identification_payload(
        request.adf_md5,
        adf_crc32=request.adf_crc32,
        tosec_matches=tosec_matches,
    )
    identified_label = request.disk_identification_label(active_disk_identification)
    if identified_label is not None:
        active_label = identified_label
    output_identified_label = request.disk_identification_output_label(active_disk_identification)
    if output_identified_label is not None:
        active_output_label = output_identified_label
    summary = request.format_disk_identification_summary(active_disk_identification)
    if summary is None:
        print(f"  TOSEC ID: {request.paint('no match', 'track')}")
    else:
        print(f"  TOSEC ID: {request.paint(summary, 'ok')}")
    return _MergedDiskIdentificationResult(
        label=active_label,
        output_label=active_output_label,
        disk_identification=active_disk_identification,
        adfw_index=active_adfw_index,
    )


def _identify_merged_disk(*, request: _MergedDiskIdentificationRequest) -> _MergedDiskIdentificationResult:
    if not request.identify_disk:
        return _MergedDiskIdentificationResult(
            label=request.label,
            output_label=request.output_label,
            disk_identification=request.disk_identification,
            adfw_index=request.adfw_index,
        )

    active_label = request.label
    active_output_label = request.output_label
    active_disk_identification = request.disk_identification
    active_adfw_index = request.adfw_index

    tosec_result = _try_identify_tosec_disk(
        request=request,
        active_label=active_label,
        active_output_label=active_output_label,
        active_adfw_index=active_adfw_index,
    )
    if tosec_result is not None:
        return tosec_result

    adfw_reporter = request.adfw_reporter_type(stream=request.stream, enabled=not request.brief)
    adfw_similarity_threshold = request.effective_adfw_similarity_threshold(
        correct_tracks=request.correct_tracks,
        bad_tracks=request.bad_tracks,
    )
    adfw_query_metadata = _require_adfw_query_metadata(request)
    adfw_total_started = time.perf_counter() if request.adfw_timings is not None else 0.0
    try:
        if active_adfw_index is None:
            active_adfw_index = request.load_or_build_adfw_index(
                progress=adfw_reporter,
                on_cache_load=adfw_reporter.notify_loading,
                timings=request.adfw_timings,
            )
        full_adfw_matches = request.identify_adf_with_adfw(
            adfw_query_metadata,
            index=active_adfw_index,
            similarity_threshold=0.0,
            present_track_nrs=request.adfw_present_track_nrs,
            ignored_track_nrs=request.adfw_ignored_track_nrs,
            include_similarity_matches_for_exact=True,
            timings=request.adfw_timings,
        )
    except Exception as exc:
        adfw_reporter.finish()
        print(f"  ADF-W ID: {request.paint(f'skipped ({exc})', 'track')}")
        return _MergedDiskIdentificationResult(
            label=active_label,
            output_label=active_output_label,
            disk_identification=active_disk_identification,
            adfw_index=active_adfw_index,
        )

    adfw_reporter.finish()
    active_disk_identification = _record_merge_timing(
        lambda: _build_merged_disk_identification(
            request=request,
            active_adfw_index=active_adfw_index,
            full_adfw_matches=full_adfw_matches,
            adfw_query_metadata=adfw_query_metadata,
            adfw_similarity_threshold=adfw_similarity_threshold,
        ),
        timings=request.adfw_timings,
        seconds_attr="payload_seconds",
        measured_attr="payload_measured",
        counts_as_postprocess=True,
    )
    identified_label, use_identified_label, output_identified_label, adfw_summary = _record_merge_timing(
        lambda: _resolve_adfw_result_metadata(
            request=request,
            active_label=active_label,
            active_disk_identification=active_disk_identification,
        ),
        timings=request.adfw_timings,
        seconds_attr="summary_seconds",
        measured_attr="summary_measured",
        counts_as_postprocess=True,
    )
    if use_identified_label:
        active_label = identified_label
    if use_identified_label and output_identified_label is not None:
        active_output_label = output_identified_label
    if request.adfw_timings is not None:
        request.adfw_timings.total_seconds += time.perf_counter() - adfw_total_started
        request.adfw_timings.total_measured = True
    top_adfw_matches = full_adfw_matches if request.verbose else ()
    if adfw_summary is None:
        print(f"  ADF-W ID: {request.paint('no similar match', 'track')}")
        if request.verbose:
            request.print_adfw_top_candidates(top_adfw_matches, limit=request.top_candidate_limit)
    else:
        print(f"  ADF-W ID: {request.paint(adfw_summary, 'ok')}")
        adfw_payload = (active_disk_identification or {}).get("adfw")
        exact_match = adfw_payload.get("exact_match") if isinstance(adfw_payload, dict) else None
        if isinstance(exact_match, dict):
            match_method = str(exact_match["match_method"]).upper()
            exact_name = str(exact_match["name"])
            print(f"  ADF-W {match_method} match: {request.paint(exact_name, 'ok')}")
        if request.verbose:
            mismatched_tracks = _adfw_mismatched_track_labels(
                adf_data=request.adf_data,
                best_match=top_adfw_matches[0] if top_adfw_matches else None,
                adfw_index=active_adfw_index,
            )
            if mismatched_tracks:
                mismatch_summary = ", ".join(mismatched_tracks)
                print(f"    {request.paint(f'ADF-W mismatched tracks: {mismatch_summary}', 'track')}")
            request.print_adfw_top_candidates(top_adfw_matches, limit=request.top_candidate_limit)

    return _MergedDiskIdentificationResult(
        label=active_label,
        output_label=active_output_label,
        disk_identification=active_disk_identification,
        adfw_index=active_adfw_index,
        adfw_best_match=full_adfw_matches[0] if full_adfw_matches else None,
    )
