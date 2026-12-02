from __future__ import annotations

import binascii
import hashlib
import os
import pickle
import re
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

import numpy as np

from ._database_paths import default_databases_dir
from ._source_manifest import SourceManifest, build_source_manifest
from .amigados_verify import (
    DOS_ROOT_BLOCK_INDEX,
    UNKNOWN_DISK_LABEL,
    build_dos_block_usage_map,
    get_root_bitmap_block_index,
    get_root_disk_name,
    is_valid_dos_root_block,
    normalize_disk_label,
)
from .compressed_io import compress_bytes, decompress_bytes
from .constants import SECTORS_PER_TRACK
from .floppy_restore import bad_sector_marker_bytes

_CACHE_VERSION = 12
_CACHE_NAME = "adfw.cache"
_ADF_SECTOR_SIZE = 512
_ADF_TRACK_SIZE = SECTORS_PER_TRACK * _ADF_SECTOR_SIZE
_ADFW_SIGNATURE_HEX_LENGTH = 960
_ADFW_TRACK_COUNT = (_ADFW_SIGNATURE_HEX_LENGTH // 12) * 2
_ADFW_HASH_HEX_MIN_LENGTH = 8
_ADFW_DOSCOPY_CRC32_HEX_OFFSET = 8
_ADFW_BAMCOPY_CRC32_HEX_OFFSET = 16
_UINT16_BUCKET_COUNT = 65536
_UINT16_OFFSET_COUNT = _UINT16_BUCKET_COUNT + 1
_CRC16_EXTRA_FINALIZATION_ROUNDS = 176
_CRC16_POLY = 0xA001
_ADFW_PROGRESS_STEPS_PER_FILE = 3
_ADFW_PROGRESS_FINALIZATION_STEPS = 2
_ADFW_PROGRESS_CACHE_WRITE_STEPS = 1
_ADFW_SCENE_SPLIT = " - "
_ADFW_PREFIX_MIN_OCCURRENCES = 20
_ADFW_SINGLE_SEGMENT_PREFIX_MIN_DISTINCT_SUFFIXES = 5
_ADFW_SINGLE_SEGMENT_PREFIX_HIGH_DISTINCT_SUFFIXES = 100
_ADFW_SINGLE_SEGMENT_PREFIX_COLLECTION_PATTERN = re.compile(
    r"\b(?:archive|backup|cd|collection|compilation|coverdisk|mag|magazine|pack|part|scene|vol(?:ume)?|issue)\b",
    re.IGNORECASE,
)
_ADFW_TRAILING_DISK_SEGMENT_PATTERN = re.compile(
    r"(?:disk|disc|side)\s+[a-z0-9]+(?:\s+of\s+[a-z0-9]+)?",
    re.IGNORECASE,
)
_ADFW_TRAILING_PAREN_DISK_TAG_PATTERN = re.compile(
    r"\s*\((?:disk|disc|side)\s+[a-z0-9]+(?:\s+of\s+[a-z0-9]+)?\)\s*$",
    re.IGNORECASE,
)
_ADFW_TRAILING_INLINE_DISK_TAG_PATTERN = re.compile(
    r"\s+(?:disk|disc|side)\s+[a-z0-9]+(?:\s+of\s+[a-z0-9]+)?\s*$",
    re.IGNORECASE,
)
_ADFW_BRACKET_TAG_PATTERN = re.compile(r"\[[^][]*\]")
_ADFW_ROOTBLOCK_KEY_SPLIT_PATTERN = re.compile(r"[^a-z0-9]+")
_BAD_SECTOR_MARKER = bad_sector_marker_bytes(512)
_DOSCOPY_CLEAR_FILLER = 0xDEADFEED
_DOSCOPY_CLEAR_ULONG_OFFSETS = (
    20,
    312,
    420,
    424,
    428,
    484,
    488,
    492,
)
_DOSCOPY_CLEAR_NAME_OFFSET = 432
_DOSCOPY_CLEAR_NAME_LENGTH = 32


def _build_crc16_table() -> tuple[int, ...]:
    table: list[int] = []
    for index in range(256):
        crc = index
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ _CRC16_POLY
            else:
                crc >>= 1
        table.append(crc)
    return tuple(table)


_CRC16_TABLE = _build_crc16_table()


@dataclass(frozen=True, slots=True)
class AdfwTrackSignature:
    track_nr: int
    crc16: int


@dataclass(frozen=True, slots=True)
class _ParsedAdfwRow:
    name: str
    adf_crc32: int | None
    doscopy_crc32: int | None
    bamcopy_crc32: int | None
    signature_bytes: bytes


@dataclass(frozen=True, slots=True)
class AdfwBuildProgress:
    current_file: int
    total_files: int
    source_path: Path
    entry_count: int
    completed_steps: int = 0
    total_steps: int = 0
    label: str = "Building ADF-W index"


@dataclass(frozen=True, slots=True)
class AdfwBuildStageTimings:
    source_path: Path
    load_seconds: float
    parse_seconds: float
    build_seconds: float
    crc16_sort_seconds: float
    row_count: int
    disk_count: int


@dataclass(frozen=True, slots=True)
class AdfwMatch:
    disk_id: int
    name: str
    matched_tracks: int
    total_tracks: int
    similarity_ratio: float
    match_method: str = "track_similarity"


@dataclass(frozen=True, slots=True)
class AdfwIndex:
    disk_names: tuple[str, ...]
    adf_crc32_np: np.ndarray
    doscopy_crc32_np: np.ndarray
    bamcopy_crc32_np: np.ndarray
    frequent_prefixes: tuple[str, ...]
    crc16_name_ids: np.ndarray
    crc16_offsets: np.ndarray
    source_manifest: SourceManifest
    # Shape: (n_disks, _ADFW_TRACK_COUNT), dtype uint16.
    adf_crc32_exact_values_np: np.ndarray
    adf_crc32_exact_disk_ids_np: np.ndarray
    doscopy_crc32_exact_values_np: np.ndarray
    doscopy_crc32_exact_disk_ids_np: np.ndarray
    bamcopy_crc32_exact_values_np: np.ndarray
    bamcopy_crc32_exact_disk_ids_np: np.ndarray
    disk_signatures_np: np.ndarray


@dataclass(slots=True)
class AdfwQueryTimings:
    load_seconds: float = 0.0
    prepare_seconds: float = 0.0
    prepare_adf_crc32_seconds: float = 0.0
    prepare_doscopy_crc32_seconds: float = 0.0
    prepare_bamcopy_crc32_seconds: float = 0.0
    prepare_track_signatures_seconds: float = 0.0
    adf_crc32_query_seconds: float = 0.0
    doscopy_crc32_query_seconds: float = 0.0
    bamcopy_crc32_query_seconds: float = 0.0
    similarity_query_seconds: float = 0.0
    postprocess_seconds: float = 0.0
    filter_threshold_seconds: float = 0.0
    candidate_extension_seconds: float = 0.0
    payload_seconds: float = 0.0
    summary_seconds: float = 0.0
    total_seconds: float = 0.0
    load_measured: bool = False
    prepare_measured: bool = False
    prepare_adf_crc32_measured: bool = False
    prepare_doscopy_crc32_measured: bool = False
    prepare_bamcopy_crc32_measured: bool = False
    prepare_track_signatures_measured: bool = False
    adf_crc32_query_measured: bool = False
    doscopy_crc32_query_measured: bool = False
    bamcopy_crc32_query_measured: bool = False
    similarity_query_measured: bool = False
    postprocess_measured: bool = False
    filter_threshold_measured: bool = False
    candidate_extension_measured: bool = False
    payload_measured: bool = False
    summary_measured: bool = False
    total_measured: bool = False


@dataclass(frozen=True, slots=True)
class AdfTrackMetadata:
    track_nr: int
    crc16: int
    sum16: int


@dataclass(frozen=True, slots=True)
class AdfIdentificationMetadata:
    adf_size: int
    bootblock_dword0: int | None
    rootblock_disk_name: str | None
    md5_hex: str
    adf_crc32: int
    doscopy_crc32: int | None
    bamcopy_crc32: int | None
    tracks: tuple[AdfTrackMetadata, ...]
    ignored_track_nrs: tuple[int, ...] = ()


def _split_adfw_name_segments(name: str) -> tuple[str, ...]:
    segments: list[str] = []
    bracket_depth = 0
    paren_depth = 0
    segment_start = 0
    index = 0

    while index < len(name):
        char = name[index]
        if char == "[":
            bracket_depth += 1
        elif char == "]" and bracket_depth > 0:
            bracket_depth -= 1
        elif char == "(":
            paren_depth += 1
        elif char == ")" and paren_depth > 0:
            paren_depth -= 1

        if bracket_depth == 0 and paren_depth == 0 and name.startswith(_ADFW_SCENE_SPLIT, index):
            segment = name[segment_start:index].strip()
            if segment:
                segments.append(segment)
            index += len(_ADFW_SCENE_SPLIT)
            segment_start = index
            continue
        index += 1

    tail = name[segment_start:].strip()
    if tail:
        segments.append(tail)
    return tuple(segments)


def _single_segment_prefix_suffix_key(segments: Sequence[str]) -> str | None:
    if len(segments) <= 1:
        return None

    suffix_segments = list(segments[1:])
    while suffix_segments and _ADFW_TRAILING_DISK_SEGMENT_PATTERN.fullmatch(suffix_segments[-1].strip()):
        suffix_segments.pop()
    if not suffix_segments:
        return None

    suffix = _ADFW_SCENE_SPLIT.join(suffix_segments).strip()
    suffix = _ADFW_BRACKET_TAG_PATTERN.sub("", suffix)
    while True:
        stripped = _ADFW_TRAILING_PAREN_DISK_TAG_PATTERN.sub("", suffix).strip()
        if stripped == suffix:
            break
        suffix = stripped
    suffix = _ADFW_TRAILING_INLINE_DISK_TAG_PATTERN.sub("", suffix)
    suffix = " ".join(suffix.split()).strip(" -")
    if not suffix:
        return None
    return suffix.casefold()


def _is_collection_like_single_segment_prefix(prefix: str) -> bool:
    return _ADFW_SINGLE_SEGMENT_PREFIX_COLLECTION_PATTERN.search(prefix) is not None


def _collect_frequent_name_prefixes(
    disk_names: Sequence[str], *, min_occurrences: int = _ADFW_PREFIX_MIN_OCCURRENCES
) -> tuple[str, ...]:
    prefix_counts: dict[str, int] = {}
    single_segment_suffix_keys: dict[str, set[str]] = {}
    for disk_name in disk_names:
        segments = _split_adfw_name_segments(disk_name)
        if len(segments) <= 1:
            continue
        suffix_key = _single_segment_prefix_suffix_key(segments)
        if suffix_key is not None:
            single_segment_suffix_keys.setdefault(segments[0], set()).add(suffix_key)
        for end in range(1, len(segments)):
            prefix = _ADFW_SCENE_SPLIT.join(segments[:end])
            prefix_counts[prefix] = prefix_counts.get(prefix, 0) + 1

    frequent_prefixes = []
    for prefix, count in prefix_counts.items():
        if count <= min_occurrences:
            continue
        if _ADFW_SCENE_SPLIT not in prefix:
            distinct_suffixes = len(single_segment_suffix_keys.get(prefix, ()))
            if distinct_suffixes < _ADFW_SINGLE_SEGMENT_PREFIX_MIN_DISTINCT_SUFFIXES:
                continue
            if (
                distinct_suffixes < _ADFW_SINGLE_SEGMENT_PREFIX_HIGH_DISTINCT_SUFFIXES
                and not _is_collection_like_single_segment_prefix(prefix)
            ):
                continue
        frequent_prefixes.append(prefix)
    frequent_prefixes.sort(key=lambda prefix: (-prefix.count(_ADFW_SCENE_SPLIT), -len(prefix), prefix.casefold()))
    return tuple(frequent_prefixes)


def default_adfw_dir() -> Path:
    return default_databases_dir() / "ADF-W"


def default_adfw_cache_path() -> Path:
    return default_databases_dir() / _CACHE_NAME


def load_or_build_adfw_index(
    *,
    adfw_dir: Path | None = None,
    cache_path: Path | None = None,
    progress: Callable[[AdfwBuildProgress], None] | None = None,
    on_cache_load: Callable[[], None] | None = None,
    timings: AdfwQueryTimings | None = None,
) -> AdfwIndex:
    load_started = time.perf_counter() if timings is not None else 0.0
    resolved_adfw_dir = adfw_dir or default_adfw_dir()
    resolved_cache_path = cache_path or default_adfw_cache_path()
    manifest = _build_source_manifest(resolved_adfw_dir)
    if on_cache_load is not None and resolved_cache_path.exists():
        on_cache_load()
    cached = _load_adfw_index_from_cache(
        resolved_cache_path,
        expected_manifest=manifest,
        skip_manifest_validation=not manifest,
    )
    if cached is not None:
        if timings is not None:
            timings.load_seconds += time.perf_counter() - load_started
            timings.load_measured = True
        return cached
    index = build_adfw_index(resolved_adfw_dir, progress=progress)
    total_steps = _adfw_total_progress_steps(len(manifest))
    if progress is not None:
        progress(
            AdfwBuildProgress(
                current_file=len(manifest),
                total_files=len(manifest),
                source_path=resolved_cache_path,
                entry_count=len(index.disk_names),
                completed_steps=max(0, total_steps - 1),
                total_steps=total_steps,
                label="Writing ADF-W cache",
            )
        )
    _write_adfw_index_cache(resolved_cache_path, index)
    if progress is not None:
        progress(
            AdfwBuildProgress(
                current_file=len(manifest),
                total_files=len(manifest),
                source_path=resolved_cache_path,
                entry_count=len(index.disk_names),
                completed_steps=total_steps,
                total_steps=total_steps,
                label="Writing ADF-W cache",
            )
        )
    if timings is not None:
        timings.load_seconds += time.perf_counter() - load_started
        timings.load_measured = True
    return index


def _record_adfw_stage_timing(
    func: Callable[[], object],
    *,
    timings: AdfwQueryTimings | None,
    seconds_attr: str,
    measured_attr: str,
    counts_as_prepare: bool = False,
) -> object:
    started = time.perf_counter() if timings is not None else 0.0
    result = func()
    if timings is None:
        return result
    elapsed = time.perf_counter() - started
    setattr(timings, seconds_attr, getattr(timings, seconds_attr) + elapsed)
    setattr(timings, measured_attr, True)
    if counts_as_prepare:
        timings.prepare_seconds += elapsed
        timings.prepare_measured = True
    return result


def _collect_candidate_disk_ids(
    active_index: AdfwIndex,
    active_query_signatures: Sequence[AdfwTrackSignature],
) -> set[int]:
    candidate_ids: set[int] = set()
    for signature in active_query_signatures:
        candidate_ids.update(_posting_bucket(active_index.crc16_name_ids, active_index.crc16_offsets, signature.crc16))
    return candidate_ids


def _build_similarity_matches(
    *,
    active_index: AdfwIndex,
    active_query_signatures: Sequence[AdfwTrackSignature],
    candidate_ids: set[int],
    cylinder_credit: int,
    similarity_threshold: float,
    total_tracks: int,
    rootblock_disk_name: str | None,
) -> tuple[AdfwMatch, ...]:
    candidate_arr = np.array(sorted(candidate_ids), dtype=np.int32)
    informative_track_indices = np.array([sig.track_nr for sig in active_query_signatures], dtype=np.int32)
    query_values = np.array([sig.crc16 for sig in active_query_signatures], dtype=np.uint16)
    cand_sigs = active_index.disk_signatures_np[candidate_arr][:, informative_track_indices]
    matched_counts = (cand_sigs == query_values).sum(axis=1).tolist()

    matches: list[AdfwMatch] = []
    for disk_id, raw_matched_tracks in zip(candidate_arr.tolist(), matched_counts, strict=True):
        matched_tracks = raw_matched_tracks + cylinder_credit
        similarity_ratio = matched_tracks / total_tracks
        if similarity_ratio <= similarity_threshold:
            continue
        matches.append(
            AdfwMatch(
                disk_id=disk_id,
                name=active_index.disk_names[disk_id],
                matched_tracks=matched_tracks,
                total_tracks=total_tracks,
                similarity_ratio=similarity_ratio,
            )
        )

    rootblock_key = _rootblock_label_key(rootblock_disk_name)
    matches.sort(key=lambda match: _match_sort_key(match, rootblock_key=rootblock_key))
    return tuple(matches)


def build_adfw_index(
    adfw_dir: Path,
    *,
    progress: Callable[[AdfwBuildProgress], None] | None = None,
    db_paths: Sequence[Path] | None = None,
    timing_stream: TextIO | None = None,
) -> AdfwIndex:
    db_files = list(db_paths) if db_paths is not None else sorted(adfw_dir.glob("*.db"))
    total_progress_steps = _adfw_total_progress_steps(len(db_files))
    disk_names: list[str] = []
    adf_crc32s: list[int] = []
    doscopy_crc32s: list[int] = []
    bamcopy_crc32s: list[int] = []
    disk_signatures: list[bytes] = []
    parsed_row_count = 0

    for file_index, db_path in enumerate(db_files, start=1):
        file_base_step = (file_index - 1) * _ADFW_PROGRESS_STEPS_PER_FILE
        load_started = time.perf_counter()
        raw_bytes = db_path.read_bytes()
        load_seconds = time.perf_counter() - load_started
        if progress is not None:
            progress(
                AdfwBuildProgress(
                    current_file=file_index,
                    total_files=len(db_files),
                    source_path=db_path,
                    entry_count=parsed_row_count,
                    completed_steps=file_base_step + 1,
                    total_steps=total_progress_steps,
                    label="Loading ADF-W DB files",
                )
            )

        parse_started = time.perf_counter()
        parsed_rows = _parse_adfw_file(raw_bytes, source_db=db_path.name)
        parse_seconds = time.perf_counter() - parse_started
        if progress is not None:
            progress(
                AdfwBuildProgress(
                    current_file=file_index,
                    total_files=len(db_files),
                    source_path=db_path,
                    entry_count=parsed_row_count,
                    completed_steps=file_base_step + 2,
                    total_steps=total_progress_steps,
                    label="Parsing ADF-W DB files",
                )
            )

        build_started = time.perf_counter()
        for parsed_row in parsed_rows:
            disk_names.append(parsed_row.name)
            adf_crc32s.append(-1 if parsed_row.adf_crc32 is None else parsed_row.adf_crc32)
            doscopy_crc32s.append(-1 if parsed_row.doscopy_crc32 is None else parsed_row.doscopy_crc32)
            bamcopy_crc32s.append(-1 if parsed_row.bamcopy_crc32 is None else parsed_row.bamcopy_crc32)
            disk_signatures.append(parsed_row.signature_bytes)
        build_seconds = time.perf_counter() - build_started

        parsed_row_count += len(parsed_rows)
        _report_adfw_build_stage_timings(
            AdfwBuildStageTimings(
                source_path=db_path,
                load_seconds=load_seconds,
                parse_seconds=parse_seconds,
                build_seconds=build_seconds,
                crc16_sort_seconds=0.0,
                row_count=len(parsed_rows),
                disk_count=len(disk_names),
            ),
            stream=timing_stream,
        )

        if progress is not None:
            progress(
                AdfwBuildProgress(
                    current_file=file_index,
                    total_files=len(db_files),
                    source_path=db_path,
                    entry_count=parsed_row_count,
                    completed_steps=file_base_step + _ADFW_PROGRESS_STEPS_PER_FILE,
                    total_steps=total_progress_steps,
                    label="Building ADF-W metadata index",
                )
            )

    # Build compact numpy signature array from raw bytes: shape (n_disks, TRACK_COUNT), native uint16.
    np_build_started = time.perf_counter()
    n_disks = len(disk_names)
    adf_crc32_np = np.array(adf_crc32s, dtype=np.int64)
    doscopy_crc32_np = np.array(doscopy_crc32s, dtype=np.int64)
    bamcopy_crc32_np = np.array(bamcopy_crc32s, dtype=np.int64)
    adf_crc32_exact_values_np, adf_crc32_exact_disk_ids_np = _build_exact_crc32_lookup(adf_crc32_np)
    doscopy_crc32_exact_values_np, doscopy_crc32_exact_disk_ids_np = _build_exact_crc32_lookup(doscopy_crc32_np)
    bamcopy_crc32_exact_values_np, bamcopy_crc32_exact_disk_ids_np = _build_exact_crc32_lookup(bamcopy_crc32_np)
    sig_np = _signatures_to_numpy(disk_signatures, n_disks)

    # Vectorised extraction of informative (non-zero) track entries.
    informative = sig_np != 0  # (n_disks, TRACK_COUNT) bool
    disk_id_grid = np.broadcast_to(
        np.arange(n_disks, dtype=np.uint32)[:, np.newaxis],
        (n_disks, _ADFW_TRACK_COUNT),
    )
    crc16_values_np = sig_np[informative]
    crc16_name_ids_np = disk_id_grid[informative]
    np_build_seconds = time.perf_counter() - np_build_started
    if progress is not None:
        progress(
            AdfwBuildProgress(
                current_file=len(db_files),
                total_files=len(db_files),
                source_path=db_files[-1] if db_files else adfw_dir,
                entry_count=parsed_row_count,
                completed_steps=len(db_files) * _ADFW_PROGRESS_STEPS_PER_FILE + 1,
                total_steps=total_progress_steps,
                label="Preparing ADF-W signatures",
            )
        )

    crc16_sort_started = time.perf_counter()
    sorted_crc16_name_ids, crc16_offsets = _build_uint16_posting_list_np(crc16_values_np, crc16_name_ids_np)
    crc16_sort_seconds = time.perf_counter() - crc16_sort_started
    if progress is not None:
        progress(
            AdfwBuildProgress(
                current_file=len(db_files),
                total_files=len(db_files),
                source_path=db_files[-1] if db_files else adfw_dir,
                entry_count=parsed_row_count,
                completed_steps=len(db_files) * _ADFW_PROGRESS_STEPS_PER_FILE + 2,
                total_steps=total_progress_steps,
                label="Building ADF-W CRC16 postings",
            )
        )

    if progress is not None:
        progress(
            AdfwBuildProgress(
                current_file=len(db_files),
                total_files=len(db_files),
                source_path=db_files[-1] if db_files else adfw_dir,
                entry_count=parsed_row_count,
                completed_steps=len(db_files) * _ADFW_PROGRESS_STEPS_PER_FILE + _ADFW_PROGRESS_FINALIZATION_STEPS,
                total_steps=total_progress_steps,
                label="Building ADF-W CRC16 postings",
            )
        )

    if timing_stream is not None:
        timing_stream.write(
            f"ADF-W posting finalization: np_unpack={np_build_seconds:.3f}s, "
            f"crc16_sort={crc16_sort_seconds:.3f}s, "
            f"crc16_postings={len(sorted_crc16_name_ids)}, "
            f"disks={len(disk_names)}\n"
        )
        timing_stream.flush()

    return AdfwIndex(
        disk_names=tuple(disk_names),
        adf_crc32_np=adf_crc32_np,
        doscopy_crc32_np=doscopy_crc32_np,
        bamcopy_crc32_np=bamcopy_crc32_np,
        frequent_prefixes=_collect_frequent_name_prefixes(disk_names),
        crc16_name_ids=sorted_crc16_name_ids,
        crc16_offsets=crc16_offsets,
        source_manifest=_build_manifest_from_paths(db_files),
        adf_crc32_exact_values_np=adf_crc32_exact_values_np,
        adf_crc32_exact_disk_ids_np=adf_crc32_exact_disk_ids_np,
        doscopy_crc32_exact_values_np=doscopy_crc32_exact_values_np,
        doscopy_crc32_exact_disk_ids_np=doscopy_crc32_exact_disk_ids_np,
        bamcopy_crc32_exact_values_np=bamcopy_crc32_exact_values_np,
        bamcopy_crc32_exact_disk_ids_np=bamcopy_crc32_exact_disk_ids_np,
        disk_signatures_np=sig_np,
    )


def build_adfw_index_for_file(
    db_path: Path,
    *,
    timing_stream: TextIO | None = None,
) -> AdfwIndex:
    return build_adfw_index(db_path.parent, db_paths=(db_path,), timing_stream=timing_stream)


def build_adf_identification_metadata(
    adf_bytes: bytes,
    *,
    timings: AdfwQueryTimings | None = None,
) -> AdfIdentificationMetadata:
    adf_crc32 = _record_adfw_stage_timing(
        lambda: binascii.crc32(adf_bytes) & 0xFFFFFFFF,
        timings=timings,
        seconds_attr="prepare_adf_crc32_seconds",
        measured_attr="prepare_adf_crc32_measured",
        counts_as_prepare=True,
    )
    doscopy_crc32 = _record_adfw_stage_timing(
        lambda: _calculate_adf_doscopy_crc32(adf_bytes),
        timings=timings,
        seconds_attr="prepare_doscopy_crc32_seconds",
        measured_attr="prepare_doscopy_crc32_measured",
        counts_as_prepare=True,
    )
    bamcopy_crc32 = _record_adfw_stage_timing(
        lambda: _calculate_adf_bamcopy_crc32(adf_bytes),
        timings=timings,
        seconds_attr="prepare_bamcopy_crc32_seconds",
        measured_attr="prepare_bamcopy_crc32_measured",
        counts_as_prepare=True,
    )
    track_metadata = _record_adfw_stage_timing(
        lambda: compute_adf_track_metadata(adf_bytes),
        timings=timings,
        seconds_attr="prepare_track_signatures_seconds",
        measured_attr="prepare_track_signatures_measured",
        counts_as_prepare=True,
    )
    return AdfIdentificationMetadata(
        adf_size=len(adf_bytes),
        bootblock_dword0=_bootblock_dword0(adf_bytes),
        rootblock_disk_name=_extract_root_disk_name(adf_bytes),
        md5_hex=hashlib.md5(adf_bytes).hexdigest(),
        adf_crc32=adf_crc32,
        doscopy_crc32=doscopy_crc32,
        bamcopy_crc32=bamcopy_crc32,
        tracks=track_metadata,
        ignored_track_nrs=_detect_bad_track_nrs(adf_bytes),
    )


def identify_adf_with_adfw_metadata(
    metadata: AdfIdentificationMetadata,
    *,
    adfw_dir: Path | None = None,
    cache_path: Path | None = None,
    progress: Callable[[AdfwBuildProgress], None] | None = None,
    similarity_threshold: float = 0.55,
    index: AdfwIndex | None = None,
    present_track_nrs: Sequence[int] | None = None,
    ignored_track_nrs: Sequence[int] | None = None,
    include_similarity_matches_for_exact: bool = False,
    timings: AdfwQueryTimings | None = None,
) -> tuple[AdfwMatch, ...]:
    if similarity_threshold < 0.0 or similarity_threshold > 1.0:
        raise ValueError("similarity_threshold must be between 0.0 and 1.0")
    active_index = (
        index
        if index is not None
        else load_or_build_adfw_index(
            adfw_dir=adfw_dir,
            cache_path=cache_path,
            progress=progress,
            timings=timings,
        )
    )
    total_tracks = _query_track_count_from_metadata(metadata)
    if total_tracks == 0:
        return ()

    exact_matches: tuple[AdfwMatch, ...] = ()
    exact_disk_ids = _record_adfw_stage_timing(
        lambda: _exact_crc32_disk_ids(
            active_index.adf_crc32_exact_values_np,
            active_index.adf_crc32_exact_disk_ids_np,
            metadata.adf_crc32,
        ),
        timings=timings,
        seconds_attr="adf_crc32_query_seconds",
        measured_attr="adf_crc32_query_measured",
    )
    if len(exact_disk_ids) > 0:
        exact_matches = _exact_adfw_crc32_matches(
            active_index,
            exact_disk_ids=exact_disk_ids,
            total_tracks=total_tracks,
            match_method="crc32",
            rootblock_disk_name=metadata.rootblock_disk_name,
        )
        if not include_similarity_matches_for_exact:
            return exact_matches

    if not exact_matches and metadata.doscopy_crc32 is not None:
        doscopy_disk_ids = _record_adfw_stage_timing(
            lambda: _exact_crc32_disk_ids(
                active_index.doscopy_crc32_exact_values_np,
                active_index.doscopy_crc32_exact_disk_ids_np,
                metadata.doscopy_crc32,
            ),
            timings=timings,
            seconds_attr="doscopy_crc32_query_seconds",
            measured_attr="doscopy_crc32_query_measured",
        )
        if len(doscopy_disk_ids) > 0:
            exact_matches = _exact_adfw_crc32_matches(
                active_index,
                exact_disk_ids=doscopy_disk_ids,
                total_tracks=total_tracks,
                match_method="doscopy",
                rootblock_disk_name=metadata.rootblock_disk_name,
            )
            if not include_similarity_matches_for_exact:
                return exact_matches

    if not exact_matches and metadata.bamcopy_crc32 is not None:
        bamcopy_disk_ids = _record_adfw_stage_timing(
            lambda: _exact_crc32_disk_ids(
                active_index.bamcopy_crc32_exact_values_np,
                active_index.bamcopy_crc32_exact_disk_ids_np,
                metadata.bamcopy_crc32,
            ),
            timings=timings,
            seconds_attr="bamcopy_crc32_query_seconds",
            measured_attr="bamcopy_crc32_query_measured",
        )
        if len(bamcopy_disk_ids) > 0:
            exact_matches = _exact_adfw_crc32_matches(
                active_index,
                exact_disk_ids=bamcopy_disk_ids,
                total_tracks=total_tracks,
                match_method="bamcopy",
                rootblock_disk_name=metadata.rootblock_disk_name,
            )
            if not include_similarity_matches_for_exact:
                return exact_matches

    present_track_nr_set = (
        None
        if present_track_nrs is None
        else {track_nr for track_nr in present_track_nrs if 0 <= track_nr < total_tracks}
    )
    effective_ignored_track_nrs = ignored_track_nrs if ignored_track_nrs is not None else metadata.ignored_track_nrs
    ignored_track_nr_set = {
        track_nr
        for track_nr in effective_ignored_track_nrs
        if track_nr >= 0 and (present_track_nr_set is None or track_nr in present_track_nr_set)
    }
    active_query_signatures = tuple(
        AdfwTrackSignature(track_nr=track.track_nr, crc16=track.crc16)
        for track in metadata.tracks
        if present_track_nr_set is None or track.track_nr in present_track_nr_set
        if track.track_nr not in ignored_track_nr_set
    )
    if not active_query_signatures:
        return exact_matches

    ignored_cylinder_count = len({track_nr // 2 for track_nr in ignored_track_nr_set})
    cylinder_credit = max(0, len(ignored_track_nr_set) - ignored_cylinder_count)

    candidate_ids = _record_adfw_stage_timing(
        lambda: _collect_candidate_disk_ids(active_index, active_query_signatures),
        timings=timings,
        seconds_attr="similarity_query_seconds",
        measured_attr="similarity_query_measured",
    )
    if not candidate_ids:
        return exact_matches

    similarity_matches = _record_adfw_stage_timing(
        lambda: _build_similarity_matches(
            active_index=active_index,
            active_query_signatures=active_query_signatures,
            candidate_ids=candidate_ids,
            cylinder_credit=cylinder_credit,
            similarity_threshold=similarity_threshold,
            total_tracks=total_tracks,
            rootblock_disk_name=metadata.rootblock_disk_name,
        ),
        timings=timings,
        seconds_attr="similarity_query_seconds",
        measured_attr="similarity_query_measured",
    )
    if exact_matches:
        if ignored_track_nr_set and exact_matches[0].match_method != "bamcopy":
            return _merge_adfw_match_sets(
                similarity_matches,
                exact_matches,
                rootblock_disk_name=metadata.rootblock_disk_name,
            )
        return _merge_adfw_match_sets(
            exact_matches,
            similarity_matches,
            rootblock_disk_name=metadata.rootblock_disk_name,
        )
    return similarity_matches


def identify_adf_with_adfw(
    adf_bytes: bytes | AdfIdentificationMetadata,
    *,
    adfw_dir: Path | None = None,
    cache_path: Path | None = None,
    progress: Callable[[AdfwBuildProgress], None] | None = None,
    similarity_threshold: float = 0.55,
    index: AdfwIndex | None = None,
    present_track_nrs: Sequence[int] | None = None,
    ignored_track_nrs: Sequence[int] | None = None,
    include_similarity_matches_for_exact: bool = False,
    timings: AdfwQueryTimings | None = None,
) -> tuple[AdfwMatch, ...]:
    """Identify an ADF image against the ADF-W database.

    Pass a pre-built *index* to avoid reloading the cache on every call.
    """
    metadata = (
        adf_bytes
        if isinstance(adf_bytes, AdfIdentificationMetadata)
        else build_adf_identification_metadata(adf_bytes, timings=timings)
    )
    return identify_adf_with_adfw_metadata(
        metadata,
        adfw_dir=adfw_dir,
        cache_path=cache_path,
        progress=progress,
        similarity_threshold=similarity_threshold,
        index=index,
        present_track_nrs=present_track_nrs,
        ignored_track_nrs=ignored_track_nrs,
        include_similarity_matches_for_exact=include_similarity_matches_for_exact,
        timings=timings,
    )


def compute_adf_track_metadata(adf_bytes: bytes) -> tuple[AdfTrackMetadata, ...]:
    usable_length = len(adf_bytes) - (len(adf_bytes) % _ADF_TRACK_SIZE)
    track_metadata: list[AdfTrackMetadata] = []
    for track_nr, offset in enumerate(range(0, usable_length, _ADF_TRACK_SIZE)):
        track_bytes = adf_bytes[offset : offset + _ADF_TRACK_SIZE]
        track_metadata.append(
            AdfTrackMetadata(
                track_nr=track_nr,
                crc16=_calculate_crc16_wrapped(track_bytes),
                sum16=_calculate_track_sum16(track_bytes),
            )
        )
    return tuple(track_metadata)


def compute_adfw_track_signatures(adf_bytes: bytes) -> tuple[AdfwTrackSignature, ...]:
    return tuple(
        AdfwTrackSignature(track_nr=track.track_nr, crc16=track.crc16)
        for track in compute_adf_track_metadata(adf_bytes)
    )


def _query_track_count(adf_bytes: bytes, *, present_track_nrs: Sequence[int] | None) -> int:
    if present_track_nrs is not None:
        return len({track_nr for track_nr in present_track_nrs if track_nr >= 0})
    return len(adf_bytes) // _ADF_TRACK_SIZE


def _query_track_count_from_metadata(metadata: AdfIdentificationMetadata) -> int:
    return len(metadata.tracks)


def _exact_adfw_crc32_matches(
    active_index: AdfwIndex,
    *,
    exact_disk_ids: np.ndarray,
    total_tracks: int,
    match_method: str,
    rootblock_disk_name: str | None = None,
) -> tuple[AdfwMatch, ...]:
    matches = [
        AdfwMatch(
            disk_id=int(disk_id),
            name=active_index.disk_names[int(disk_id)],
            matched_tracks=total_tracks,
            total_tracks=total_tracks,
            similarity_ratio=1.0,
            match_method=match_method,
        )
        for disk_id in exact_disk_ids.tolist()
    ]
    rootblock_key = _rootblock_label_key(rootblock_disk_name)
    matches.sort(key=lambda match: _match_sort_key(match, rootblock_key=rootblock_key))
    return tuple(matches)


def _merge_adfw_match_sets(
    *match_sets: Sequence[AdfwMatch],
    rootblock_disk_name: str | None = None,
) -> tuple[AdfwMatch, ...]:
    matches_by_disk_id: dict[int, AdfwMatch] = {}
    for match_set in match_sets:
        for match in match_set:
            matches_by_disk_id.setdefault(match.disk_id, match)
    merged_matches = list(matches_by_disk_id.values())
    rootblock_key = _rootblock_label_key(rootblock_disk_name)
    merged_matches.sort(key=lambda match: _match_sort_key(match, rootblock_key=rootblock_key))
    return tuple(merged_matches)


def _parse_adfw_file(raw_bytes: bytes, *, source_db: str) -> tuple[_ParsedAdfwRow, ...]:
    rows: list[_ParsedAdfwRow] = []
    for raw_line in raw_bytes.splitlines():
        if not raw_line or raw_line.startswith(b"ADF database"):
            continue
        row = _parse_adfw_line(raw_line, source_db=source_db)
        if row is not None:
            rows.append(row)
    return tuple(rows)


def _parse_adfw_line(raw_line: bytes, *, source_db: str) -> _ParsedAdfwRow | None:
    parts = raw_line.split(b";", 4)
    if len(parts) < 5:
        return None
    signature_hex, hash_hex, _flag_bytes, _category_bytes, name_bytes = parts
    if len(signature_hex) != _ADFW_SIGNATURE_HEX_LENGTH:
        return None

    try:
        signature_bytes = binascii.unhexlify(signature_hex)
    except (binascii.Error, ValueError):
        return None

    return _ParsedAdfwRow(
        name=name_bytes.decode("utf-8", errors="replace").strip(),
        adf_crc32=_parse_adfw_crc32(hash_hex),
        doscopy_crc32=_parse_adfw_doscopy_crc32(hash_hex),
        bamcopy_crc32=_parse_adfw_bamcopy_crc32(hash_hex),
        signature_bytes=signature_bytes,
    )


def _parse_adfw_crc32(hash_hex: bytes) -> int | None:
    return _parse_adfw_hash_crc32(hash_hex, offset=0)


def _parse_adfw_doscopy_crc32(hash_hex: bytes) -> int | None:
    return _parse_adfw_hash_crc32(hash_hex, offset=_ADFW_DOSCOPY_CRC32_HEX_OFFSET)


def _parse_adfw_bamcopy_crc32(hash_hex: bytes) -> int | None:
    return _parse_adfw_hash_crc32(hash_hex, offset=_ADFW_BAMCOPY_CRC32_HEX_OFFSET)


def _parse_adfw_hash_crc32(hash_hex: bytes, *, offset: int) -> int | None:
    end_offset = offset + _ADFW_HASH_HEX_MIN_LENGTH
    if len(hash_hex) < end_offset:
        return None
    try:
        return int(hash_hex[offset:end_offset].decode("ascii"), 16)
    except ValueError:
        return None


def _build_exact_crc32_lookup(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid_mask = values >= 0
    if not np.any(valid_mask):
        return np.zeros(0, dtype=np.uint32), np.zeros(0, dtype=np.int32)

    valid_values = values[valid_mask].astype(np.uint32, copy=False)
    valid_disk_ids = np.flatnonzero(valid_mask).astype(np.int32, copy=False)
    order = np.argsort(valid_values, kind="stable")
    return valid_values[order], valid_disk_ids[order]


def _exact_crc32_disk_ids(sorted_values: np.ndarray, sorted_disk_ids: np.ndarray, query_crc32: int) -> np.ndarray:
    query_value = np.uint32(query_crc32)
    left = np.searchsorted(sorted_values, query_value, side="left")
    right = np.searchsorted(sorted_values, query_value, side="right")
    return sorted_disk_ids[left:right]


def _calculate_adf_doscopy_crc32(adf_bytes: bytes) -> int | None:
    if len(adf_bytes) <= 2 * _ADF_SECTOR_SIZE:
        return None

    root_offset = DOS_ROOT_BLOCK_INDEX * _ADF_SECTOR_SIZE
    root_end_offset = root_offset + _ADF_SECTOR_SIZE
    if root_end_offset > len(adf_bytes):
        return None

    doscopy_bytes = bytearray(adf_bytes)
    filler_bytes = _DOSCOPY_CLEAR_FILLER.to_bytes(4, "big", signed=False)
    for field_offset in _DOSCOPY_CLEAR_ULONG_OFFSETS:
        start = root_offset + field_offset
        doscopy_bytes[start : start + 4] = filler_bytes
    name_start = root_offset + _DOSCOPY_CLEAR_NAME_OFFSET
    name_end = name_start + _DOSCOPY_CLEAR_NAME_LENGTH
    doscopy_bytes[name_start:name_end] = filler_bytes * (_DOSCOPY_CLEAR_NAME_LENGTH // 4)
    return binascii.crc32(doscopy_bytes[2 * _ADF_SECTOR_SIZE :]) & 0xFFFFFFFF


def _calculate_adf_bamcopy_crc32(adf_bytes: bytes) -> int | None:
    if len(adf_bytes) <= 2 * _ADF_SECTOR_SIZE:
        return None

    root_offset = DOS_ROOT_BLOCK_INDEX * _ADF_SECTOR_SIZE
    root_end_offset = root_offset + _ADF_SECTOR_SIZE
    if root_end_offset > len(adf_bytes):
        return None

    root_payload = adf_bytes[root_offset:root_end_offset]
    if not is_valid_dos_root_block(DOS_ROOT_BLOCK_INDEX, root_payload):
        return None

    bitmap_block_index = get_root_bitmap_block_index(root_payload)
    if bitmap_block_index is None:
        return None

    bitmap_offset = bitmap_block_index * _ADF_SECTOR_SIZE
    bitmap_end_offset = bitmap_offset + _ADF_SECTOR_SIZE
    if bitmap_end_offset > len(adf_bytes):
        return None

    bitmap_payload = adf_bytes[bitmap_offset:bitmap_end_offset]
    block_usage_map = build_dos_block_usage_map(bitmap_payload)
    if block_usage_map is None:
        return None

    bamcopy_bytes = bytearray(adf_bytes)
    for block_index, is_used in block_usage_map.items():
        if is_used:
            continue
        block_offset = block_index * _ADF_SECTOR_SIZE
        block_end_offset = block_offset + _ADF_SECTOR_SIZE
        if block_end_offset > len(bamcopy_bytes):
            continue
        bamcopy_bytes[block_offset:block_end_offset] = b"\x00" * _ADF_SECTOR_SIZE
    return _calculate_adf_doscopy_crc32(bytes(bamcopy_bytes))


def _bootblock_dword0(adf_bytes: bytes) -> int | None:
    if len(adf_bytes) < 4:
        return None
    return int.from_bytes(adf_bytes[:4], "big", signed=False)


def _extract_root_disk_name(adf_bytes: bytes) -> str | None:
    root_offset = DOS_ROOT_BLOCK_INDEX * _ADF_SECTOR_SIZE
    root_end_offset = root_offset + _ADF_SECTOR_SIZE
    if root_end_offset > len(adf_bytes):
        return None
    return get_root_disk_name(adf_bytes[root_offset:root_end_offset])


def _detect_bad_track_nrs(adf_bytes: bytes) -> tuple[int, ...]:
    bad_track_nrs: set[int] = set()
    total_sectors = len(adf_bytes) // _ADF_SECTOR_SIZE
    for absolute_sector in range(total_sectors):
        start = absolute_sector * _ADF_SECTOR_SIZE
        stop = start + _ADF_SECTOR_SIZE
        if _BAD_SECTOR_MARKER in adf_bytes[start:stop]:
            bad_track_nrs.add(absolute_sector // SECTORS_PER_TRACK)
    return tuple(sorted(bad_track_nrs))


def _calculate_track_sum16(track_bytes: bytes) -> int:
    total = 0
    padded_track_bytes = track_bytes if len(track_bytes) % 2 == 0 else track_bytes + b"\x00"
    for offset in range(0, len(padded_track_bytes), 2):
        total = (total + int.from_bytes(padded_track_bytes[offset : offset + 2], "big", signed=False)) & 0xFFFF
    return total


def _signatures_to_numpy(disk_signatures: tuple[bytes, ...] | list[bytes], n_disks: int) -> np.ndarray:
    """Convert a sequence of per-disk signature bytes to a numpy array.

    Returns shape (n_disks, _ADFW_TRACK_COUNT), dtype uint16 (native endian).
    Track order follows the original upper/lower track order stored in each ADF-W row.
    """
    if n_disks == 0:
        return np.zeros((0, _ADFW_TRACK_COUNT), dtype=np.uint16)
    raw = np.frombuffer(b"".join(disk_signatures), dtype=np.dtype(">u2")).reshape(n_disks, -1, 3)
    return raw[:, :, :2].reshape(n_disks, _ADFW_TRACK_COUNT).astype(np.uint16, copy=True)


def _build_uint16_posting_list_np(
    values: np.ndarray,
    name_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a deduplicated uint16-keyed posting list using numpy sort.

    Returns (deduped_name_ids, offsets) with len(offsets) == _UINT16_OFFSET_COUNT.
    Within each bucket, duplicate disk-id entries are removed.
    """
    if len(values) == 0:
        return np.zeros(0, dtype=np.uint32), np.zeros(_UINT16_OFFSET_COUNT, dtype=np.uint32)

    # Stable lexsort: primary key = value, secondary = name_id (for dedup).
    order = np.lexsort((name_ids, values))
    sorted_v = values[order]
    sorted_n = name_ids[order]

    # Keep entries where (value, name_id) differs from the previous entry.
    keep = np.empty(len(sorted_v), dtype=bool)
    keep[0] = True
    keep[1:] = (sorted_v[1:] != sorted_v[:-1]) | (sorted_n[1:] != sorted_n[:-1])
    deduped_v = sorted_v[keep]
    deduped_n = sorted_n[keep]

    # Build offset array via cumulative bucket counts.
    counts = np.bincount(deduped_v.astype(np.int64), minlength=_UINT16_BUCKET_COUNT)
    offsets = np.zeros(_UINT16_OFFSET_COUNT, dtype=np.uint32)
    np.cumsum(counts, out=offsets[1:])

    return deduped_n.astype(np.uint32, copy=False), offsets


def _posting_bucket(sorted_name_ids: np.ndarray, offsets: np.ndarray, value: int):
    return sorted_name_ids[offsets[value] : offsets[value + 1]]


def _match_sort_key(match: AdfwMatch, *, rootblock_key: str = "") -> tuple[float, int, int, int, str]:
    return (
        -match.similarity_ratio,
        -match.matched_tracks,
        -int(_candidate_matches_rootblock(match.name, rootblock_key=rootblock_key)),
        -_label_specificity_score(match.name),
        match.name.casefold(),
    )


def _rootblock_label_key(label: str | None) -> str:
    normalized = normalize_disk_label(label)
    if normalized == UNKNOWN_DISK_LABEL:
        return ""
    parts = [part for part in _ADFW_ROOTBLOCK_KEY_SPLIT_PATTERN.split(normalized.casefold()) if part]
    return "".join(parts)


def _candidate_matches_rootblock(label: str, *, rootblock_key: str) -> bool:
    if not rootblock_key:
        return False
    candidate_key = _rootblock_label_key(label)
    if not candidate_key:
        return False
    return rootblock_key in candidate_key or candidate_key in rootblock_key


def _label_specificity_score(name: str) -> int:
    return len(name) + name.count("(") * 8 + name.count("[") * 8 + name.count(" ")


def _report_adfw_build_stage_timings(stage_timings: AdfwBuildStageTimings, *, stream: TextIO | None) -> None:
    if stream is None:
        return
    stream.write(
        f"ADF-W build timings for {stage_timings.source_path.name}: "
        f"load={stage_timings.load_seconds:.3f}s, "
        f"parse={stage_timings.parse_seconds:.3f}s, "
        f"build_lists_hash={stage_timings.build_seconds:.3f}s, "
        f"crc16_radix={stage_timings.crc16_sort_seconds:.3f}s, "
        f"rows={stage_timings.row_count}, "
        f"disks={stage_timings.disk_count}\n"
    )
    stream.flush()


def _calculate_crc16_wrapped(data: bytes) -> int:
    crc = 0
    for value in data:
        crc = _CRC16_TABLE[(crc ^ value) & 0xFF] ^ (crc >> 8)
    for _ in range(_CRC16_EXTRA_FINALIZATION_ROUNDS):
        crc = _CRC16_TABLE[crc & 0xFF] ^ (crc >> 8)
    return crc & 0xFFFF


def _decode_cached_adfw_arrays(payload: dict[str, object], *, disk_count: int) -> tuple[np.ndarray, ...] | None:
    try:
        adf_crc32_np = _decode_cached_array(payload, key="adf_crc32")
        doscopy_crc32_np = _decode_cached_array(payload, key="doscopy_crc32")
        bamcopy_crc32_np = _decode_cached_array(payload, key="bamcopy_crc32")
        disk_signatures_np = _decode_cached_array(payload, key="disk_signatures")
        crc16_offsets = _decode_delta_encoded_offsets(payload, key="crc16_offsets")
        crc16_name_ids = _decode_delta_encoded_name_ids(payload, key="crc16_name_ids", offsets=crc16_offsets)
    except Exception:
        return None

    if (
        adf_crc32_np.dtype != np.int64
        or doscopy_crc32_np.dtype != np.int64
        or bamcopy_crc32_np.dtype != np.int64
        or disk_signatures_np.dtype != np.uint16
        or crc16_name_ids.dtype != np.uint32
        or crc16_offsets.dtype != np.uint32
    ):
        return None
    if adf_crc32_np.shape != (disk_count,):
        return None
    if doscopy_crc32_np.shape != (disk_count,):
        return None
    if bamcopy_crc32_np.shape != (disk_count,):
        return None
    if disk_signatures_np.shape != (disk_count, _ADFW_TRACK_COUNT):
        return None
    if crc16_offsets.shape != (_UINT16_OFFSET_COUNT,):
        return None
    return adf_crc32_np, doscopy_crc32_np, bamcopy_crc32_np, disk_signatures_np, crc16_offsets, crc16_name_ids


def _load_adfw_index_from_cache(
    cache_path: Path,
    *,
    expected_manifest: SourceManifest,
    skip_manifest_validation: bool = False,
) -> AdfwIndex | None:
    if not cache_path.exists():
        return None
    try:
        payload = pickle.loads(decompress_bytes(cache_path.read_bytes()))
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("version") != _CACHE_VERSION:
        return None
    manifest = payload.get("source_manifest")
    if not skip_manifest_validation and manifest != expected_manifest:
        return None

    disk_names = payload.get("disk_names")
    if not isinstance(disk_names, tuple):
        return None
    frequent_prefixes = payload.get("frequent_prefixes")
    if not isinstance(frequent_prefixes, tuple):
        return None
    decoded_arrays = _decode_cached_adfw_arrays(payload, disk_count=len(disk_names))
    if decoded_arrays is None:
        return None
    adf_crc32_np, doscopy_crc32_np, bamcopy_crc32_np, disk_signatures_np, crc16_offsets, crc16_name_ids = decoded_arrays
    adf_crc32_exact_values_np, adf_crc32_exact_disk_ids_np = _build_exact_crc32_lookup(adf_crc32_np)
    doscopy_crc32_exact_values_np, doscopy_crc32_exact_disk_ids_np = _build_exact_crc32_lookup(doscopy_crc32_np)
    bamcopy_crc32_exact_values_np, bamcopy_crc32_exact_disk_ids_np = _build_exact_crc32_lookup(bamcopy_crc32_np)
    try:
        return AdfwIndex(
            disk_names=disk_names,
            adf_crc32_np=adf_crc32_np,
            doscopy_crc32_np=doscopy_crc32_np,
            bamcopy_crc32_np=bamcopy_crc32_np,
            frequent_prefixes=frequent_prefixes,
            crc16_name_ids=crc16_name_ids,
            crc16_offsets=crc16_offsets,
            source_manifest=manifest,
            adf_crc32_exact_values_np=adf_crc32_exact_values_np,
            adf_crc32_exact_disk_ids_np=adf_crc32_exact_disk_ids_np,
            doscopy_crc32_exact_values_np=doscopy_crc32_exact_values_np,
            doscopy_crc32_exact_disk_ids_np=doscopy_crc32_exact_disk_ids_np,
            bamcopy_crc32_exact_values_np=bamcopy_crc32_exact_values_np,
            bamcopy_crc32_exact_disk_ids_np=bamcopy_crc32_exact_disk_ids_np,
            disk_signatures_np=disk_signatures_np,
        )
    except Exception:
        return None


def _write_adfw_index_cache(cache_path: Path, index: AdfwIndex) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": _CACHE_VERSION,
        "source_manifest": index.source_manifest,
        "disk_names": index.disk_names,
        **_encode_cached_array(index.adf_crc32_np, key="adf_crc32"),
        **_encode_cached_array(index.doscopy_crc32_np, key="doscopy_crc32"),
        **_encode_cached_array(index.bamcopy_crc32_np, key="bamcopy_crc32"),
        "frequent_prefixes": index.frequent_prefixes,
        "entry_count": len(index.disk_names),
        "source_file_count": len(index.source_manifest),
        **_encode_cached_array(index.disk_signatures_np, key="disk_signatures"),
        **_encode_delta_encoded_offsets(index.crc16_offsets, key="crc16_offsets"),
        **_encode_delta_encoded_name_ids(index.crc16_name_ids, key="crc16_name_ids", offsets=index.crc16_offsets),
    }
    fd, temp_name = tempfile.mkstemp(prefix=cache_path.stem + ".", suffix=".tmp", dir=str(cache_path.parent))
    temp_path = Path(temp_name)
    os.close(fd)
    try:
        temp_path.write_bytes(compress_bytes(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)))
        temp_path.replace(cache_path)
    finally:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)


def _build_source_manifest(adfw_dir: Path) -> SourceManifest:
    return _build_manifest_from_paths(sorted(adfw_dir.glob("*.db")))


def _build_manifest_from_paths(paths: list[Path]) -> SourceManifest:
    return build_source_manifest(paths)


def _adfw_total_progress_steps(total_files: int) -> int:
    return (
        total_files * _ADFW_PROGRESS_STEPS_PER_FILE
        + _ADFW_PROGRESS_FINALIZATION_STEPS
        + _ADFW_PROGRESS_CACHE_WRITE_STEPS
    )


def _encode_cached_array(array: np.ndarray, *, key: str) -> dict[str, object]:
    contiguous = np.ascontiguousarray(array)
    return {
        f"{key}_dtype": contiguous.dtype.str,
        f"{key}_shape": tuple(int(dim) for dim in contiguous.shape),
        f"{key}_bytes": contiguous.tobytes(),
    }


def _decode_cached_array(payload: dict[str, object], *, key: str) -> np.ndarray:
    dtype_str = payload.get(f"{key}_dtype")
    shape = payload.get(f"{key}_shape")
    raw_bytes = payload.get(f"{key}_bytes")
    if not isinstance(dtype_str, str) or not isinstance(shape, tuple) or not isinstance(raw_bytes, bytes):
        raise ValueError(f"invalid cached array payload for {key}")
    dtype = np.dtype(dtype_str)
    return np.frombuffer(raw_bytes, dtype=dtype).reshape(shape)


def _encode_delta_encoded_name_ids(
    name_ids: np.ndarray,
    *,
    key: str,
    offsets: np.ndarray,
) -> dict[str, object]:
    contiguous = np.ascontiguousarray(name_ids, dtype=np.uint32)
    contiguous_offsets = np.ascontiguousarray(offsets, dtype=np.uint32)
    if contiguous.ndim != 1:
        raise ValueError("name_ids must be 1D")
    if contiguous_offsets.ndim != 1:
        raise ValueError("offsets must be 1D")
    if len(contiguous_offsets) == 0 or int(contiguous_offsets[-1]) != len(contiguous):
        raise ValueError("offsets do not match name_ids length")

    deltas = contiguous.copy()
    if len(deltas) > 1:
        deltas[1:] -= contiguous[:-1]

    nonempty_starts = contiguous_offsets[:-1][contiguous_offsets[1:] > contiguous_offsets[:-1]]
    if len(nonempty_starts) > 0:
        deltas[nonempty_starts.astype(np.int64)] = contiguous[nonempty_starts.astype(np.int64)]

    max_delta = int(deltas.max(initial=0))
    if max_delta <= np.iinfo(np.uint8).max:
        stored_deltas = deltas.astype(np.uint8)
    elif max_delta <= np.iinfo(np.uint16).max:
        stored_deltas = deltas.astype(np.uint16)
    else:
        stored_deltas = deltas.astype(np.uint32)
    return {
        f"{key}_dtype": stored_deltas.dtype.str,
        f"{key}_count": int(contiguous.size),
        f"{key}_bytes": stored_deltas.tobytes(),
    }


def _decode_delta_encoded_name_ids(
    payload: dict[str, object],
    *,
    key: str,
    offsets: np.ndarray,
) -> np.ndarray:
    dtype_str = payload.get(f"{key}_dtype")
    count = payload.get(f"{key}_count")
    raw_bytes = payload.get(f"{key}_bytes")
    if not isinstance(dtype_str, str) or not isinstance(count, int) or not isinstance(raw_bytes, bytes):
        raise ValueError(f"invalid cached name_ids payload for {key}")

    deltas = np.frombuffer(raw_bytes, dtype=np.dtype(dtype_str))
    if len(deltas) != count:
        raise ValueError(f"invalid cached name_ids length for {key}")
    if count == 0:
        return np.zeros(0, dtype=np.uint32)

    contiguous_offsets = np.ascontiguousarray(offsets, dtype=np.uint32)
    starts = contiguous_offsets[:-1].astype(np.int64)
    ends = contiguous_offsets[1:].astype(np.int64)
    nonempty = ends > starts
    nonempty_starts = starts[nonempty]
    nonempty_ends = ends[nonempty]

    cumulative = np.cumsum(deltas, dtype=np.uint32)
    if len(nonempty_starts) == 0:
        return cumulative

    previous_totals = np.zeros(len(nonempty_starts), dtype=np.uint32)
    if len(nonempty_starts) > 1:
        previous_totals[1:] = cumulative[nonempty_ends[:-1] - 1]
    bucket_lengths = nonempty_ends - nonempty_starts
    expanded_previous_totals = np.repeat(previous_totals, bucket_lengths)
    return cumulative - expanded_previous_totals


def _encode_delta_encoded_offsets(offsets: np.ndarray, *, key: str) -> dict[str, object]:
    contiguous = np.ascontiguousarray(offsets, dtype=np.uint32)
    if contiguous.ndim != 1:
        raise ValueError("offsets must be 1D")
    deltas = np.diff(contiguous, prepend=np.uint32(0))
    max_delta = int(deltas.max(initial=0))
    if max_delta <= np.iinfo(np.uint8).max:
        stored_deltas = deltas.astype(np.uint8)
    elif max_delta <= np.iinfo(np.uint16).max:
        stored_deltas = deltas.astype(np.uint16)
    else:
        stored_deltas = deltas.astype(np.uint32)
    return {
        f"{key}_dtype": stored_deltas.dtype.str,
        f"{key}_count": int(contiguous.size),
        f"{key}_bytes": stored_deltas.tobytes(),
    }


def _decode_delta_encoded_offsets(payload: dict[str, object], *, key: str) -> np.ndarray:
    dtype_str = payload.get(f"{key}_dtype")
    count = payload.get(f"{key}_count")
    raw_bytes = payload.get(f"{key}_bytes")
    if not isinstance(dtype_str, str) or not isinstance(count, int) or not isinstance(raw_bytes, bytes):
        raise ValueError(f"invalid cached offsets payload for {key}")
    deltas = np.frombuffer(raw_bytes, dtype=np.dtype(dtype_str))
    if len(deltas) != count:
        raise ValueError(f"invalid cached offsets length for {key}")
    return np.cumsum(deltas, dtype=np.uint32)
