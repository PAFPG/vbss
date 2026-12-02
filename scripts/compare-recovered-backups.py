from __future__ import annotations

# ruff: noqa: E402, I001

import argparse
import contextlib
import hashlib
import io
import re
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vbsdecode import cli_adf_ident
from vbsdecode._disk_identification_helpers import _disk_identification_label
from vbsdecode._identification_preload import _preload_identification_indexes
from vbsdecode._summary_formatting import _disk_recovery_score_bp, _format_score_percent, _format_total_score
from vbsdecode.adfw_identification import AdfwIndex, compute_adfw_track_signatures
from vbsdecode.constants import SECTORS_PER_TRACK
from vbsdecode.disk_identification import TosecIndex

_ADF_SECTOR_SIZE = 512
_FULL_ADF_TRACK_COUNT = 160
_FULL_ADF_SECTOR_COUNT = _FULL_ADF_TRACK_COUNT * SECTORS_PER_TRACK
_FULL_ADF_SIZE = _FULL_ADF_SECTOR_COUNT * _ADF_SECTOR_SIZE
_INDEX_PREFIX_PATTERN = re.compile(r"^(?P<index>\d+)\s+-\s+")
_MIN_COVERAGE_FOR_PARTIAL_PAIR_BP = 5000
_MIN_SHARED_SECTOR_MATCH_FOR_PARTIAL_PAIR_BP = 9800
_MIN_SHARED_TRACK_MATCH_FOR_PARTIAL_PAIR_BP = 9500
_MIN_NEAR_IDENTICAL_PAIR_BP = 9500


@dataclass(frozen=True)
class _EntryAnalysis:
    path: Path
    size_bytes: int
    md5_hex: str
    sector_crcs: tuple[int, ...]
    track_crc16s: tuple[int, ...]
    label: str | None
    identification_source: str | None
    identification_score_bp: int
    recovery_score_bp: int
    bad_sector_list: tuple[tuple[int, int], ...]
    underdumped: bool
    index_prefix: str | None

    @property
    def bad_sector_count(self) -> int:
        return len(self.bad_sector_list)

    @property
    def effective_identification_score_bp(self) -> int:
        if not self.underdumped:
            return self.identification_score_bp
        return min(self.identification_score_bp, self.recovery_score_bp)

    @property
    def quality_score_bp(self) -> int:
        return (self.recovery_score_bp * 2 + self.effective_identification_score_bp) // 3

    @property
    def source_rank(self) -> int:
        if self.identification_source == "tosec":
            return 2
        if self.identification_source == "adfw":
            return 1
        return 0

    @property
    def comparison_key(self) -> tuple[int, int, int, int, int, int, int]:
        return (
            self.quality_score_bp,
            1 if not self.underdumped else 0,
            self.source_rank,
            self.recovery_score_bp,
            self.effective_identification_score_bp,
            self.identification_score_bp,
            -self.bad_sector_count,
            self.size_bytes,
        )


@dataclass(frozen=True)
class _PairCandidate:
    left_index: int
    right_index: int
    matching_sectors: int
    sector_total_max: int
    sector_total_shared: int
    sector_match_bp: int
    shared_sector_match_bp: int
    matching_tracks: int
    track_total_max: int
    track_total_shared: int
    track_match_bp: int
    shared_track_match_bp: int
    coverage_bp: int
    same_identification_label: bool

    @property
    def pairing_key(self) -> tuple[int, int, int, int, int, int, int, int]:
        return (
            self.shared_sector_match_bp,
            self.shared_track_match_bp,
            self.sector_match_bp,
            self.track_match_bp,
            self.coverage_bp,
            1 if self.same_identification_label else 0,
            self.matching_sectors,
            self.matching_tracks,
        )

    @property
    def is_plausible(self) -> bool:
        if (
            self.sector_match_bp >= _MIN_NEAR_IDENTICAL_PAIR_BP
            or self.track_match_bp >= _MIN_NEAR_IDENTICAL_PAIR_BP
        ):
            return True
        return (
            self.coverage_bp >= _MIN_COVERAGE_FOR_PARTIAL_PAIR_BP
            and self.shared_sector_match_bp >= _MIN_SHARED_SECTOR_MATCH_FOR_PARTIAL_PAIR_BP
            and self.shared_track_match_bp >= _MIN_SHARED_TRACK_MATCH_FOR_PARTIAL_PAIR_BP
        )


@dataclass(frozen=True)
class _PairedDumpMatch:
    left: _EntryAnalysis
    right: _EntryAnalysis
    candidate: _PairCandidate
    better_side: str


@dataclass(frozen=True)
class _DirectorySummary:
    path: Path
    entry_count: int
    total_identification_score_bp: int
    total_effective_identification_score_bp: int
    total_recovery_score_bp: int
    total_quality_score_bp: int
    exact_tosec_count: int
    adfw_match_count: int
    unidentified_count: int
    underdumped_count: int

    @property
    def average_identification_score_bp(self) -> int:
        return self.total_identification_score_bp // self.entry_count if self.entry_count else 0

    @property
    def average_effective_identification_score_bp(self) -> int:
        return self.total_effective_identification_score_bp // self.entry_count if self.entry_count else 0

    @property
    def average_recovery_score_bp(self) -> int:
        return self.total_recovery_score_bp // self.entry_count if self.entry_count else 0

    @property
    def average_quality_score_bp(self) -> int:
        return self.total_quality_score_bp // self.entry_count if self.entry_count else 0


@dataclass(frozen=True)
class _RenamePlan:
    source_path: Path
    current_path: Path
    target_path: Path


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare recovered ADF backups from two directories, pair likely matching dumps, "
            "and report which directory has better-identifying results."
        )
    )
    parser.add_argument("left_dir", type=Path, help="First directory with recovered ADF dumps")
    parser.add_argument("right_dir", type=Path, help="Second directory with recovered ADF dumps")
    parser.add_argument(
        "--sync-indexes",
        action="store_true",
        help=(
            "If exactly one directory uses numeric index prefixes like '001 - ', "
            "copy those prefixes onto matched files in the other directory"
        ),
    )
    parser.add_argument(
        "--brief",
        action="store_true",
        help="Reduce identification cache chatter",
    )
    return parser


def _score_basis_points(part: int, total: int) -> int:
    if total <= 0:
        return 0
    return max(0, min(10_000, part * 10_000 // total))


def _extract_index_prefix(path: Path) -> str | None:
    match = _INDEX_PREFIX_PATTERN.match(path.stem)
    if match is None:
        return None
    return match.group("index")


def _normalize_label_key(label: str | None) -> str:
    if label is None:
        return ""
    return "".join(char for char in label.casefold() if char.isalnum())


def _identification_score_bp(disk_identification: dict[str, object] | None) -> int:
    if not isinstance(disk_identification, dict):
        return 0
    selected_source = disk_identification.get("selected_source")
    if selected_source == "tosec":
        return 10_000
    if selected_source != "adfw":
        return 0
    similarity_ratio = disk_identification.get("selected_similarity_ratio")
    if not isinstance(similarity_ratio, int | float):
        adfw_payload = disk_identification.get("adfw")
        if isinstance(adfw_payload, dict):
            best_match = adfw_payload.get("best_match")
            if isinstance(best_match, dict):
                similarity_ratio = best_match.get("similarity_ratio")
    if not isinstance(similarity_ratio, int | float):
        return 0
    return max(0, min(10_000, int(float(similarity_ratio) * 10_000)))


def _iter_adf_paths(directory: Path) -> tuple[Path, ...]:
    return tuple(
        sorted(path.resolve() for path in directory.iterdir() if path.is_file() and path.suffix.lower() == ".adf")
    )


def _sector_crcs(adf_bytes: bytes) -> tuple[int, ...]:
    sector_count = len(adf_bytes) // _ADF_SECTOR_SIZE
    return tuple(
        zlib.crc32(adf_bytes[offset : offset + _ADF_SECTOR_SIZE]) & 0xFFFFFFFF
        for offset in range(0, sector_count * _ADF_SECTOR_SIZE, _ADF_SECTOR_SIZE)
    )


def _track_crc16s(adf_bytes: bytes) -> tuple[int, ...]:
    return tuple(signature.crc16 for signature in compute_adfw_track_signatures(adf_bytes))


def _analyze_adf_path(
    path: Path,
    *,
    preloaded_tosec_index: TosecIndex | None,
    preloaded_adfw_index: AdfwIndex | None,
    brief: bool,
    adf_bytes: bytes | None = None,
    include_signatures: bool = True,
) -> _EntryAnalysis:
    if adf_bytes is None:
        adf_bytes = path.read_bytes()
    with contextlib.redirect_stdout(io.StringIO()):
        identification_result = cli_adf_ident._identify_adf_path(
            path,
            label_override=None,
            brief=brief,
            verbose=False,
            preloaded_tosec_index=preloaded_tosec_index,
            preloaded_adfw_index=preloaded_adfw_index,
            adf_bytes=adf_bytes,
        )
    disk_identification = identification_result.disk_identification
    label = _disk_identification_label(disk_identification)
    identification_score_bp = _identification_score_bp(disk_identification)
    sector_count = len(adf_bytes) // _ADF_SECTOR_SIZE
    recovery_score_bp = _disk_recovery_score_bp(
        max(0, sector_count - len(identification_result.bad_sector_list)),
        _FULL_ADF_SECTOR_COUNT,
        disk_identification,
        bad_sector_list=identification_result.bad_sector_list,
        sectors_per_track=SECTORS_PER_TRACK,
    )
    return _EntryAnalysis(
        path=path,
        size_bytes=len(adf_bytes),
        md5_hex=hashlib.md5(adf_bytes).hexdigest(),
        sector_crcs=_sector_crcs(adf_bytes) if include_signatures else (),
        track_crc16s=_track_crc16s(adf_bytes) if include_signatures else (),
        label=label,
        identification_source=(
            disk_identification.get("selected_source") if isinstance(disk_identification, dict) else None
        ),
        identification_score_bp=identification_score_bp,
        recovery_score_bp=recovery_score_bp,
        bad_sector_list=identification_result.bad_sector_list,
        underdumped=identification_result.underdumped,
        index_prefix=_extract_index_prefix(path),
    )


def _count_matching_values(left_values: tuple[int, ...], right_values: tuple[int, ...]) -> int:
    return sum(
        1 for left_value, right_value in zip(left_values, right_values, strict=False) if left_value == right_value
    )


def _build_pair_candidate(
    left_index: int,
    left: _EntryAnalysis,
    right_index: int,
    right: _EntryAnalysis,
) -> _PairCandidate:
    matching_sectors = _count_matching_values(left.sector_crcs, right.sector_crcs)
    sector_total_max = max(len(left.sector_crcs), len(right.sector_crcs))
    sector_total_shared = min(len(left.sector_crcs), len(right.sector_crcs))
    matching_tracks = _count_matching_values(left.track_crc16s, right.track_crc16s)
    track_total_max = max(len(left.track_crc16s), len(right.track_crc16s))
    track_total_shared = min(len(left.track_crc16s), len(right.track_crc16s))
    return _PairCandidate(
        left_index=left_index,
        right_index=right_index,
        matching_sectors=matching_sectors,
        sector_total_max=sector_total_max,
        sector_total_shared=sector_total_shared,
        sector_match_bp=_score_basis_points(matching_sectors, sector_total_max),
        shared_sector_match_bp=_score_basis_points(matching_sectors, sector_total_shared),
        matching_tracks=matching_tracks,
        track_total_max=track_total_max,
        track_total_shared=track_total_shared,
        track_match_bp=_score_basis_points(matching_tracks, track_total_max),
        shared_track_match_bp=_score_basis_points(matching_tracks, track_total_shared),
        coverage_bp=_score_basis_points(sector_total_shared, sector_total_max),
        same_identification_label=(
            bool(_normalize_label_key(left.label))
            and _normalize_label_key(left.label) == _normalize_label_key(right.label)
        ),
    )


def _better_side(left: _EntryAnalysis, right: _EntryAnalysis) -> str:
    if left.comparison_key > right.comparison_key:
        return "left"
    if right.comparison_key > left.comparison_key:
        return "right"
    return "tie"


def _pair_entries(
    left_entries: tuple[_EntryAnalysis, ...],
    right_entries: tuple[_EntryAnalysis, ...],
) -> tuple[_PairedDumpMatch, ...]:
    candidates: list[_PairCandidate] = []
    for left_index, left_entry in enumerate(left_entries):
        for right_index, right_entry in enumerate(right_entries):
            candidate = _build_pair_candidate(left_index, left_entry, right_index, right_entry)
            if candidate.is_plausible:
                candidates.append(candidate)
    candidates.sort(key=lambda candidate: candidate.pairing_key, reverse=True)

    used_left: set[int] = set()
    used_right: set[int] = set()
    matches: list[_PairedDumpMatch] = []
    for candidate in candidates:
        if candidate.left_index in used_left or candidate.right_index in used_right:
            continue
        used_left.add(candidate.left_index)
        used_right.add(candidate.right_index)
        left_entry = left_entries[candidate.left_index]
        right_entry = right_entries[candidate.right_index]
        matches.append(
            _PairedDumpMatch(
                left=left_entry,
                right=right_entry,
                candidate=candidate,
                better_side=_better_side(left_entry, right_entry),
            )
        )
    return tuple(matches)


def _unmatched_entries(entries: tuple[_EntryAnalysis, ...], matched_paths: set[Path]) -> tuple[_EntryAnalysis, ...]:
    return tuple(entry for entry in entries if entry.path not in matched_paths)


def _summarize_directory(path: Path, entries: tuple[_EntryAnalysis, ...]) -> _DirectorySummary:
    exact_tosec_count = sum(1 for entry in entries if entry.identification_source == "tosec")
    adfw_match_count = sum(1 for entry in entries if entry.identification_source == "adfw")
    unidentified_count = sum(1 for entry in entries if entry.identification_source not in {"tosec", "adfw"})
    underdumped_count = sum(1 for entry in entries if entry.underdumped)
    return _DirectorySummary(
        path=path,
        entry_count=len(entries),
        total_identification_score_bp=sum(entry.identification_score_bp for entry in entries),
        total_effective_identification_score_bp=sum(entry.effective_identification_score_bp for entry in entries),
        total_recovery_score_bp=sum(entry.recovery_score_bp for entry in entries),
        total_quality_score_bp=sum(entry.quality_score_bp for entry in entries),
        exact_tosec_count=exact_tosec_count,
        adfw_match_count=adfw_match_count,
        unidentified_count=unidentified_count,
        underdumped_count=underdumped_count,
    )


def _entry_identification_text(entry: _EntryAnalysis) -> str:
    if entry.identification_source == "tosec":
        label = entry.label or "unknown"
        return f"TOSEC {_format_score_percent(entry.identification_score_bp)} | {label}"
    if entry.identification_source == "adfw":
        label = entry.label or "unknown"
        return f"ADF-W {_format_score_percent(entry.identification_score_bp)} | {label}"
    return "no ID match"


def _entry_issue_suffix(entry: _EntryAnalysis) -> str:
    issues: list[str] = []
    if entry.underdumped:
        issues.append("u")
    if entry.bad_sector_count:
        issues.append(f"b {entry.bad_sector_count}")
    if not issues:
        return ""
    return " [" + ", ".join(issues) + "]"


def _pairing_confidence_text(candidate: _PairCandidate) -> str:
    return (
        f"sectors {candidate.matching_sectors}/{candidate.sector_total_max} "
        f"({_format_score_percent(candidate.sector_match_bp)}), "
        f"shared {_format_score_percent(candidate.shared_sector_match_bp)}, "
        f"coverage {_format_score_percent(candidate.coverage_bp)}, "
        f"tracks {candidate.matching_tracks}/{candidate.track_total_max} "
        f"({_format_score_percent(candidate.track_match_bp)})"
    )


def _better_directory_text(left_summary: _DirectorySummary, right_summary: _DirectorySummary) -> str:
    left_key = (
        left_summary.average_quality_score_bp,
        left_summary.average_recovery_score_bp,
        left_summary.average_effective_identification_score_bp,
        left_summary.total_quality_score_bp,
    )
    right_key = (
        right_summary.average_quality_score_bp,
        right_summary.average_recovery_score_bp,
        right_summary.average_effective_identification_score_bp,
        right_summary.total_quality_score_bp,
    )
    if left_key > right_key:
        return "left"
    if right_key > left_key:
        return "right"
    return "tie"


def _print_pair_report(matches: tuple[_PairedDumpMatch, ...]) -> None:
    print("Paired dumps:")
    if not matches:
        print("  none")
        return
    for pair_index, match in enumerate(matches, start=1):
        better_text = {"left": "left better", "right": "right better", "tie": "tie"}[match.better_side]
        if match.candidate.same_identification_label:
            better_text += " | same ID label"
        print(f"  [{pair_index}] {_pairing_confidence_text(match.candidate)} | {better_text}")
        print(
            f"       L: {match.left.path.name} -> {_entry_identification_text(match.left)}"
            f"{_entry_issue_suffix(match.left)}"
        )
        print(
            f"       R: {match.right.path.name} -> {_entry_identification_text(match.right)}"
            f"{_entry_issue_suffix(match.right)}"
        )


def _print_unmatched_report(label: str, entries: tuple[_EntryAnalysis, ...]) -> None:
    print(f"Unmatched {label}:")
    if not entries:
        print("  none")
        return
    for entry in entries:
        print(f"  {entry.path.name} -> {_entry_identification_text(entry)}{_entry_issue_suffix(entry)}")


def _print_summary(label: str, summary: _DirectorySummary) -> None:
    print(f"{label}:")
    print(f"  path: {summary.path}")
    print(
        "  identification: "
        f"{_format_total_score(summary.total_identification_score_bp, summary.entry_count)} "
        f"| avg {_format_score_percent(summary.average_identification_score_bp)}"
    )
    print(
        "  effective-id: "
        f"{_format_total_score(summary.total_effective_identification_score_bp, summary.entry_count)} "
        f"| avg {_format_score_percent(summary.average_effective_identification_score_bp)}"
    )
    print(
        "  recovery: "
        f"{_format_total_score(summary.total_recovery_score_bp, summary.entry_count)} "
        f"| avg {_format_score_percent(summary.average_recovery_score_bp)}"
    )
    print(
        "  quality: "
        f"{_format_total_score(summary.total_quality_score_bp, summary.entry_count)} "
        f"| avg {_format_score_percent(summary.average_quality_score_bp)}"
    )
    print(
        "  counts: "
        f"entries={summary.entry_count}, "
        f"TOSEC={summary.exact_tosec_count}, "
        f"ADF-W={summary.adfw_match_count}, "
        f"none={summary.unidentified_count}, "
        f"underdump={summary.underdumped_count}"
    )


def _plan_index_sync(
    matches: tuple[_PairedDumpMatch, ...],
    *,
    left_entries: tuple[_EntryAnalysis, ...],
    right_entries: tuple[_EntryAnalysis, ...],
) -> tuple[_RenamePlan, ...]:
    left_indexed = sum(1 for entry in left_entries if entry.index_prefix is not None)
    right_indexed = sum(1 for entry in right_entries if entry.index_prefix is not None)
    if left_indexed == 0 and right_indexed == 0:
        return ()
    if left_indexed > 0 and right_indexed > 0:
        raise ValueError("both directories already contain numeric index prefixes")
    source_side = "left" if left_indexed > 0 else "right"

    planned_targets: set[Path] = set()
    rename_plans: list[_RenamePlan] = []
    for match in matches:
        source_entry = match.left if source_side == "left" else match.right
        target_entry = match.right if source_side == "left" else match.left
        if source_entry.index_prefix is None or target_entry.index_prefix is not None:
            continue
        target_name = f"{source_entry.index_prefix} - {target_entry.path.name}"
        target_path = target_entry.path.with_name(target_name)
        if target_path == target_entry.path:
            continue
        if target_path.exists():
            raise ValueError(f"cannot sync indexes: target already exists: {target_path}")
        if target_path in planned_targets:
            raise ValueError(f"cannot sync indexes: duplicate target planned: {target_path}")
        planned_targets.add(target_path)
        rename_plans.append(
            _RenamePlan(
                source_path=source_entry.path,
                current_path=target_entry.path,
                target_path=target_path,
            )
        )
    return tuple(rename_plans)


def _apply_index_sync(rename_plans: tuple[_RenamePlan, ...]) -> None:
    for rename_plan in rename_plans:
        rename_plan.current_path.rename(rename_plan.target_path)


def _print_index_sync(rename_plans: tuple[_RenamePlan, ...]) -> None:
    print("Index sync:")
    if not rename_plans:
        print("  no renames")
        return
    for rename_plan in rename_plans:
        print(
            f"  {rename_plan.current_path.name} -> {rename_plan.target_path.name} "
            f"(source index from {rename_plan.source_path.name})"
        )


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    left_dir = args.left_dir.resolve()
    right_dir = args.right_dir.resolve()
    if not left_dir.is_dir():
        parser.error(f"left directory does not exist: {left_dir}")
    if not right_dir.is_dir():
        parser.error(f"right directory does not exist: {right_dir}")

    left_paths = _iter_adf_paths(left_dir)
    right_paths = _iter_adf_paths(right_dir)
    if not left_paths:
        parser.error(f"no .adf files found in {left_dir}")
    if not right_paths:
        parser.error(f"no .adf files found in {right_dir}")

    print(f"Analyzing left: {left_dir} ({len(left_paths)} ADFs)")
    print(f"Analyzing right: {right_dir} ({len(right_paths)} ADFs)")
    preloaded_tosec_index, preloaded_adfw_index = _preload_identification_indexes(
        identify_disk=True,
        brief=args.brief,
        stream=sys.stdout,
    )

    left_entries = tuple(
        _analyze_adf_path(
            path,
            preloaded_tosec_index=preloaded_tosec_index,
            preloaded_adfw_index=preloaded_adfw_index,
            brief=args.brief,
        )
        for path in left_paths
    )
    right_entries = tuple(
        _analyze_adf_path(
            path,
            preloaded_tosec_index=preloaded_tosec_index,
            preloaded_adfw_index=preloaded_adfw_index,
            brief=args.brief,
        )
        for path in right_paths
    )

    matches = _pair_entries(left_entries, right_entries)
    matched_left_paths = {match.left.path for match in matches}
    matched_right_paths = {match.right.path for match in matches}
    unmatched_left = _unmatched_entries(left_entries, matched_left_paths)
    unmatched_right = _unmatched_entries(right_entries, matched_right_paths)
    left_summary = _summarize_directory(left_dir, left_entries)
    right_summary = _summarize_directory(right_dir, right_entries)

    print()
    _print_pair_report(matches)
    print()
    _print_unmatched_report("left", unmatched_left)
    print()
    _print_unmatched_report("right", unmatched_right)
    print()
    _print_summary("Left summary", left_summary)
    _print_summary("Right summary", right_summary)
    print()
    better_directory = _better_directory_text(left_summary, right_summary)
    if better_directory == "tie":
        print("Directory verdict: tie")
    else:
        print(f"Directory verdict: {better_directory} better")

    if args.sync_indexes:
        print()
        try:
            rename_plans = _plan_index_sync(matches, left_entries=left_entries, right_entries=right_entries)
        except ValueError as exc:
            print(f"Index sync: skipped ({exc})")
            return 1
        _print_index_sync(rename_plans)
        _apply_index_sync(rename_plans)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
