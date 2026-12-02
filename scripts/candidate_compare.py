from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from vbsdecode.block_decode import DecodedBlock
from vbsdecode.constants import FRAMES_PER_TRACK
from vbsdecode.vbs_dump import VbsDiskDump, VbsTrackDump, load_vbs_dump

LANE_NAMES = ("even_a", "odd_a", "even_b", "odd_b")


@dataclass(frozen=True)
class CandidateOccurrence:
    track_nr: int | None
    source_track_index: int
    report_index: int
    frame_number: int
    slot_index: int
    block: DecodedBlock

    @property
    def frame_phase(self) -> int:
        return self.report_index % FRAMES_PER_TRACK

    @property
    def repeat_index(self) -> int:
        return self.report_index // FRAMES_PER_TRACK


@dataclass(frozen=True)
class CandidatePair:
    bad: CandidateOccurrence
    good: CandidateOccurrence
    byte_diff_indices: tuple[int, ...]

    @property
    def byte_diff_count(self) -> int:
        return len(self.byte_diff_indices)

    @property
    def frame_delta(self) -> int:
        return self.good.frame_number - self.bad.frame_number

    @property
    def slot_delta(self) -> int:
        return self.good.slot_index - self.bad.slot_index


@dataclass(frozen=True)
class DumpCandidateSummary:
    dump_path: Path
    label: str
    total_tracks: int
    analyzed_tracks: int
    skipped_tracks_without_frame_reports: int
    total_good_candidates: int
    total_bad_candidates: int
    total_local_matches: int
    total_plausible_matches: int
    bad_slot_counts: dict[int, int]
    bad_frame_phase_counts: dict[int, int]
    bad_repeat_counts: dict[int, int]
    plausible_delta_counts: dict[tuple[int, int], int]
    plausible_byte_index_counts: dict[int, int]
    plausible_row_counts: dict[int, int]
    plausible_lane_counts: dict[str, int]
    plausible_distance_pair_counts: dict[tuple[int, int], int]
    plausible_block_transition_counts: dict[tuple[int, int], int]
    plausible_pairs: tuple[CandidatePair, ...]


def _sorted_counter(counter: Counter) -> dict:
    return dict(sorted(counter.items(), key=lambda item: (-item[1], item[0])))


def _iter_track_occurrences(
    track: VbsTrackDump,
    *,
    bad_slots: frozenset[int] | None,
) -> tuple[list[CandidateOccurrence], list[CandidateOccurrence]]:
    goods: list[CandidateOccurrence] = []
    bads: list[CandidateOccurrence] = []

    for report_index, frame_report in enumerate(track.frame_reports):
        frame_blocks = track.blocks[frame_report.start_index : frame_report.start_index + frame_report.block_count]
        for slot_index, block in enumerate(frame_blocks):
            if not block.normalized_header_is_expected:
                continue
            occurrence = CandidateOccurrence(
                track_nr=track.track_nr,
                source_track_index=track.source_track_index,
                report_index=report_index,
                frame_number=frame_report.frame_number,
                slot_index=slot_index,
                block=block,
            )
            if block.normalized_checksum_matches:
                goods.append(occurrence)
                continue
            if bad_slots is None or slot_index in bad_slots:
                bads.append(occurrence)

    return goods, bads


def _byte_diff_indices(left: bytes, right: bytes) -> tuple[int, ...]:
    return tuple(index for index, (a, b) in enumerate(zip(left, right, strict=True)) if a != b)


def _find_local_best_match(
    bad: CandidateOccurrence,
    goods: list[CandidateOccurrence],
    *,
    max_frame_delta: int,
    max_slot_delta: int,
) -> CandidatePair | None:
    best_key: tuple[int, int, int, float, int, int] | None = None
    best_pair: CandidatePair | None = None

    for good in goods:
        frame_delta = good.frame_number - bad.frame_number
        slot_delta = good.slot_index - bad.slot_index
        if abs(frame_delta) > max_frame_delta or abs(slot_delta) > max_slot_delta:
            continue
        byte_diff_indices = _byte_diff_indices(bad.block.normalized_data, good.block.normalized_data)
        candidate_key = (
            len(byte_diff_indices),
            abs(frame_delta),
            abs(slot_delta),
            int(good.block.average_data_distance),
            good.frame_number,
            good.slot_index,
        )
        if best_key is None or candidate_key < best_key:
            best_key = candidate_key
            best_pair = CandidatePair(bad=bad, good=good, byte_diff_indices=byte_diff_indices)

    return best_pair


def analyze_vbss_dump(
    dump: VbsDiskDump,
    *,
    dump_path: Path | None = None,
    track_numbers: tuple[int, ...] = (),
    bad_slots: tuple[int, ...] = (),
    max_frame_delta: int = 6,
    max_slot_delta: int = 16,
    max_byte_diff: int = 32,
) -> DumpCandidateSummary:
    track_filter = set(track_numbers)
    bad_slot_filter = frozenset(bad_slots) if bad_slots else None

    bad_slot_counts: Counter[int] = Counter()
    bad_frame_phase_counts: Counter[int] = Counter()
    bad_repeat_counts: Counter[int] = Counter()
    plausible_delta_counts: Counter[tuple[int, int]] = Counter()
    plausible_byte_index_counts: Counter[int] = Counter()
    plausible_row_counts: Counter[int] = Counter()
    plausible_lane_counts: Counter[str] = Counter()
    plausible_distance_pair_counts: Counter[tuple[int, int]] = Counter()
    plausible_block_transition_counts: Counter[tuple[int, int]] = Counter()
    plausible_pairs: list[CandidatePair] = []

    analyzed_tracks = 0
    skipped_tracks_without_frame_reports = 0
    total_good_candidates = 0
    total_bad_candidates = 0
    total_local_matches = 0

    for track in dump.tracks:
        if track_filter and track.track_nr not in track_filter:
            continue
        if not track.frame_reports:
            skipped_tracks_without_frame_reports += 1
            continue

        analyzed_tracks += 1
        goods, bads = _iter_track_occurrences(track, bad_slots=bad_slot_filter)
        total_good_candidates += len(goods)
        total_bad_candidates += len(bads)

        for bad in bads:
            bad_slot_counts[bad.slot_index] += 1
            bad_frame_phase_counts[bad.frame_phase] += 1
            bad_repeat_counts[bad.repeat_index] += 1

            pair = _find_local_best_match(
                bad,
                goods,
                max_frame_delta=max_frame_delta,
                max_slot_delta=max_slot_delta,
            )
            if pair is None:
                continue

            total_local_matches += 1
            if pair.byte_diff_count > max_byte_diff:
                continue

            plausible_pairs.append(pair)
            plausible_delta_counts[(pair.frame_delta, pair.slot_delta)] += 1
            plausible_block_transition_counts[
                (pair.bad.block.normalized_block_number, pair.good.block.normalized_block_number)
            ] += 1

            bad_distances = pair.bad.block.data_distances
            good_distances = pair.good.block.data_distances
            for byte_index in pair.byte_diff_indices:
                plausible_byte_index_counts[byte_index] += 1
                plausible_row_counts[(byte_index // 4) + 1] += 1
                plausible_lane_counts[LANE_NAMES[byte_index % 4]] += 1
                if byte_index < len(bad_distances) and byte_index < len(good_distances):
                    plausible_distance_pair_counts[(bad_distances[byte_index], good_distances[byte_index])] += 1

    plausible_pairs.sort(
        key=lambda pair: (
            pair.byte_diff_count,
            abs(pair.frame_delta),
            abs(pair.slot_delta),
            -(pair.bad.slot_index),
            pair.bad.frame_number,
            pair.bad.track_nr if pair.bad.track_nr is not None else -1,
        )
    )

    return DumpCandidateSummary(
        dump_path=Path(dump_path) if dump_path is not None else Path(dump.source_path),
        label=dump.label,
        total_tracks=len(dump.tracks),
        analyzed_tracks=analyzed_tracks,
        skipped_tracks_without_frame_reports=skipped_tracks_without_frame_reports,
        total_good_candidates=total_good_candidates,
        total_bad_candidates=total_bad_candidates,
        total_local_matches=total_local_matches,
        total_plausible_matches=len(plausible_pairs),
        bad_slot_counts=_sorted_counter(bad_slot_counts),
        bad_frame_phase_counts=_sorted_counter(bad_frame_phase_counts),
        bad_repeat_counts=_sorted_counter(bad_repeat_counts),
        plausible_delta_counts=_sorted_counter(plausible_delta_counts),
        plausible_byte_index_counts=_sorted_counter(plausible_byte_index_counts),
        plausible_row_counts=_sorted_counter(plausible_row_counts),
        plausible_lane_counts=_sorted_counter(plausible_lane_counts),
        plausible_distance_pair_counts=_sorted_counter(plausible_distance_pair_counts),
        plausible_block_transition_counts=_sorted_counter(plausible_block_transition_counts),
        plausible_pairs=tuple(plausible_pairs),
    )


def analyze_vbss_file(
    path: Path,
    *,
    track_numbers: tuple[int, ...] = (),
    bad_slots: tuple[int, ...] = (),
    max_frame_delta: int = 6,
    max_slot_delta: int = 16,
    max_byte_diff: int = 32,
) -> DumpCandidateSummary:
    dump = load_vbs_dump(path)
    return analyze_vbss_dump(
        dump,
        dump_path=path,
        track_numbers=track_numbers,
        bad_slots=bad_slots,
        max_frame_delta=max_frame_delta,
        max_slot_delta=max_slot_delta,
        max_byte_diff=max_byte_diff,
    )


def _format_counter_items(items: dict, *, labeler, top_limit: int) -> list[str]:
    selected_items = list(items.items())[:top_limit] if top_limit > 0 else list(items.items())
    return [f"  {labeler(key)}: {value}" for key, value in selected_items]


def format_dump_candidate_summary(
    summary: DumpCandidateSummary,
    *,
    sample_limit: int = 20,
    top_limit: int = 20,
) -> str:
    lines: list[str] = []
    lines.append(f"VBSS candidate comparison: {summary.label}")
    lines.append(f"Source dump: {summary.dump_path}")
    lines.append(
        f"Tracks analyzed: {summary.analyzed_tracks}/{summary.total_tracks}"
        + (
            f" (skipped without frame reports: {summary.skipped_tracks_without_frame_reports})"
            if summary.skipped_tracks_without_frame_reports
            else ""
        )
    )
    lines.append(f"Good candidates (header OK, checksum OK): {summary.total_good_candidates}")
    lines.append(f"Bad candidates (header OK, checksum BAD): {summary.total_bad_candidates}")
    lines.append(f"Local matches inside search window: {summary.total_local_matches}")
    lines.append(f"Plausible local matches (<= configured byte diff): {summary.total_plausible_matches}")

    if summary.bad_slot_counts:
        lines.append("")
        lines.append("Bad-candidate hotspots by slot:")
        lines.extend(
            _format_counter_items(summary.bad_slot_counts, labeler=lambda key: f"slot {key:02d}", top_limit=top_limit)
        )

    if summary.bad_frame_phase_counts:
        lines.append("")
        lines.append("Bad-candidate hotspots by frame phase:")
        lines.extend(
            _format_counter_items(
                summary.bad_frame_phase_counts, labeler=lambda key: f"phase {key}", top_limit=top_limit
            )
        )

    if summary.bad_repeat_counts:
        lines.append("")
        lines.append("Bad-candidate hotspots by repeat index:")
        lines.extend(
            _format_counter_items(summary.bad_repeat_counts, labeler=lambda key: f"repeat {key}", top_limit=top_limit)
        )

    if summary.plausible_delta_counts:
        lines.append("")
        lines.append("Plausible match deltas (good minus bad):")
        lines.extend(
            _format_counter_items(
                summary.plausible_delta_counts,
                labeler=lambda key: f"frame {key[0]:+d}, slot {key[1]:+d}",
                top_limit=top_limit,
            )
        )

    if summary.plausible_byte_index_counts:
        lines.append("")
        lines.append("Changed payload byte indexes among plausible matches:")
        lines.extend(
            _format_counter_items(
                summary.plausible_byte_index_counts, labeler=lambda key: f"byte {key:02d}", top_limit=top_limit
            )
        )

    if summary.plausible_row_counts:
        lines.append("")
        lines.append("Changed payload rows among plausible matches:")
        lines.extend(
            _format_counter_items(
                summary.plausible_row_counts, labeler=lambda key: f"row {key:02d}", top_limit=top_limit
            )
        )

    if summary.plausible_lane_counts:
        lines.append("")
        lines.append("Changed payload lanes among plausible matches:")
        lines.extend(_format_counter_items(summary.plausible_lane_counts, labeler=str, top_limit=top_limit))

    if summary.plausible_distance_pair_counts:
        lines.append("")
        lines.append("Changed-byte distance pairs (bad -> good):")
        lines.extend(
            _format_counter_items(
                summary.plausible_distance_pair_counts,
                labeler=lambda key: f"{key[0]} -> {key[1]}",
                top_limit=top_limit,
            )
        )

    if summary.plausible_block_transition_counts:
        lines.append("")
        lines.append("Normalized block-number transitions (bad -> matched good):")
        lines.extend(
            _format_counter_items(
                summary.plausible_block_transition_counts,
                labeler=lambda key: f"{key[0]} -> {key[1]}",
                top_limit=top_limit,
            )
        )

    if summary.plausible_pairs:
        lines.append("")
        lines.append("Sample plausible pairs:")
        for pair in summary.plausible_pairs[:sample_limit]:
            bad_track_nr = pair.bad.track_nr if pair.bad.track_nr is not None else pair.bad.source_track_index
            changed = ", ".join(str(index) for index in pair.byte_diff_indices)
            lines.append(
                "  "
                f"track {bad_track_nr:03d} "
                f"bad f{pair.bad.frame_number:04d} s{pair.bad.slot_index:02d} "
                f"blk={pair.bad.block.normalized_block_number:03d} "
                f"-> good f{pair.good.frame_number:04d} s{pair.good.slot_index:02d} "
                f"blk={pair.good.block.normalized_block_number:03d} "
                f"diff={pair.byte_diff_count:02d} "
                f"[frame {pair.frame_delta:+d}, slot {pair.slot_delta:+d}] "
                f"bytes=[{changed}]"
            )

    return "\n".join(lines)
