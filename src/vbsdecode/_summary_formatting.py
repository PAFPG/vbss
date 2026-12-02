from __future__ import annotations

from dataclasses import dataclass


def _percent(part: int, total: int) -> int:
    return part * 100 // total if total else 0


def _score_basis_points(part: int, total: int) -> int:
    if total <= 0:
        return 0
    return max(0, min(10_000, part * 10_000 // total))


@dataclass(frozen=True)
class _RecoverySummaryPayload:
    indexed_backups: int
    recovered_backups: int
    interrupted_backups: int
    scored_backups: int
    perfect_backups: int
    backups_with_errors: int
    total_bad_sectors: int
    total_score_bp: int


def _summary_item_value(item: object, field_name: str, default=None):
    if isinstance(item, dict):
        return item.get(field_name, default)
    return getattr(item, field_name, default)


def _recovery_summary_payload(
    items: list[object] | tuple[object, ...],
    *,
    decoded_by_default: bool,
) -> _RecoverySummaryPayload:
    indexed_backups = len(items)
    recovered_items = [item for item in items if bool(_summary_item_value(item, "decoded", decoded_by_default))]
    interrupted_backups = sum(1 for item in recovered_items if bool(_summary_item_value(item, "interrupted", False)))
    scored_items = [item for item in recovered_items if not bool(_summary_item_value(item, "interrupted", False))]
    perfect_backups = sum(
        1
        for item in scored_items
        if int(_summary_item_value(item, "quality_score_bp", 10_000) or 0) >= 10_000
        and int(_summary_item_value(item, "bad_sectors", 0) or 0) == 0
    )
    total_bad_sectors = sum(
        bad_sectors
        for item in recovered_items
        if isinstance((bad_sectors := _summary_item_value(item, "bad_sectors")), int)
    )
    total_score_bp = sum(int(_summary_item_value(item, "quality_score_bp", 10_000) or 0) for item in scored_items)
    return _RecoverySummaryPayload(
        indexed_backups=indexed_backups,
        recovered_backups=len(recovered_items),
        interrupted_backups=interrupted_backups,
        scored_backups=len(scored_items),
        perfect_backups=perfect_backups,
        backups_with_errors=len(recovered_items) - perfect_backups,
        total_bad_sectors=total_bad_sectors,
        total_score_bp=total_score_bp,
    )


def _adfw_similarity_score_bp(disk_identification: dict[str, object] | None) -> int | None:
    if not isinstance(disk_identification, dict) or disk_identification.get("selected_source") != "adfw":
        return None
    similarity_ratio = disk_identification.get("selected_similarity_ratio")
    if not isinstance(similarity_ratio, int | float):
        adfw = disk_identification.get("adfw")
        if isinstance(adfw, dict):
            best_match = adfw.get("best_match")
            if isinstance(best_match, dict):
                similarity_ratio = best_match.get("similarity_ratio")
    if not isinstance(similarity_ratio, int | float):
        return None
    return max(0, min(10_000, int(float(similarity_ratio) * 10_000)))


def _adfw_match_track_counts(disk_identification: dict[str, object] | None) -> tuple[int, int] | None:
    if not isinstance(disk_identification, dict) or disk_identification.get("selected_source") != "adfw":
        return None
    adfw = disk_identification.get("adfw")
    if not isinstance(adfw, dict):
        return None
    best_match = adfw.get("best_match")
    if not isinstance(best_match, dict):
        return None
    matched_tracks = best_match.get("matched_tracks")
    total_tracks = best_match.get("total_tracks")
    if not isinstance(matched_tracks, int) or not isinstance(total_tracks, int) or total_tracks <= 0:
        return None
    return matched_tracks, total_tracks


def _format_disk_identification_summary(disk_identification: dict[str, object] | None) -> str:
    if not isinstance(disk_identification, dict):
        return ""
    selected_source = disk_identification.get("selected_source")
    if selected_source == "tosec":
        return "TOSEC 100%"
    if selected_source != "adfw":
        return ""
    similarity_ratio = disk_identification.get("selected_similarity_ratio")
    if not isinstance(similarity_ratio, int | float):
        adfw = disk_identification.get("adfw")
        if isinstance(adfw, dict):
            best_match = adfw.get("best_match")
            if isinstance(best_match, dict):
                similarity_ratio = best_match.get("similarity_ratio")
    if not isinstance(similarity_ratio, int | float):
        return ""
    return f"ADF-W {float(similarity_ratio) * 100:.1f}%"


def _disk_recovery_score_bp(
    correct_sectors: int,
    expected_sectors: int,
    disk_identification: dict[str, object] | None,
    *,
    bad_sector_list: tuple[tuple[int, int], ...] = (),
    sectors_per_track: int | None = None,
) -> int:
    recovery_score_bp = _score_basis_points(correct_sectors, expected_sectors)
    if sectors_per_track is None or sectors_per_track <= 0:
        return recovery_score_bp
    adfw_track_counts = _adfw_match_track_counts(disk_identification)
    if adfw_track_counts is None:
        return recovery_score_bp
    matched_tracks, total_tracks = adfw_track_counts
    mismatched_tracks = max(0, total_tracks - matched_tracks)
    bad_track_nrs = {track_nr for track_nr, _sector_nr in bad_sector_list}
    explained_tracks = min(mismatched_tracks, len(bad_track_nrs))
    extra_mismatched_tracks = max(0, mismatched_tracks - explained_tracks)
    adjusted_correct_sectors = max(0, correct_sectors - extra_mismatched_tracks * sectors_per_track)
    return _score_basis_points(adjusted_correct_sectors, expected_sectors)


def _format_score_percent(score_basis_points: int) -> str:
    clamped = max(0, min(10_000, int(score_basis_points)))
    whole, fraction = divmod(clamped, 100)
    return f"{whole}.{fraction:02d}%"


def _format_total_score(
    total_score_basis_points: int,
    entry_count: int,
    *,
    recovery_total_basis_points: int | None = None,
) -> str:
    average_basis_points = total_score_basis_points // entry_count if entry_count > 0 else 0
    score_text = _format_score_percent(average_basis_points)
    if recovery_total_basis_points is None:
        return score_text
    recovery_average_basis_points = recovery_total_basis_points // entry_count if entry_count > 0 else 0
    recovery_text = _format_score_percent(recovery_average_basis_points)
    if recovery_text == score_text:
        return score_text
    return f"{score_text} (recovered {recovery_text})"


def _format_single_score(score_basis_points: int, *, recovery_basis_points: int | None = None) -> str:
    return _format_total_score(score_basis_points, 1, recovery_total_basis_points=recovery_basis_points)


def _format_track_position(track_nr: int) -> str:
    return f"T{track_nr // 2:02d}.{track_nr % 2}"


def _format_track_label(track_nr: int) -> str:
    return f"Track {track_nr:03d} ({_format_track_position(track_nr)})"


def _format_track_ranges(track_nrs: list[int]) -> str:
    if not track_nrs:
        return ""

    def _track_label(nr: int) -> str:
        return _format_track_position(nr)

    ranges: list[str] = []
    start = track_nrs[0]
    end = track_nrs[0]
    for nr in track_nrs[1:]:
        if nr == end + 1:
            end = nr
        else:
            if start == end:
                ranges.append(_track_label(start))
            else:
                ranges.append(f"{_track_label(start)}-{_track_label(end)}")
            start = nr
            end = nr
    if start == end:
        ranges.append(_track_label(start))
    else:
        ranges.append(f"{_track_label(start)}-{_track_label(end)}")
    return ", ".join(ranges)


def _format_repaired_block_summary_entry(
    frame_nr: int | None,
    slot_index: int | None,
    block_nr: int,
    repair_actions: tuple[str, ...],
    *,
    selected: bool,
) -> str:
    frame_text = f"frame {frame_nr}" if frame_nr is not None else "frame ?"
    slot_text = f" slot {slot_index:02d}" if slot_index is not None else ""
    repair_text = ", ".join(repair_actions) if repair_actions else "repair"
    status = "selected" if selected else "candidate"
    return f"{frame_text}{slot_text} block {block_nr:03d}: {repair_text} ({status})"


def _disk_recovery_status_text(summary) -> str:
    unused_count = len(getattr(summary, "bad_unused_sector_list", ()))
    problem_count = summary.bad_sectors + int(getattr(summary, "missing_sectors", 0) or 0)
    if summary.interrupted:
        if summary.bad_sectors > 0:
            noun = "sector" if summary.bad_sectors == 1 else "sectors"
            base_status = f"interrupted ({summary.bad_sectors} bad {noun})"
        else:
            base_status = "interrupted"
    elif problem_count == 0:
        base_status = "OK"
    elif unused_count:
        missing_count = int(getattr(summary, "missing_sectors", 0) or 0)
        missing_unused = int(getattr(summary, "missing_unused_sectors", 0) or 0)
        bad_unused = unused_count - missing_unused
        counts = []
        if summary.bad_sectors:
            counts.append(f"{summary.bad_sectors} bad" + (f" ({bad_unused} unused)" if bad_unused else ""))
        if missing_count:
            counts.append(f"{missing_count} missing" + (f" ({missing_unused} unused)" if missing_unused else ""))
        base_status = ("(\u2705) " if unused_count == problem_count else "") + ", ".join(counts)
    elif getattr(summary, "missing_sectors", 0):
        base_status = f"{summary.bad_sectors} bad sectors (+ {summary.missing_sectors} missing)"
    else:
        noun = "sector" if summary.bad_sectors == 1 else "sectors"
        base_status = f"{summary.bad_sectors} bad {noun}"

    details: list[str] = []
    identification_text = _format_disk_identification_summary(getattr(summary, "disk_identification", None))
    if identification_text and identification_text != "TOSEC 100%":
        details.append(identification_text)
    if not details:
        return base_status
    return f"{base_status} ({', '.join(details)})"


def _disk_summary_has_errors(summary) -> bool:
    return summary.bad_tracks > 0 or summary.bad_sectors > 0 or summary.interrupted
