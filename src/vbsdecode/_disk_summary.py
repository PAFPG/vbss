from __future__ import annotations

from collections.abc import Sequence

from ._summary_formatting import _format_total_score, _recovery_summary_payload


def _format_hint_flag_list(flags: Sequence[str]) -> str:
    if not flags:
        return ""
    if len(flags) == 1:
        return flags[0]
    if len(flags) == 2:
        return f"{flags[0]} and {flags[1]}"
    return f"{', '.join(flags[:-1])}, and {flags[-1]}"


def _disk_summary_hints(summaries: Sequence[object], *, disk_summary_has_errors) -> tuple[str, ...]:
    failing_summaries = [summary for summary in summaries if disk_summary_has_errors(summary)]
    if not failing_summaries:
        return ()

    hints: list[str] = []
    if any(summary.repair_disabled for summary in failing_summaries):
        hints.append(
            "Retry without --no-repair to enable block-candidate repair; "
            "this may recover more data at the cost of longer processing time."
        )
    if any(not summary.desperate_repair_used for summary in failing_summaries):
        hints.append(
            "Retry with --repair-blocks mix to try synthetic repair candidates; "
            "this may recover more data at the cost of longer processing time."
        )
    if any(summary.repair_budget_hit for summary in failing_summaries):
        budget_flags = [
            "--repair-max-candidates-per-block",
            "--repair-max-combinations",
            "--repair-max-passes",
        ]
        if any(summary.verify_amiga_dos_used for summary in failing_summaries):
            budget_flags.append("--dos-crc-repair-max-passes")
        hints.append(
            f"Increase {_format_hint_flag_list(budget_flags)} to expand the repair search budget; "
            "this may recover more data at the cost of longer processing time."
        )
    return tuple(hints)


def _total_disk_summary_payload(
    summaries: list[object],
    vbs_mode: str,
    *,
    detect_vbs_version,
    disk_recovery_status_text,
    percent,
    blocks_per_track: int,
) -> dict:
    disk_count = len(summaries)
    total_vbs_blocks_detected = sum(summary.total_vbs_blocks_detected for summary in summaries)
    total_vbs_blocks_missed = sum(summary.total_vbs_blocks_missed for summary in summaries)
    total_correct_tracks = sum(summary.correct_tracks for summary in summaries)
    total_bad_tracks = sum(summary.bad_tracks for summary in summaries)
    total_correct_sectors = sum(summary.correct_sectors for summary in summaries)
    total_bad_sectors = sum(summary.bad_sectors for summary in summaries)
    total_missing_sectors = sum(int(getattr(summary, "missing_sectors", 0) or 0) for summary in summaries)
    recovery_payload = _recovery_summary_payload(summaries, decoded_by_default=True)
    scored_summaries = [summary for summary in summaries if not getattr(summary, "interrupted", False)]
    scored_recovery_values = [getattr(summary, "recovery_score_bp", None) for summary in scored_summaries]
    total_recovery_score_bp = (
        sum(int(value) for value in scored_recovery_values)
        if scored_summaries and all(value is not None for value in scored_recovery_values)
        else None
    )
    total_sum_checksum_matches = sum(summary.sum_checksum_matches for summary in summaries)
    total_crc8_checksum_matches = sum(summary.crc8_checksum_matches for summary in summaries)
    total_tracks = total_correct_tracks + total_bad_tracks
    total_sectors = total_correct_sectors + total_bad_sectors
    detected_vbs_version = detect_vbs_version(
        total_sum_checksum_matches,
        total_crc8_checksum_matches,
        vbs_mode,
        top_white_marker_detected=any(summary.detected_vbs_version == "3.0+" for summary in summaries),
    )
    return {
        "disk_count": disk_count,
        "disk_labels": [summary.label for summary in summaries],
        "disk_statuses": [disk_recovery_status_text(summary) for summary in summaries],
        "total_vbs_blocks_detected": total_vbs_blocks_detected,
        "total_vbs_blocks_missed": total_vbs_blocks_missed,
        "total_correct_tracks": total_correct_tracks,
        "total_bad_tracks": total_bad_tracks,
        "total_correct_sectors": total_correct_sectors,
        "total_bad_sectors": total_bad_sectors,
        "total_missing_sectors": total_missing_sectors,
        "interrupted_count": recovery_payload.interrupted_backups,
        "perfect_count": recovery_payload.perfect_backups,
        "error_count": recovery_payload.backups_with_errors,
        "scored_backup_count": recovery_payload.scored_backups,
        "total_score_bp": recovery_payload.total_score_bp,
        "total_recovery_score_bp": total_recovery_score_bp,
        "vbs_blocks_detected_percent": percent(total_vbs_blocks_detected, total_tracks * blocks_per_track),
        "vbs_blocks_missed_percent": percent(total_vbs_blocks_missed, total_tracks * blocks_per_track),
        "correct_tracks_percent": percent(total_correct_tracks, total_tracks),
        "bad_tracks_percent": percent(total_bad_tracks, total_tracks),
        "correct_sectors_percent": percent(total_correct_sectors, total_sectors),
        "bad_sectors_percent": percent(total_bad_sectors, total_sectors),
        "sum_checksum_matches": total_sum_checksum_matches,
        "crc8_checksum_matches": total_crc8_checksum_matches,
        "detected_vbs_version": detected_vbs_version,
    }


def _print_total_disk_summary(
    summaries: list[object],
    vbs_mode: str,
    *,
    total_wall: float | None = None,
    stream=None,
    defer_hints: bool = False,
    total_disk_summary_payload,
    paint,
    fmt_time_taken,
    print_disk_summary_hints,
    backup_numbers: Sequence[int] | None = None,
) -> None:
    payload = total_disk_summary_payload(summaries, vbs_mode)
    numbers = list(backup_numbers) if backup_numbers is not None else list(range(1, payload["disk_count"] + 1))
    show_vbs_block_stats = bool(payload["total_vbs_blocks_detected"] or payload["total_vbs_blocks_missed"])
    show_detected_vbs_version = show_vbs_block_stats or bool(
        payload["sum_checksum_matches"] or payload["crc8_checksum_matches"]
    )
    detected_blocks_text = f"{payload['total_vbs_blocks_detected']} ({payload['vbs_blocks_detected_percent']}%)"
    missed_blocks_text = f"{payload['total_vbs_blocks_missed']} ({payload['vbs_blocks_missed_percent']}%)"
    correct_tracks_text = f"{payload['total_correct_tracks']} ({payload['correct_tracks_percent']}%)"
    bad_tracks_text = f"{payload['total_bad_tracks']} ({payload['bad_tracks_percent']}%)"
    correct_sectors_text = f"{payload['total_correct_sectors']} ({payload['correct_sectors_percent']}%)"
    bad_sectors_text = f"{payload['total_bad_sectors']} ({payload['bad_sectors_percent']}%)"
    total_score_text = _format_total_score(
        payload["total_score_bp"],
        payload["scored_backup_count"],
        recovery_total_basis_points=payload["total_recovery_score_bp"],
    )
    print(paint(f"Final multi-disk summary ({payload['disk_count']} disks):", "track", stream=stream), file=stream)
    for index, label, status in zip(numbers, payload["disk_labels"], payload["disk_statuses"], strict=True):
        status_role = "ok" if status == "OK" else "bad"
        print(
            f"  {index:03d}: {paint(label, 'ok', stream=stream)} - {paint(status, status_role, stream=stream)}",
            file=stream,
        )
    detected_blocks_role = "ok" if payload["total_vbs_blocks_missed"] == 0 else "track"
    missed_blocks_role = "bad" if payload["total_vbs_blocks_missed"] else "ok"
    bad_tracks_role = "bad" if payload["total_bad_tracks"] else "ok"
    bad_sectors_role = "bad" if payload["total_bad_sectors"] else "ok"
    interrupted_role = "ok" if payload["interrupted_count"] == 0 else "track"
    error_role = "ok" if payload["error_count"] == 0 else "track"
    detected_version_role = "ok" if payload["detected_vbs_version"] != "unknown" else "track"
    if show_detected_vbs_version:
        detected_version_text = paint(
            payload["detected_vbs_version"],
            detected_version_role,
            stream=stream,
        )
        print(
            f"  Detected VBS version:      {detected_version_text} "
            f"(sum={payload['sum_checksum_matches']}, crc8={payload['crc8_checksum_matches']})",
            file=stream,
        )
    if show_vbs_block_stats:
        print(
            f"  Total VBS blocks detected: {paint(detected_blocks_text, detected_blocks_role, stream=stream)}",
            file=stream,
        )
        print(
            f"  Total VBS blocks missed:   {paint(missed_blocks_text, missed_blocks_role, stream=stream)}",
            file=stream,
        )
    print(
        f"  Total correct tracks:      {paint(correct_tracks_text, 'ok', stream=stream)}",
        file=stream,
    )
    print(
        f"  Total bad tracks:          {paint(bad_tracks_text, bad_tracks_role, stream=stream)}",
        file=stream,
    )
    print(
        f"  Total correct sectors:     {paint(correct_sectors_text, 'ok', stream=stream)}",
        file=stream,
    )
    print(
        f"  Total bad sectors:         {paint(bad_sectors_text, bad_sectors_role, stream=stream)}",
        file=stream,
    )
    if payload.get("total_missing_sectors"):
        print(
            f"  Total missing sectors:     {paint(str(payload['total_missing_sectors']), 'bad', stream=stream)}",
            file=stream,
        )
    print(
        f"  Backups interrupted:       {paint(str(payload['interrupted_count']), interrupted_role, stream=stream)}",
        file=stream,
    )
    print(
        f"  Backups scored:            {paint(str(payload['scored_backup_count']), 'ok', stream=stream)}",
        file=stream,
    )
    print(f"  Backups at 100% score:     {paint(str(payload['perfect_count']), 'ok', stream=stream)}", file=stream)
    print(f"  Backups with errors:       {paint(str(payload['error_count']), error_role, stream=stream)}", file=stream)
    print(
        f"  Total score:               {paint(total_score_text, error_role, stream=stream)}",
        file=stream,
    )
    if total_wall is not None:
        print(f"  Total Time Taken:          {fmt_time_taken(total_wall)}", file=stream)
    if not defer_hints:
        print_disk_summary_hints(summaries, stream=stream)
