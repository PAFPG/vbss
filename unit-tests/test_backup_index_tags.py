from __future__ import annotations

import base64
import json
import sys
from html import escape
from pathlib import Path

import pytest

from vbsdecode import _index_report as index_report
from vbsdecode import cli
from vbsdecode._backup_index import (
    _backup_index_report_summary,
    _backup_index_status_cell,
    _backup_index_summary_tag_parts,
    _build_backup_index_payload_bound,
    _build_vbss_backup_index_payload_bound,
    _format_backup_index_tag_time,
    _read_backup_index_rows,
    _write_index_files,
    _write_vbss_backup_index,
)
from vbsdecode._cli_output_helpers import _build_index_invocation
from vbsdecode._index_report import _report_logo_path


@pytest.mark.parametrize("kind", ["video", "vbss"])
def test_index_preserves_all_invocation_parameters(tmp_path, monkeypatch, kind):
    argv = [
        "vbss.py",
        "capture <literal>.avi" if kind == "video" else "backup.vbss",
        "--id",
        "--output-dir",
        str(tmp_path / "output & results"),
    ]
    args = cli._build_arg_parser().parse_args(argv[1:])
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.chdir(tmp_path)
    effective_options = {"scan": "p", "video_system": "pal"} if kind == "video" else None
    invocation = _build_index_invocation(args, effective_options=effective_options)
    assert invocation["argv"] == argv
    assert invocation["working_directory"] == str(tmp_path)
    assert invocation["options"].keys() == vars(args).keys()
    assert invocation["options"]["id"] is True
    assert invocation["options"]["no_repair"] is False
    assert invocation["options"]["sample_effort"] == args.sample_effort
    assert invocation["options"]["output_dir"] == str(args.output_dir)
    assert invocation["effective_options"] == effective_options
    args.video_path.append("test-only-mutation")
    assert "test-only-mutation" not in invocation["options"]["video_path"]
    entries = [{"backup_name": "Test disk", "decoded": True, "bad_sectors": 2}]
    if kind == "video":
        payload = _build_backup_index_payload_bound(
            Path(argv[1]),
            None,
            entries,
            program_version="VBSS test",
            invocation=invocation,
            format_backup_index_video_summary=lambda *_args: "Test video",
        )
    else:
        payload = _build_vbss_backup_index_payload_bound(
            tmp_path,
            entries,
            program_version="VBSS test",
            invocation=invocation,
        )
    index_path = _write_index_files(tmp_path, payload)
    stored = json.loads(index_path.read_text(encoding="utf-8"))
    assert stored["invocation"] == invocation
    html = (tmp_path / "index.html").read_text(encoding="utf-8")
    footer = html.split("<footer>", 1)[1]
    assert "Invocation parameters" in footer
    assert '<details class="invocation"><summary>Invocation parameters</summary>' in footer
    assert escape(json.dumps(invocation, ensure_ascii=False)) in footer
    assert "<literal>" not in html
    assert ".invocation { margin-top: 12px; font-size: 11px; }" in html


@pytest.mark.parametrize(
    "bad,unused,missing,interrupted,expected",
    [
        (2, 2, 0, False, "(\u2705) 2 bad (2 unused)"),
        (253, 117, 0, False, "253 bad (117 unused)"),
        (2, 2, 11, False, "2 bad (2 unused), 11 missing"),
        (2, 2, 0, True, "2 bad (2 unused) interrupted"),
    ],
)
def test_bad_unused_status(bad, unused, missing, interrupted, expected):
    entry = {"bad_sectors": bad, "bad_unused_sectors": unused, "missing_sectors": missing, "interrupted": interrupted}
    assert _backup_index_status_cell(entry) == expected
    assert expected in index_report._report_status_cell({"status": _backup_index_status_cell(entry)})


def test_missing_unused_status_and_totals():
    mixed = {
        "decoded": True,
        "bad_sectors": 0,
        "missing_sectors": 253,
        "bad_unused_sectors": 117,
        "missing_unused_sectors": 117,
    }
    assert _backup_index_status_cell(mixed) == "253 missing (117 unused)"
    free = {**mixed, "missing_sectors": 117}
    assert _backup_index_status_cell(free) == "(\u2705) 117 missing (117 unused)"
    both = {**mixed, "bad_sectors": 8, "bad_unused_sectors": 119}
    assert _backup_index_status_cell(both) == "8 bad (2 unused), 253 missing (117 unused)"
    summary, _ = _backup_index_report_summary([mixed], total_wall=None)
    assert summary["Missing sectors"] == 253
    assert summary["Bad unused sectors (included above)"] == 0
    assert summary["Missing unused sectors (included above)"] == 117


def test_sector_status_tooltip_lists_all_categories_and_escapes_html():
    tooltip = "Bad: 1-3\nBad unused: 2-3\nMissing: 5,8\nMissing unused: 8\n<literal>"
    cell = index_report._report_status_cell(
        {
            "status": "3 bad (2 unused), 2 missing",
            "sector_status_tooltip": tooltip,
        }
    )
    assert 'title="Bad: 1-3\nBad unused: 2-3\nMissing: 5,8\nMissing unused: 8\n&lt;literal&gt;"' in cell
    assert "3 bad (2 unused), 2 missing" in cell


def test_json_index_preserves_labels_frames_and_missing_sectors(tmp_path: Path) -> None:
    path = tmp_path / "index.json"
    entry = {
        "backup_number": 7,
        "backup_name": "Label | <literal> **text**",
        "bad_sectors": 2,
        "missing_sectors": 22,
        "start": {"frame": 100},
        "end": {"frame": 200},
    }
    path.write_text(json.dumps({"backups": [entry]}), encoding="utf-8")
    (row,) = _read_backup_index_rows([path])
    assert (row.backup_number, row.label, row.bad_sectors) == (7, entry["backup_name"], 24)
    assert (row.start_frame, row.end_frame) == (100, 200)


@pytest.mark.parametrize("frame", [True, -1, "100"])
def test_json_index_rejects_invalid_frame_bounds(tmp_path: Path, frame: object) -> None:
    path = tmp_path / "index.json"
    path.write_text(json.dumps({"backups": [{"backup_number": 1, "start": {"frame": frame}}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid frame bounds"):
        _read_backup_index_rows([path])


def test_single_backup_writes_json_and_self_contained_html(tmp_path: Path) -> None:
    entry = {"backup_name": '<script>alert("x")</script>', "decoded": True, "bad_sectors": 2}
    path = _write_vbss_backup_index(
        tmp_path,
        [entry],
        dry_run=False,
        build_vbss_backup_index_payload=lambda path, entries, total_wall: _build_vbss_backup_index_payload_bound(
            path,
            entries,
            program_version="VBSS test",
            total_wall=total_wall,
        ),
    )
    assert path == tmp_path / "index.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["backups"][0]["backup_name"] == entry["backup_name"]
    assert payload["backups"][0]["start"] is None
    html = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert "<style>" in html and "<script>" not in html and "&lt;script&gt;" in html
    logo_data = html.split("data:image/png;base64,", 1)[1].split('"', 1)[0]
    assert base64.b64decode(logo_data) == _report_logo_path().read_bytes()


def test_vbs_summary_formats_version_and_block_percentages(tmp_path: Path) -> None:
    entry = {
        "decoded": True,
        "total_vbs_blocks_detected": 1953616,
        "total_vbs_blocks_missed": 12770,
        "sum_checksum_matches": 19578,
        "crc8_checksum_matches": 1925158,
    }
    path = _write_vbss_backup_index(
        tmp_path,
        [entry],
        dry_run=False,
        build_vbss_backup_index_payload=lambda path, entries, total_wall: _build_vbss_backup_index_payload_bound(
            path,
            entries,
            program_version="VBSS test",
            total_wall=total_wall,
        ),
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    html = path.with_suffix(".html").read_text(encoding="utf-8")
    for label, value in {
        "Detected VBS version": "1.0",
        "Total VBS blocks detected": "1953616 (99.35%)",
        "Total VBS blocks missed": "12770 (0.65%)",
    }.items():
        assert payload["summary"][label] == value
        assert f'>{label}</td><td class="">{value}</td>' in html
    assert "(sum=" not in html
    assert 'scope="col">VBS Version' not in html


def test_mixed_vbs_versions_are_reported_per_backup(tmp_path: Path) -> None:
    entries = [
        {"backup_name": label, "decoded": True, "detected_vbs_version": version, "total_vbs_blocks_detected": 94}
        for label, version in (("Old", "1.0"), ("Middle", "2.0"), ("New", "3.0+"), ("Unrecognized", "unknown"))
    ]
    payload = _build_vbss_backup_index_payload_bound(tmp_path, entries, program_version="VBSS test")
    html = index_report._render_index_html(payload)

    assert "Detected VBS version" not in payload["summary"]
    assert "Detected VBS version" not in html
    assert '<th scope="col">VBS Version</th>' in html
    for label, family in (("Old", "1.x"), ("Middle", "2.x"), ("New", "3.x"), ("Unrecognized", "unknown")):
        assert f'<td class="">{family}</td><td class="label">{label}</td>' in html


def test_report_logo_uses_pyinstaller_bundle(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(index_report.sys, "frozen", True, raising=False)
    monkeypatch.setattr(index_report.sys, "_MEIPASS", str(tmp_path), raising=False)
    assert _report_logo_path() == tmp_path / "media" / "logo-filled-128x128.png"


def test_html_keeps_complete_video_description(tmp_path: Path) -> None:
    description = (
        "capture.avi - 2.0 GB, 768x574 (ratio 1.34, PAL), 50.00 fps, "
        "codec: LAGS, bitrate: 545 kbps, 736 frames, 00:14.720s"
    )
    payload = _build_vbss_backup_index_payload_bound(tmp_path, [], program_version="VBSS test")
    payload.update(kind="video", video=description)
    html = index_report._render_index_html(payload)
    assert f"<strong>Video:</strong> {description}" in html


def test_header_only_index_keeps_unknown_status_and_score(tmp_path: Path) -> None:
    payload = _build_vbss_backup_index_payload_bound(
        tmp_path,
        [{"backup_name": "Header only", "decoded": False}],
        program_version="VBSS test",
    )
    (entry,) = payload["backups"]
    assert entry["status"] == "unknown"
    assert entry["score"] is None
    assert "Total Score" not in payload["totals"]


def test_index_dry_run_does_not_read_logo_or_create_files(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(index_report, "_report_logo_path", lambda: pytest.fail("dry run must not read logo"))
    output = tmp_path / "output"
    path = _write_vbss_backup_index(
        output,
        [{"backup_name": "Disk"}],
        dry_run=True,
        build_vbss_backup_index_payload=lambda *args, **kwargs: pytest.fail("dry run must not build report"),
    )
    assert path == output / "index.json"
    assert not output.exists()


def _entry(
    *,
    quality_score_bp: int,
    bad_sectors: int,
    missing_sectors: int = 0,
    interrupted: bool = False,
    recovery_score_bp: int | None = None,
    disk_identification: dict[str, object] | None = None,
) -> dict[str, object]:
    return {
        "decoded": True,
        "interrupted": interrupted,
        "quality_score_bp": quality_score_bp,
        "recovery_score_bp": quality_score_bp if recovery_score_bp is None else recovery_score_bp,
        "bad_sectors": bad_sectors,
        "missing_sectors": missing_sectors,
        "disk_identification": disk_identification,
    }


def test_summary_tag_parts_cover_single_backup_run() -> None:
    tag_parts = _backup_index_summary_tag_parts([_entry(quality_score_bp=9704, bad_sectors=148)], total_wall=18.4)

    assert tag_parts == ("97.04%", "t=1", "ok=0", "bs=148", "time=18s")


def test_summary_tag_parts_aggregate_multiple_backups() -> None:
    entries = [_entry(quality_score_bp=10_000, bad_sectors=0), _entry(quality_score_bp=9000, bad_sectors=12)]

    assert _backup_index_summary_tag_parts(entries, total_wall=None) == ("95.00%", "t=2", "ok=1", "bs=12")


def test_summary_tag_parts_score_interrupted_backup_but_exclude_missing_sectors() -> None:
    entry = _entry(quality_score_bp=9738, bad_sectors=24, missing_sectors=22, interrupted=True)

    assert _backup_index_summary_tag_parts([entry], total_wall=13.0) == ("97.38%", "t=1", "ok=0", "bs=24", "time=13s")


def test_summary_tag_parts_ok_ignores_identification_score() -> None:
    adfw = {"selected_source": "adfw", "selected_similarity_ratio": 0.95}
    entries = [
        _entry(quality_score_bp=9500, recovery_score_bp=10_000, bad_sectors=0, disk_identification=adfw),
        _entry(quality_score_bp=10_000, bad_sectors=0),
    ]

    tag_parts = _backup_index_summary_tag_parts(entries, total_wall=None, identify_disk=True)

    assert tag_parts == ("97.50%", "t=2", "ok=2", "id=1", "bs=0")


def test_summary_tag_parts_do_not_count_damaged_file_backup_as_clean() -> None:
    entries = [
        {
            **_entry(quality_score_bp=9992, recovery_score_bp=10_000, bad_sectors=0),
            "file_backup": {
                "directories": 0,
                "recovered_directories": 0,
                "files": 1,
                "recovered_files": 1,
                "uncorrected_errors": 1,
                "damaged_files": 1,
            },
        }
    ]

    tag_parts = _backup_index_summary_tag_parts(entries, total_wall=None, identify_disk=False)

    assert "ok=0" in tag_parts


def test_summary_tag_parts_skip_header_only_runs() -> None:
    assert _backup_index_summary_tag_parts([{"decoded": False}], total_wall=5.0) == ()


@pytest.mark.parametrize(
    ("seconds", "expected"),
    ((0.2, "0s"), (18.4, "18s"), (725.0, "12m05s"), (3725.0, "1h02m05s")),
)
def test_format_backup_index_tag_time(seconds: float, expected: str) -> None:
    assert _format_backup_index_tag_time(seconds) == expected


@pytest.mark.parametrize(
    ("entry", "expected"),
    (
        ({"bad_sectors": 0}, "✅"),
        ({"bad_sectors": 386, "missing_sectors": 209}, "❌ 386 + 209 missing"),
        ({"bad_sectors": 0, "missing_sectors": 22, "unconfirmed_sectors": 3}, "❌ 0 + 22 missing ⚠️ 3"),
        (
            {"file_backup": {"directories": 3, "recovered_directories": 3, "files": 7, "recovered_files": 7}},
            "✅ 3/3 dirs, 7/7 files",
        ),
        (
            {"file_backup": {"directories": 4, "recovered_directories": 0, "files": 10, "recovered_files": 0}},
            "❌ 0/4 dirs, 0/10 files",
        ),
        (
            {
                "file_backup": {
                    "directories": 0,
                    "recovered_directories": 0,
                    "files": 1,
                    "recovered_files": 1,
                    "uncorrected_errors": 1,
                    "damaged_files": 1,
                }
            },
            "❌ 0/0 dirs, 1/1 files, 1 damaged files, 1 checksum errors",
        ),
    ),
)
def test_backup_index_status_cell(entry: dict[str, object], expected: str) -> None:
    assert _backup_index_status_cell(entry) == expected
    html = index_report._report_backup_row({**entry, "backup_number": 1, "status": expected}, "vbss")
    assert html.count("<td ") == 12
    if "\u274c" in expected and "file_backup" in entry:
        description = (
            "Incomplete recovery or checksum errors in file backup data (recovered/total)."
            if "file_backup" in entry
            else "Bad sectors; + N missing indicates sectors from tracks absent from the recording."
        )
        assert f'<span title="{description}">\u274c</span>' in html
    if "\u26a0\ufe0f" in expected:
        assert 'title="No TOSEC/ADF-W confirmation; not necessarily bad sectors.">' in html
        assert f">{entry['unconfirmed_sectors']}</td>" in html
        assert "\u26a0" not in html


@pytest.mark.parametrize(
    "entry,texts",
    [
        (
            {"bad_sectors": 0, "missing_sectors": 253, "bad_unused_sectors": 117, "missing_unused_sectors": 117},
            ("\u274c 136 missing", "117 missing", ""),
        ),
        ({"bad_sectors": 2, "bad_unused_sectors": 2, "unconfirmed_sectors": 1}, ("\u2705", "2", "1")),
        ({"bad_sectors": 6}, ("\u274c 6", "", "")),
        ({"bad_sectors": 0}, ("\u2705", "", "")),
    ],
)
def test_report_separate_sector_columns(entry, texts):
    entry["sector_status_tooltip"] = "Bad: 1-6\nBad unused: none"
    cells = index_report._report_sector_cells(entry)
    assert len(cells) == 3
    for cell, text in zip(cells, texts, strict=True):
        assert f">{text}</td>" in cell
    assert 'title="Bad: 1-6"' in cells[0]
    assert 'title="Bad unused: none"' in cells[1]


def test_long_bad_tooltip_does_not_hide_unused_sectors():
    bad_list = ",".join(str(sector * 2) for sector in range(474))
    cells = index_report._report_sector_cells(
        {
            "bad_sectors": 479,
            "bad_unused_sectors": 5,
            "unconfirmed_sectors": 1,
            "sector_status_tooltip": (
                f"Bad: {bad_list}\nBad unused: 1001-1005\nMissing: 1100-1102\nMissing unused: none"
            ),
        }
    )
    assert f'title="Bad: {bad_list}\nMissing: 1100-1102"' in cells[0]
    assert 'title="Bad unused: 1001-1005\nMissing unused: none"' in cells[1]
    assert bad_list not in cells[1]
    assert "1001-1005" not in cells[0]
    assert bad_list not in cells[2]
    assert "1001-1005" not in cells[2]


def test_sector_tooltips_distinguish_mfm_and_dos_errors():
    cells = index_report._report_sector_cells(
        {
            "bad_sectors": 3,
            "bad_unused_sectors": 1,
            "sector_status_tooltip": (
                "Bad: 0,2,1690\nBad MFM: 2\nBad DOS: 0,2,1690\n"
                "Bad unused: 1690\nBad unused MFM: none\nBad unused DOS: 1690"
            ),
        }
    )
    assert "Bad MFM: 2\nBad DOS: 0,2,1690" in cells[0]
    assert "Bad unused DOS:" not in cells[0]
    assert "Bad unused MFM: none\nBad unused DOS: 1690" in cells[1]
    assert "\nBad DOS:" not in cells[1]


@pytest.mark.parametrize("kind,cell_count", [("video", 11), ("vbss", 12)])
def test_video_report_retains_time_and_frame_cells(kind, cell_count):
    entry = {
        "backup_number": 1,
        "bad_sectors": 0,
        "start": {"time": "00:10", "frame": 250},
        "end": {"time": "00:20", "frame": 500},
    }
    html = index_report._report_backup_row(entry, kind)
    assert html.count("<td ") == cell_count
    assert '<td class="time" title="Frame: 250">00:10</td>' in html
    assert '<td class="time" title="Frame: 500">00:20</td>' in html


@pytest.mark.parametrize(
    "value,expected",
    [
        ("77.38% (recovered 99.88%)", '<span title="Recovered 99.88%">77.38%</span>'),
        ("99.65%", "99.65%"),
        (None, "unknown"),
    ],
)
def test_score_recovery_is_only_in_tooltip(value, expected):
    assert index_report._report_score(value) == expected


def test_restore_time_cell_displays_total_and_phase_tooltip():
    from vbsdecode.console_colors import _fmt_time_taken

    cell = index_report._report_restore_time_cell(
        {
            "sampling_time_seconds": 12.5,
            "assembling_time_seconds": 2.5,
            "restore_time_seconds": 15.0,
        }
    )
    assert f">{_fmt_time_taken(15.0)}</td>" in cell
    assert f"Sampling time: {_fmt_time_taken(12.5)}\nAssembling time: {_fmt_time_taken(2.5)}" in cell
    unknown = index_report._report_restore_time_cell({"assembling_time_seconds": 2.5})
    assert ">unknown</td>" in unknown
    assert "Sampling time: unknown" in unknown


def test_file_backup_cells_show_restore_time_and_error_counts():
    from vbsdecode.console_colors import _fmt_time_taken

    entry = {
        "restore_time_seconds": 16.941,
        "file_backup": {"rs_corrections": 5710, "uncorrected_errors": 0},
    }
    assert _fmt_time_taken(16.941) in index_report._report_restore_time_cell(entry)
    assert "RS corrections: 5710, uncorrected: 0" in index_report._report_file_errors_cell(entry)
    assert "unknown" in index_report._report_file_errors_cell({"file_backup": {"uncorrected_errors": None}})


def test_incomplete_restore_uses_unrounded_json_identification(tmp_path: Path) -> None:
    from vbsdecode._backup_index import _backup_index_row_is_incomplete_restore_candidate

    path = tmp_path / "index.json"
    path.write_text(
        json.dumps(
            {
                "backups": [
                    {
                        "backup_number": 1,
                        "bad_sectors": 0,
                        "disk_identification": {"selected_source": "adfw", "selected_similarity_ratio": 0.99999},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (row,) = _read_backup_index_rows([path])
    assert row.identification == "ADF-W 100.0%"
    assert _backup_index_row_is_incomplete_restore_candidate(row)


def test_backup_index_summary_lists_missing_sectors_and_restored_file_totals() -> None:
    entries = [
        {**_entry(quality_score_bp=9000, bad_sectors=386, missing_sectors=209)},
        {
            **_entry(quality_score_bp=10_000, bad_sectors=0),
            "file_backup": {"directories": 4, "recovered_directories": 0, "files": 10, "recovered_files": 0},
        },
        {
            **_entry(quality_score_bp=10_000, bad_sectors=0),
            "file_backup": {"directories": 3, "recovered_directories": 3, "files": 7, "recovered_files": 7},
        },
    ]

    summary, _ = _backup_index_report_summary(entries, total_wall=None)

    assert summary["Missing sectors"] == 209
    assert summary["Restored directories"] == "3/7"
    assert summary["Restored files"] == "7/17"


def test_index_summary_counts_undecoded_interrupted_backup():
    summary, _ = _backup_index_report_summary(
        [{"decoded": False, "interrupted": True, "error": "Uncorrectable RS errors in chunk"}],
        total_wall=None,
    )

    assert summary["Recovered backups"] == 0
    assert summary["Interrupted"] == 1
    assert summary["With errors"] == 1
