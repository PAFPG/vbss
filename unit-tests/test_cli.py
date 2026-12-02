from __future__ import annotations

import argparse
import importlib
import json
import re
import sys
from io import StringIO
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from vbsdecode import _vbss_runner as vbss_runner
from vbsdecode import _video_runner as video_runner
from vbsdecode import cli
from vbsdecode import vbs_dump as _vbs_dump_module
from vbsdecode._auto_scan_mode import _AutoScanModePrecheckResult
from vbsdecode._decode_types import _MergeResult
from vbsdecode._sequence_reporters import _FastChunkProgressDisplay
from vbsdecode.console_colors import _progress_message
from vbsdecode.floppy_restore import (
    RepairBudget,
    _RepairProgressDisplay,
)
from vbsdecode.vbs_dump import VbsDiskDump


def _write_restore_index(path: Path, *rows: tuple[int, str, int, int, int, str, float]) -> None:
    backups = [
        {
            "backup_number": number,
            "backup_name": label,
            "bad_sectors": bad,
            "start": {"frame": start},
            "end": {"frame": end},
            "disk_identification": {"selected_source": source, "selected_similarity_ratio": ratio},
        }
        for number, label, start, end, bad, source, ratio in rows
    ]
    path.write_text(json.dumps({"backups": backups}), encoding="utf-8")


def test_scan_track_neighbors_preserves_window_scan_setting():
    parser = cli._build_arg_parser()

    assert parser.parse_args([]).window_scan is False
    assert parser.parse_args(["--scan-track-neighbors"]).window_scan is True
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--window-scan"])
    assert exc.value.code == 2


@pytest.mark.parametrize("extension", (".mpg", ".mpeg"))
def test_validate_video_input_accepts_mpeg_extensions(tmp_path: Path, extension: str):
    input_path = tmp_path / f"capture{extension}"
    input_path.write_bytes(b"stub")

    assert cli._validate_video_input_path(cli._build_arg_parser(), [input_path]) == input_path


def test_build_arg_parser_help_groups_options_by_backup_kind():
    help_text = cli._build_arg_parser().format_help()

    assert "General options:" in help_text
    assert "Video options:" in help_text
    assert "Inspector options:" in help_text
    assert "Restore options:" in help_text
    assert "Floppy decode options:" in help_text
    assert "Repair options:" in help_text
    assert "Output options:" in help_text


def test_build_arg_parser_help_ends_with_examples(monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    help_text = cli._build_arg_parser().format_help()
    _, heading, examples = help_text.partition("\nExamples:\n")

    assert heading
    blocks = examples.strip().split("\n\n")
    assert [block.splitlines()[-1].strip() for block in blocks] == [
        "vbss capture.avi",
        "vbss --restore-browser <output-dir>",
        "vbss --wizard",
        "vbss capture.avi --id --repair-blocks all --verify-amiga-dos --scan-track-neighbors --verbose",
    ]
    assert all(len(block.splitlines()) > 1 for block in blocks)
    assert "\x1b[" not in examples


@pytest.mark.skipif(sys.version_info < (3, 14), reason="argparse help colors require Python 3.14+")
def test_build_arg_parser_help_examples_match_argparse_colors(monkeypatch):
    monkeypatch.setenv("PYTHON_COLORS", "1")
    help_text = cli._build_arg_parser().format_help()
    ansi = r"(\x1b\[[\d;]*m)"
    heading = re.search(rf"{ansi}General options:{ansi}", help_text)
    program = re.search(rf"{ansi}vbss\.py{ansi}", help_text)
    option = re.search(rf"(?m)^ +{ansi}--restore-browser{ansi}", help_text)
    assert heading and program and option

    heading_color, reset = heading.groups()
    _, separator, examples = help_text.partition(f"{heading_color}Examples:{reset}\n")
    assert separator
    assert f"{program[1]}vbss{program[2]} {option[1]}--restore-browser{option[2]}" in examples


def test_build_arg_parser_help_places_recently_moved_flags_in_expected_groups():
    help_text = cli._build_arg_parser().format_help()

    general_start = help_text.index("General options:")
    video_start = help_text.index("Video options:")
    gui_start = help_text.index("Inspector options:")
    restore_start = help_text.index("Restore options:")
    floppy_start = help_text.index("Floppy decode options:")
    repair_start = help_text.index("Repair options:")
    verify_start = help_text.index("Verify & identify options:")
    output_start = help_text.index("Output options:")

    general_section = help_text[general_start:video_start]
    video_section = help_text[video_start:gui_start]
    restore_section = help_text[restore_start:floppy_start]
    floppy_section = help_text[floppy_start:repair_start]
    repair_section = help_text[repair_start:verify_start]
    verify_section = help_text[verify_start:output_start]
    output_section = help_text[output_start:]

    assert "--tag-dir" not in help_text
    assert "--split-log" not in help_text
    assert "--desperate-repair" not in help_text

    def defines(section: str, option: str) -> bool:
        return re.search(rf"^\s+{re.escape(option)}(?![\w-])", section, re.MULTILINE) is not None

    assert defines(general_section, "--very-verbose")
    assert defines(video_section, "--max-backups")
    assert defines(video_section, "--video-standard")
    assert defines(restore_section, "--merge-dir")
    assert not defines(floppy_section, "--merge")
    assert defines(floppy_section, "--vbs")
    for option in ("--slot-phase-jitter", "--y0-jitter", "--col-jitter", "--tbc"):
        assert defines(floppy_section, option)
        assert not defines(repair_section, option)
    for option in ("--verify-amiga-dos", "--id", "--id-threshold"):
        assert defines(verify_section, option)
        assert not defines(repair_section, option)
    assert not defines(output_section, "--id")


def test_build_arg_parser_help_places_description_before_usage():
    help_text = cli._build_arg_parser().format_help()

    assert help_text.index("Restore your Video Backup System backups from VHS video recordings!") < help_text.index(
        "usage: vbss.py"
    )


def test_build_arg_parser_help_starts_with_logo_header():
    help_text = cli._build_arg_parser().format_help()

    assert help_text.startswith(
        " ___  _   ___ ___  ___\n"
        "| _ \\/_\\ | __| _ \\/ __|\n"
        "|  _/ _ \\| _||  _/ (_ |\n"
        "|_|/_/ \\_\\_| |_|  \\___|.pl proudly presents\n\n"
    )


def test_build_arg_parser_help_colors_logo_and_program_title(monkeypatch: pytest.MonkeyPatch):
    import vbsdecode._cli_presentation as cli_presentation

    def fake_paint(text: str, role: str, *, stream=None) -> str:
        return f"<{role}>{text}</{role}>"

    monkeypatch.setattr(cli_presentation, "_paint", fake_paint)

    help_text = cli._build_arg_parser().format_help()

    assert help_text.startswith(
        "<light-blue> ___  _   ___ ___  ___\n"
        "| _ \\/_\\ | __| _ \\/ __|\n"
        "|  _/ _ \\| _||  _/ (_ |\n"
        "|_|/_/ \\_\\_| |_|  \\___|.pl proudly presents</light-blue>\n\n"
    )
    assert (
        f"<light-yellow>{cli_presentation._PROGRAM_VERSION_TITLE}</light-yellow>"
        f"{cli_presentation._PROGRAM_VERSION_SUFFIX}"
    ) in help_text


def test_parse_sample_effort_accepts_positive_odd_values() -> None:
    assert cli._parse_sample_effort("1") == 1
    assert cli._parse_sample_effort("5") == 5


def test_parse_sample_effort_rejects_even_or_non_positive_values() -> None:
    for invalid in ("0", "-1", "2"):
        with pytest.raises(argparse.ArgumentTypeError):
            cli._parse_sample_effort(invalid)


@pytest.mark.parametrize("flag", ("--slot-phase-jitter", "--y0-jitter", "--col-jitter"))
def test_build_arg_parser_rejects_negative_jitter_values(flag: str, capsys: pytest.CaptureFixture[str]) -> None:
    parser = cli._build_arg_parser()

    with pytest.raises(SystemExit) as excinfo:
        parser.parse_args(["capture.avi", flag, "-1"])

    assert excinfo.value.code == 2
    assert "value must be non-negative" in capsys.readouterr().err


def test_build_arg_parser_help_marks_disk_only_and_filesystem_specific_scope():
    help_text = " ".join(cli._build_arg_parser().format_help().split())

    assert "Floppy Backup only:" in help_text
    assert "disable payload repair passes" in help_text
    assert "FileSystem Standard accepts sync, number, bit-vote" in help_text
    assert "Explicitly selected sync and number header repairs remain enabled" in help_text
    assert "AmigaDOS CRC repair" in help_text
    assert "synthetic mixing methods" in help_text
    assert "ignored by FAST/FASTCOMPR" in help_text
    assert "--slot-phase-jitter" in help_text
    assert "--row-jitter" not in help_text
    assert "Â±" not in help_text
    assert "row_offset +/- N" in help_text
    assert "bbox top +/- N" in help_text
    assert "left +/- N" in help_text


def test_build_arg_parser_removes_tracks_option(capsys: pytest.CaptureFixture[str]):
    parser = cli._build_arg_parser()
    help_text = " ".join(parser.format_help().split())

    assert "--tracks" not in help_text
    with pytest.raises(SystemExit) as excinfo:
        parser.parse_args(["capture.avi", "--tracks", "1"])
    assert excinfo.value.code == 2
    assert "unrecognized arguments: --tracks 1" in capsys.readouterr().err


def test_build_arg_parser_help_marks_log_errors_as_shared_with_file_backups():
    help_text = " ".join(cli._build_arg_parser().format_help().split())

    assert "Log extra decode details only for failing floppy tracks or file-backup chunks" in help_text


def test_build_arg_parser_help_exposes_video_standard_and_restore_options():
    help_text = " ".join(cli._build_arg_parser().format_help().split())

    assert "--video-standard" in help_text
    assert "--id" in help_text
    assert "--block-selection" in help_text
    assert "--repair-blocks" in help_text
    assert "--max-backups" in help_text
    assert "--use-vbss" in help_text
    assert "--restore-backup" in help_text
    assert "--restore-index" in help_text
    for removed_option in (
        "--pal",
        "--ntsc",
        "--scan-from-frame",
        "--scan-to-frame",
        "--restore-count",
        "--restore-incomplete-backups",
        "--restore-backup-dir",
        "--restore-backup-index",
        "--repair-max-passes",
        "--repair-max-combinations",
        "--repair-max-candidates-per-block",
        "--dos-crc-repair-max-passes",
    ):
        assert f"{removed_option} " not in help_text
    assert "--output-dir" in help_text
    assert "ntsc=221 rows" in help_text
    assert "pal=272 rows" in help_text


def test_scan_range_options_take_a_frame_number_or_a_time_with_colon(capsys: pytest.CaptureFixture[str]):
    parser = cli._build_arg_parser()

    args = parser.parse_args(["x.avi", "--scan-from", "1200", "--scan-to", "1:30.5"])
    assert (args.scan_from, args.scan_from_frame) == (None, 1200)
    assert (args.scan_to, args.scan_to_frame) == (90.5, None)

    with pytest.raises(SystemExit):
        parser.parse_args(["x.avi", "--scan-from", "90.5"])
    assert "use a frame number N or a time [HH:]MM:SS[.sss]" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("standard", "expected"),
    (("pal", (True, False, False)), ("ntsc", (False, True, False)), ("ntsc-in-pal", (False, False, True))),
)
def test_video_standard_sets_the_internal_geometry_flags(standard: str, expected: tuple[bool, bool, bool]):
    args = cli._build_arg_parser().parse_args(["x.avi", "--video-standard", standard])

    assert (args.pal, args.ntsc, args.ntsc_in_pal) == expected


def test_restore_options_accept_incomplete_and_an_index_directory_or_file(tmp_path: Path):
    parser = cli._build_arg_parser()
    index_file = tmp_path / "index.json"
    index_file.write_text("", encoding="utf-8")

    args = parser.parse_args(["x.avi", "--restore-backup", "incomplete", "--restore-index", str(tmp_path)])
    assert (args.restore_backup, args.restore_incomplete_backups) == (None, True)
    assert (args.restore_backup_dir, args.restore_backup_index) == (tmp_path.resolve(), None)

    args = parser.parse_args(["x.avi", "--restore-backup", "2-3", "--restore-index", str(index_file)])
    assert (args.restore_backup, args.restore_incomplete_backups) == ((2, 3), False)
    assert (args.restore_backup_dir, args.restore_backup_index) == (None, index_file.resolve())


def test_repair_blocks_all_drops_adfw_without_id_but_explicit_adfw_still_requires_id():
    parser = cli._build_arg_parser()

    args = parser.parse_args(["x.vbss", "--repair-blocks", "all"])
    cli._validate_option_dependencies(args, parser, ("--repair-blocks",))
    assert "adf-w" not in args.repair_blocks
    assert "known" in args.repair_blocks

    args = parser.parse_args(["x.vbss", "--repair-blocks", "all", "--id"])
    cli._validate_option_dependencies(args, parser, ("--repair-blocks", "--id"))
    assert "adf-w" in args.repair_blocks

    args = parser.parse_args(["x.vbss", "--repair-blocks", "known,adf-w"])
    with pytest.raises(SystemExit):
        cli._validate_option_dependencies(args, parser, ("--repair-blocks",))


def test_gui_target_parser_accepts_track_frame_and_slot_values():
    parser = cli._build_arg_parser()

    args = parser.parse_args(["capture.avi", "--inspect", "dump.vbss", "--track", "31.1"])
    assert cli._resolve_gui_initial_target(args, parser) == {"kind": "track", "track": 63}

    args = parser.parse_args(["capture.avi", "--inspect", "dump.vbss", "--track", "130"])
    assert cli._resolve_gui_initial_target(args, parser) == {"kind": "track", "track": 130}

    args = parser.parse_args(["capture.avi", "--inspect", "dump.vbss", "--frame", "876A"])
    assert cli._resolve_gui_initial_target(args, parser) == {"kind": "frame", "frame": 1752}

    args = parser.parse_args(["capture.avi", "--inspect", "dump.vbss", "--slot", "876A.03"])
    assert cli._resolve_gui_initial_target(args, parser) == {"kind": "slot", "frame": 1752, "slot": 3}


@pytest.mark.parametrize("sector", (0, 1759))
def test_gui_sector_parser_accepts_adf_boundaries(sector: int):
    parser = cli._build_arg_parser()

    args = parser.parse_args(["capture.avi", "--inspect", "dump.vbss", "--sector", str(sector)])

    assert cli._resolve_gui_initial_target(args, parser) == {"kind": "sector", "sector": sector, "edit": False}


@pytest.mark.parametrize("sector", (-1, 1760))
def test_gui_sector_parser_rejects_values_outside_adf(capsys, sector: int):
    parser = cli._build_arg_parser()

    with pytest.raises(SystemExit) as excinfo:
        parser.parse_args(["capture.avi", "--inspect", "dump.vbss", "--sector", str(sector)])

    assert excinfo.value.code == 2
    assert "sector must be 0..1759" in capsys.readouterr().err


def test_gui_target_parser_rejects_multiple_targets():
    parser = cli._build_arg_parser()
    args = parser.parse_args(["capture.avi", "--inspect", "dump.vbss", "--frame", "876", "--sector", "451"])

    with pytest.raises(SystemExit):
        cli._resolve_gui_initial_target(args, parser)


@pytest.mark.parametrize("selection", ["6", "bad"])
def test_main_uses_restore_backup_vbss_when_requested(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str], selection
):
    video_path = tmp_path / "restore-vbss.avi"
    video_path.write_bytes(b"stub")
    split_dir = tmp_path / "restore-vbss"
    split_dir.mkdir()
    vbss_dir = split_dir / "vbss"
    vbss_dir.mkdir()
    dump_path = vbss_dir / "006 - Workbench3.0.vbss"
    dump_path.write_bytes(b"stub")
    _write_restore_index(
        split_dir / "index.json",
        (6, "Workbench3.0", 16526, 19717, 1, "", 0),
    )
    captured: dict[str, object] = {}

    def fake_run_vbss_merge_inputs(args, input_paths):
        captured["input_paths"] = input_paths
        captured["dry_run"] = args.dry_run
        return 0

    monkeypatch.setattr(cli, "_run_vbss_merge_inputs", fake_run_vbss_merge_inputs)
    monkeypatch.setattr(
        cli,
        "_run_video_decode_input",
        lambda *args, **kwargs: pytest.fail("video path should be bypassed"),
    )
    monkeypatch.setattr(
        sys, "argv", ["vbss.py", str(video_path), "--restore-backup", selection, "--use-vbss", "--dry-run"]
    )

    assert cli.main() == 0
    assert captured["input_paths"] == (dump_path.resolve(),)
    assert captured["dry_run"] is True
    assert "Using cached VBS dump:" in capsys.readouterr().out


def test_main_uses_tagged_restore_backup_dir_for_vbss_when_requested(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    video_path = tmp_path / "restore-vbss-tagged.avi"
    video_path.write_bytes(b"stub")
    split_dir = tmp_path / "restore-vbss-tagged [far.mix]"
    split_dir.mkdir()
    vbss_dir = split_dir / "vbss"
    vbss_dir.mkdir()
    dump_path = vbss_dir / "006 - Workbench3.0.vbss"
    dump_path.write_bytes(b"stub")
    _write_restore_index(
        split_dir / "index.json",
        (6, "Workbench3.0", 16526, 19717, 0, "", 0),
    )
    captured: dict[str, object] = {}

    def fake_run_vbss_merge_inputs(args, input_paths):
        captured["input_paths"] = input_paths
        return 0

    monkeypatch.setattr(cli, "_run_vbss_merge_inputs", fake_run_vbss_merge_inputs)
    monkeypatch.setattr(
        cli,
        "_run_video_decode_input",
        lambda *args, **kwargs: pytest.fail("video path should be bypassed"),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["vbss.py", str(video_path), "--restore-backup", "6", "--use-vbss", "--dry-run"],
    )

    assert cli.main() == 0
    assert captured["input_paths"] == (dump_path.resolve(),)
    assert "Using cached VBS dump:" in capsys.readouterr().out


def test_main_rejects_video_decode_only_option_with_use_vbss(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    video_path = tmp_path / "restore-vbss.avi"
    video_path.write_bytes(b"stub")
    dump_path = tmp_path / "cached.vbss"
    dump_path.write_bytes(b"stub")
    monkeypatch.setattr(cli, "_resolve_restore_backup_vbss_paths", lambda *args, **kwargs: (dump_path,))
    monkeypatch.setattr(
        sys,
        "argv",
        ["vbss.py", str(video_path), "--restore-backup", "6", "--use-vbss", "--sample-effort", "1"],
    )

    with pytest.raises(SystemExit) as excinfo:
        cli.main()

    assert excinfo.value.code == 2
    assert "--sample-effort requires video decoding and cannot be used with .vbss input" in capsys.readouterr().err


def test_main_uses_restore_backup_index_override_for_vbss_when_requested(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    video_path = tmp_path / "restore-vbss-index.avi"
    video_path.write_bytes(b"stub")
    override_root = tmp_path / "cached-output"
    vbss_dir = override_root / "vbss"
    vbss_dir.mkdir(parents=True)
    dump_path = vbss_dir / "006 - Workbench3.0 custom.vbss"
    dump_path.write_bytes(b"stub")
    index_path = override_root / "index.json"
    _write_restore_index(
        index_path,
        (6, "Workbench3.0 custom", 36526, 39717, 0, "", 0),
    )
    captured: dict[str, object] = {}

    def fake_run_vbss_merge_inputs(args, input_paths):
        captured["input_paths"] = input_paths
        return 0

    monkeypatch.setattr(cli, "_run_vbss_merge_inputs", fake_run_vbss_merge_inputs)
    monkeypatch.setattr(
        cli,
        "_run_video_decode_input",
        lambda *args, **kwargs: pytest.fail("video path should be bypassed"),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "vbss.py",
            str(video_path),
            "--restore-backup",
            "6",
            "--restore-index",
            str(index_path),
            "--use-vbss",
        ],
    )

    assert cli.main() == 0
    assert captured["input_paths"] == (dump_path.resolve(),)
    assert "Using cached VBS dump:" in capsys.readouterr().out


def test_main_reports_use_vbss_without_restore_selection(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    video_path = tmp_path / "restore-vbss-missing.avi"
    video_path.write_bytes(b"stub")

    monkeypatch.setattr(sys, "argv", ["vbss.py", str(video_path), "--use-vbss"])

    with pytest.raises(SystemExit) as excinfo:
        cli.main()

    assert excinfo.value.code == 2
    assert "--use-vbss requires --restore-backup" in capsys.readouterr().err


def test_build_arg_parser_help_has_vbs_dump_options():
    help_text = cli._build_arg_parser().format_help()

    assert "--output-format" in help_text
    for removed_option in ("--all-alts", "--export-ambiguous-adfs", "--ambiguity-max-adfs"):
        assert removed_option not in help_text


def test_build_arg_parser_help_does_not_expose_removed_profile_flag():
    help_text = cli._build_arg_parser().format_help()

    assert "--profile" not in help_text


def test_build_arg_parser_help_does_not_expose_removed_levels_flag():
    help_text = cli._build_arg_parser().format_help()

    assert "--levels" not in help_text


def test_build_arg_parser_help_does_not_expose_removed_video_flag():
    help_text = cli._build_arg_parser().format_help()

    assert re.search(r"--video(?![\w-])", help_text) is None
    assert "video-dir" not in help_text
    assert "video-file" in help_text


def test_build_arg_parser_usage_mentions_video_and_vbss_inputs():
    help_text = " ".join(cli._build_arg_parser().format_help().split())

    assert "[video-file|dump.vbss ...]" in help_text


def test_build_arg_parser_help_does_not_expose_removed_dump_flags():
    help_text = cli._build_arg_parser().format_help()

    assert "--dump-bbox" not in help_text
    assert "--dump-block-debug" not in help_text


def test_build_arg_parser_accepts_hidden_python_mfm_flag_without_showing_it_in_help():
    parser = cli._build_arg_parser()

    args = parser.parse_args(["--use-python-mfm", "capture.avi"])

    assert args.use_python_mfm is True
    assert "--use-python-mfm" not in parser.format_help()


def test_build_arg_parser_defaults_to_tagged_directories_and_split_logs():
    parser = cli._build_arg_parser()

    args = parser.parse_args(["capture.avi"])

    assert args.tag_dir is True
    assert args.split_log is True


@pytest.mark.parametrize("flag", ("--tag-dir", "--split-log", "--desperate-repair"))
def test_build_arg_parser_rejects_removed_flags(flag):
    with pytest.raises(SystemExit):
        cli._build_arg_parser().parse_args(["capture.avi", flag])


def test_build_arg_parser_expands_mix_and_all_without_crc():
    parser = cli._build_arg_parser()
    args = parser.parse_args(["capture.avi", "--repair-blocks", "sync,mix,line-mix"])
    assert args.repair_blocks == ("sync", "column-mix", "line-mix", "sparse-line-mix", "sparse-row-mix")
    cli._validate_option_dependencies(args, parser, ())
    assert args.desperate_repair is True
    assert "crc" not in parser.parse_args(["capture.avi", "--repair-blocks", "all"]).repair_blocks
    for removed in ("crc", "checksum"):
        with pytest.raises(SystemExit):
            parser.parse_args(["capture.avi", "--repair-blocks", removed])


def test_main_without_arguments_prints_banner_and_help(monkeypatch, capsys):
    import vbsdecode._cli_presentation as cli_presentation

    monkeypatch.setattr(sys, "argv", ["vbss.py"])

    assert cli.main() == 0

    out = capsys.readouterr().out
    assert cli_presentation._PROGRAM_VERSION in out
    assert "Vibe-coded by ZeeWolf" in out
    assert "usage: vbss.py" in out
    assert "Restore your Video Backup System backups from VHS video recordings!" in out
    assert out.index("Restore your Video Backup System backups from VHS video recordings!") < out.index(
        "usage: vbss.py"
    )


def test_main_processes_vbss_wildcard_as_batch(monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    vbss_dir = tmp_path / "vbss"
    vbss_dir.mkdir()
    first = vbss_dir / "001 - Disk One.vbss"
    second = vbss_dir / "002 - Disk Two.vbss"
    first.write_bytes(b"a")
    second.write_bytes(b"b")

    calls: list[tuple[Path, ...]] = []

    def fake_merge_vbs_to_adf(input_paths, *, options):
        calls.append(tuple(input_paths))
        input_path = input_paths[0]
        return _MergeResult(
            output_path=input_path.with_suffix(".adf"),
            label=input_path.stem,
            correct_tracks=80,
            bad_tracks=0,
            correct_sectors=880,
            bad_sectors=0,
            quality_score_bp=9_900 if "Disk One" in input_path.stem else 10_000,
            total_vbs_blocks_detected=15040,
            total_vbs_blocks_missed=0,
            sum_checksum_matches=0,
            crc8_checksum_matches=15040,
            detected_vbs_version="1.0",
            disk_identification={"selected_source": "adfw", "selected_similarity_ratio": 0.99},
            rc=0,
        )

    monkeypatch.setattr(cli, "_merge_vbs_to_adf", fake_merge_vbs_to_adf)
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(vbss_dir / "*.vbss")])

    assert cli.main() == 0

    assert calls == [(first.resolve(),), (second.resolve(),)]
    out = capsys.readouterr().out
    assert "Final multi-disk summary (2 disks):" in out
    assert "Saved VBSS backup index:" in out
    assert "Total correct tracks:" in out
    assert "160" in out
    assert "Total bad sectors:" in out
    index_path = vbss_dir / "index.json"
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    assert payload["title"] == "VBS Dump Index of vbss"
    assert [(entry["backup_name"], entry["score"]) for entry in payload["backups"]] == [
        ("001 - Disk One", "99.00%"),
        ("002 - Disk Two", "100.00%"),
    ]
    assert all(entry["identification"] == "ADF-W 99.0%" for entry in payload["backups"])
    assert payload["summary"]["Detected VBS version"] == "1.0"
    assert payload["summary"]["Total VBS blocks detected"] == "30080 (100.00%)"
    assert payload["summary"]["Total VBS blocks missed"] == "0 (0.00%)"
    assert payload["totals"]["Total Score"] == "99.50%"
    assert payload["totals"]["Total Time Taken"]
    assert index_path.with_suffix(".html").exists()


def test_has_glob_pattern_treats_brackets_without_stars_or_question_as_literal():
    assert cli._has_glob_pattern("002 - Civilization v855.01 (1992)(MicroProse)(Disk 2 of 4)[tr pl].vbss") is False
    assert cli._has_glob_pattern(r"C:\dumps\[b 393 sectors].vbss") is False
    assert cli._has_glob_pattern("foo?.vbss") is True
    assert cli._has_glob_pattern("foo*.vbss") is True
    assert cli._has_glob_pattern("foo[ab].vbss") is False
    assert cli._has_glob_pattern("foo*[ab].vbss") is True


@pytest.mark.parametrize(
    ("option_args", "option"),
    (
        (("--scan-from", "1"), "--scan-from"),
        (("--scan-to", "1"), "--scan-to"),
        (("--scan-from", "0:01"), "--scan-from"),
        (("--video-standard", "ntsc"), "--video-standard"),
        (("--video-standard=ntsc-in-pal",), "--video-standard"),
        (("--use-python-mfm",), "--use-python-mfm"),
        (("--scan-track-neighbors",), "--scan-track-neighbors"),
        (("--skip-redundant-repeats",), "--skip-redundant-repeats"),
        (("--slot-phase-jitter", "0"), "--slot-phase-jitter"),
        (("--y0-jitter", "0"), "--y0-jitter"),
        (("--col-jitter", "0"), "--col-jitter"),
        (("--tbc",), "--tbc"),
        (("--sample-effort=1",), "--sample-effort"),
        (("--probing", "raw"), "--probing"),
        (("--max-backups", "1"), "--max-backups"),
        (("--split-video",), "--split-video"),
        (("--scan", "p"), "--scan"),
        (("--field-order", "tff"), "--field-order"),
    ),
)
def test_main_rejects_video_decode_only_options_for_direct_vbss(
    monkeypatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    option_args: tuple[str, ...],
    option: str,
):
    dump_path = tmp_path / "input.vbss"
    dump_path.write_bytes(b"stub")
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(dump_path), *option_args])

    with pytest.raises(SystemExit) as excinfo:
        cli.main()

    assert excinfo.value.code == 2
    assert f"{option} requires video decoding and cannot be used with .vbss input" in capsys.readouterr().err


def test_main_processes_explicit_multiple_vbss_as_batch_without_merge(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    first = tmp_path / "001 - Disk One.vbss"
    second = tmp_path / "002 - Disk Two.vbss"
    first.write_bytes(b"a")
    second.write_bytes(b"b")

    calls: list[tuple[Path, ...]] = []

    def fake_merge_vbs_to_adf(input_paths, *, options):
        calls.append(tuple(input_paths))
        input_path = input_paths[0]
        return _MergeResult(
            output_path=input_path.with_suffix(".adf"),
            label=input_path.stem,
            correct_tracks=80,
            bad_tracks=0,
            correct_sectors=880,
            bad_sectors=0,
            rc=0,
        )

    monkeypatch.setattr(cli, "_merge_vbs_to_adf", fake_merge_vbs_to_adf)
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(first), str(second), "--dry-run"])

    assert cli.main() == 0

    assert calls == [(first.resolve(),), (second.resolve(),)]
    out = capsys.readouterr().out
    assert "Final multi-disk summary (2 disks):" in out


def test_main_processes_vbss_wildcard_as_single_merge_with_flag(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    vbss_dir = tmp_path / "vbss"
    vbss_dir.mkdir()
    first = vbss_dir / "001 - Disk One.vbss"
    second = vbss_dir / "002 - Disk Two.vbss"
    first.write_bytes(b"a")
    second.write_bytes(b"b")

    calls: list[tuple[Path, ...]] = []
    captured: dict[str, object] = {}

    def fake_merge_vbs_to_adf(input_paths, *, options):
        calls.append(tuple(input_paths))
        captured.update(vars(options))
        return _MergeResult(
            output_path=tmp_path / "merged.adf",
            label="Merged Disk",
            correct_tracks=160,
            bad_tracks=0,
            correct_sectors=1760,
            bad_sectors=0,
            rc=0,
        )

    monkeypatch.setattr(cli, "_merge_vbs_to_adf", fake_merge_vbs_to_adf)
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(vbss_dir / "*.vbss"), "--merge", "--dry-run"])

    assert cli.main() == 0

    assert calls == [(first.resolve(), second.resolve())]
    assert captured["_output_root"] == vbss_dir / "adf"
    out = capsys.readouterr().out
    assert "Final multi-disk summary" not in out


def test_run_video_decode_input_passes_restore_count_to_decode_pipeline(monkeypatch, tmp_path: Path) -> None:
    input_path = (tmp_path / "capture.avi").resolve()
    input_path.write_bytes(b"stub")

    class FakeSource:
        def close(self) -> None:
            return None

    captured: dict[str, object] = {}
    prepared_video = SimpleNamespace(
        source=FakeSource(),
        scan_start=12,
        scan_stop=345,
        scan_windows=None,
        restore_backup_numbers=None,
        restore_baseline=None,
        vbs_mode="auto",
        detect_vbs3_marker=True,
        invocation_options={},
    )

    monkeypatch.setattr(cli, "_prepare_video_decode_context", lambda *args, **kwargs: prepared_video)
    monkeypatch.setattr(
        cli,
        "_run_decode_pipeline",
        lambda source, routed_input_path, *, options: captured.update(vars(options)) or 0,
    )

    parser = cli._build_arg_parser()
    args = parser.parse_args([str(input_path), "--max-backups", "2", "--dry-run"])

    rc = video_runner._run_video_decode_input(
        args,
        input_path=input_path,
        gui_vbss_path=None,
        deps=cli._video_decode_runner_deps(args, parser),
    )

    assert rc == 0
    assert captured["scan_start"] == 12
    assert captured["scan_stop"] == 345
    assert captured["dry_run"] is True
    assert captured["detect_vbs3_marker"] is True
    assert captured["restore_count"] == 2


def test_vbss_runner_reuses_preloaded_indexes_across_batch(monkeypatch, tmp_path: Path) -> None:
    vbss_dir = tmp_path / "vbss"
    vbss_dir.mkdir()
    first = vbss_dir / "001 - Disk One.vbss"
    second = vbss_dir / "002 - Disk Two.vbss"
    first.write_bytes(b"a")
    second.write_bytes(b"b")

    preload_calls: list[tuple[bool, bool, bool]] = []
    captured_preloads: list[tuple[object | None, object | None]] = []
    preloaded_tosec = object()
    preloaded_adfw = object()

    def fake_preload(*, identify_disk: bool, brief: bool, preload_adfw: bool, stream=None, **_kwargs):
        preload_calls.append((identify_disk, brief, preload_adfw))
        return preloaded_tosec, preloaded_adfw

    def fake_merge_vbs_to_adf(input_paths, *, options):
        captured_preloads.append((options._preloaded_tosec_index, options._preloaded_adfw_index))
        input_path = input_paths[0]
        return _MergeResult(
            output_path=input_path.with_suffix(".adf"),
            label=input_path.stem,
            correct_tracks=80,
            bad_tracks=0,
            correct_sectors=880,
            bad_sectors=0,
            rc=0,
        )

    monkeypatch.setattr(cli, "_preload_identification_indexes", fake_preload)
    monkeypatch.setattr(cli, "_merge_vbs_to_adf", fake_merge_vbs_to_adf)
    parser = cli._build_arg_parser()
    args = parser.parse_args([str(first), str(second), "--id", "--dry-run"])

    assert (
        vbss_runner._run_vbss_batch_inputs(
            args,
            (first, second),
            deps=cli._vbss_runner_deps(),
        )
        == 0
    )

    assert preload_calls == [(True, False, True)]
    assert captured_preloads == [(preloaded_tosec, preloaded_adfw), (preloaded_tosec, preloaded_adfw)]


def test_main_keeps_explicit_multiple_vbss_inputs_as_single_merge_with_flag(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    first = tmp_path / "a.vbss"
    second = tmp_path / "b.vbss"
    first.write_bytes(b"a")
    second.write_bytes(b"b")

    calls: list[tuple[Path, ...]] = []

    def fake_merge_vbs_to_adf(input_paths, *, options):
        calls.append(tuple(input_paths))
        return _MergeResult(output_path=tmp_path / "out.adf", rc=0)

    monkeypatch.setattr(cli, "_merge_vbs_to_adf", fake_merge_vbs_to_adf)
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(first), str(second), "--merge", "--dry-run"])

    assert cli.main() == 0

    assert calls == [(first.resolve(), second.resolve())]
    assert "Final VBSS batch summary" not in capsys.readouterr().out


def test_main_rejects_video_decode_only_option_with_merge_dir(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.setattr(
        sys,
        "argv",
        ["vbss.py", "--merge-dir", str(tmp_path), "--field-order", "tff"],
    )

    with pytest.raises(SystemExit) as excinfo:
        cli.main()

    assert excinfo.value.code == 2
    assert "--field-order requires video decoding and cannot be used with .vbss input" in capsys.readouterr().err


def test_main_processes_merge_dir_matching_disk_indexes(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    first_dir = tmp_path / "take-1"
    second_dir = tmp_path / "take-2"
    first_dir.mkdir()
    second_dir.mkdir()
    first_a = first_dir / "012 - Disk One.vbss"
    first_b = first_dir / "013 - Disk Two.vbss"
    second_a = second_dir / "012 - Game A.vbss"
    second_b = second_dir / "013 - Game B.vbss"
    first_a.write_bytes(b"a")
    first_b.write_bytes(b"b")
    second_a.write_bytes(b"c")
    second_b.write_bytes(b"d")

    calls: list[tuple[Path, ...]] = []

    def fake_merge_vbs_to_adf(input_paths, *, options):
        calls.append(tuple(input_paths))
        input_path = input_paths[0]
        disk_identification = {
            "selected_source": "tosec" if input_path.stem.startswith("012") else "adfw",
            "selected_similarity_ratio": 0.981,
        }
        return _MergeResult(
            output_path=input_path.with_suffix(".adf"),
            label=input_path.stem,
            correct_tracks=80,
            bad_tracks=0,
            correct_sectors=880,
            bad_sectors=0 if input_path.stem.startswith("012") else 3,
            quality_score_bp=10_000 if input_path.stem.startswith("012") else 9_810,
            disk_identification=disk_identification,
            rc=0,
        )

    monkeypatch.setattr(cli, "_merge_vbs_to_adf", fake_merge_vbs_to_adf)
    monkeypatch.setattr(
        sys,
        "argv",
        ["vbss.py", "--merge-dir", str(first_dir), str(second_dir)],
    )

    assert cli.main() == 0

    assert calls == [
        (first_a.resolve(), second_a.resolve()),
        (first_b.resolve(), second_b.resolve()),
    ]
    out = capsys.readouterr().out
    assert "Final multi-disk summary (2 disks):" in out
    assert "Saved VBSS backup index:" in out
    index_path = tmp_path / "take-merged" / "index.json"
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    assert [(entry["backup_name"], entry["identification"], entry["score"]) for entry in payload["backups"]] == [
        ("012 - Disk One", "TOSEC 100%", "100.00%"),
        ("013 - Disk Two", "ADF-W 98.1%", "98.10%"),
    ]
    assert payload["summary"]["Bad sectors"] == 3
    assert payload["totals"]["Total Score"] == "99.05%"
    assert index_path.with_suffix(".html").exists()


def test_main_processes_merge_dir_with_nested_vbss_subdirectory(monkeypatch, tmp_path: Path):
    first_dir = tmp_path / "take-1"
    second_dir = tmp_path / "take-2"
    (first_dir / "vbss").mkdir(parents=True)
    second_dir.mkdir()
    first = first_dir / "vbss" / "012 - Disk One.vbss"
    second = second_dir / "012 - Game One.vbss"
    first.write_bytes(b"a")
    second.write_bytes(b"b")

    calls: list[tuple[Path, ...]] = []

    def fake_merge_vbs_to_adf(input_paths, *, options):
        calls.append(tuple(input_paths))
        return _MergeResult(output_path=tmp_path / "out.adf", rc=0)

    monkeypatch.setattr(cli, "_merge_vbs_to_adf", fake_merge_vbs_to_adf)
    monkeypatch.setattr(
        sys,
        "argv",
        ["vbss.py", "--merge-dir", str(first_dir), str(second_dir), "--dry-run"],
    )

    assert cli.main() == 0
    assert calls == [(first.resolve(), second.resolve())]


def test_main_passes_merged_output_root_for_merge_dir(monkeypatch, tmp_path: Path):
    first_dir = tmp_path / "take-1"
    second_dir = tmp_path / "take-2"
    first_dir.mkdir()
    second_dir.mkdir()
    first = first_dir / "012 - Disk One.vbss"
    second = second_dir / "012 - Game One.vbss"
    first.write_bytes(b"a")
    second.write_bytes(b"b")

    captured_roots: list[Path | None] = []

    def fake_merge_vbs_to_adf(input_paths, *, options):
        captured_roots.append(options._output_root)
        return _MergeResult(output_path=tmp_path / "out.adf", rc=0)

    monkeypatch.setattr(cli, "_merge_vbs_to_adf", fake_merge_vbs_to_adf)
    monkeypatch.setattr(
        sys,
        "argv",
        ["vbss.py", "--merge-dir", str(first_dir), str(second_dir), "--dry-run"],
    )

    assert cli.main() == 0
    assert captured_roots == [tmp_path / "take-merged"]


def test_main_merge_dir_skips_unmatched_and_unindexed_files(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    first_dir = tmp_path / "take-1"
    second_dir = tmp_path / "take-2"
    first_dir.mkdir()
    second_dir.mkdir()
    matched_a = first_dir / "012 - Disk One.vbss"
    matched_b = second_dir / "012 - Game One.vbss"
    unmatched = first_dir / "099 - Bonus Disk.vbss"
    ignored = second_dir / "bonus.vbss"
    matched_a.write_bytes(b"a")
    matched_b.write_bytes(b"b")
    unmatched.write_bytes(b"c")
    ignored.write_bytes(b"d")

    calls: list[tuple[Path, ...]] = []

    def fake_merge_vbs_to_adf(input_paths, *, options):
        calls.append(tuple(input_paths))
        return _MergeResult(output_path=tmp_path / "out.adf", rc=0)

    monkeypatch.setattr(cli, "_merge_vbs_to_adf", fake_merge_vbs_to_adf)
    monkeypatch.setattr(
        sys,
        "argv",
        ["vbss.py", "--merge-dir", str(first_dir), str(second_dir), "--dry-run"],
    )

    assert cli.main() == 0

    captured = capsys.readouterr()
    assert calls == [(matched_a.resolve(), matched_b.resolve())]
    assert "ignoring --merge-dir .vbss without numeric prefix or with a FileSystem backup" in captured.out
    assert "skipping --merge-dir groups with only one source" in captured.out


def test_main_merge_dir_errors_for_duplicate_index_in_one_directory(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    first_dir = tmp_path / "take-1"
    second_dir = tmp_path / "take-2"
    first_dir.mkdir()
    (second_dir / "vbss").mkdir(parents=True)
    (first_dir / "012 - Disk One.vbss").write_bytes(b"a")
    (first_dir / "012 - Disk Uno.vbss").write_bytes(b"b")
    (second_dir / "vbss" / "012 - Game One.vbss").write_bytes(b"c")

    monkeypatch.setattr(
        sys,
        "argv",
        ["vbss.py", "--merge-dir", str(first_dir), str(second_dir), "--dry-run"],
    )

    assert cli.main() == 1
    assert "duplicate --merge-dir disk index 012" in capsys.readouterr().err


def test_main_vbss_wildcard_log_omits_numeric_prefix(monkeypatch, tmp_path: Path):
    vbss_dir = tmp_path / "vbss"
    vbss_dir.mkdir()
    dump_path = vbss_dir / "004 - Workbench3.0.vbss"
    dump_path.write_bytes(b"a")
    monkeypatch.chdir(tmp_path)

    class FakeStream:
        def write(self, data: str) -> int:
            return len(data)

        def flush(self) -> None:
            return None

        def isatty(self) -> bool:
            return True

    def fake_merge_vbs_to_adf(input_paths, *, options):
        return _MergeResult(output_path=input_paths[0].with_suffix(".adf"), rc=0)

    monkeypatch.setattr(cli, "_merge_vbs_to_adf", fake_merge_vbs_to_adf)
    monkeypatch.setattr(sys, "stdout", FakeStream())
    monkeypatch.setattr(sys, "stderr", FakeStream())
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(vbss_dir / "*.vbss")])

    assert cli.main() == 0
    assert (vbss_dir / "log" / "004 - Workbench3.0.log").is_file()
    assert not (vbss_dir / "log" / "000 - 004 - Workbench3.0.log").exists()


def test_constants_select_ntsc_profile_from_cli_flag(monkeypatch):
    from vbsdecode import constants as constants_module

    monkeypatch.delenv("VBS_VIDEO_SYSTEM", raising=False)
    monkeypatch.setattr(sys, "argv", ["vbss.py", "--video-standard", "ntsc", "example.avi"])

    reloaded = importlib.reload(constants_module)
    try:
        assert reloaded.VIDEO_SYSTEM == "ntsc"
        assert reloaded.FRAME_HEIGHT == 221
        assert reloaded.BLOCKS_PER_FRAME == 13
        assert reloaded.FRAMES_PER_TRACK == 8
    finally:
        monkeypatch.setattr(sys, "argv", ["pytest"])
        importlib.reload(constants_module)


def test_constants_select_pal_profile_from_cli_flag_over_env(monkeypatch):
    from vbsdecode import constants as constants_module

    monkeypatch.setenv("VBS_VIDEO_SYSTEM", "ntsc")
    monkeypatch.setattr(sys, "argv", ["vbss.py", "--video-standard=pal", "example.avi"])

    reloaded = importlib.reload(constants_module)
    try:
        assert reloaded.VIDEO_SYSTEM == "pal"
        assert reloaded.FRAME_HEIGHT == 272
        assert reloaded.BLOCKS_PER_FRAME == 16
        assert reloaded.FRAMES_PER_TRACK == 6
    finally:
        monkeypatch.delenv("VBS_VIDEO_SYSTEM", raising=False)
        monkeypatch.setattr(sys, "argv", ["pytest"])
        importlib.reload(constants_module)


def test_main_auto_detects_ntsc_geometry_from_video_dimensions(monkeypatch, tmp_path: Path):
    from vbsdecode import constants as constants_module

    video_path = tmp_path / "capture.avi"
    video_path.write_bytes(b"stub")

    class _FakeInterlacedSource:
        def __init__(self, *_args, **_kwargs):
            self.video_info = "768x484, 29.97 fps, interlaced (TFF)"
            self._scan_mode = "i"

        @property
        def frame_count(self) -> int:
            return 1

        def set_scan_mode(self, mode: str) -> None:
            self.scan_mode = mode

        def close(self) -> None:
            pass

    captured: dict[str, object] = {}

    def _fake_run_decode_pipeline(*_args, **_kwargs):
        captured["video_system"] = constants_module.VIDEO_SYSTEM
        captured["frame_height"] = constants_module.FRAME_HEIGHT
        captured["blocks_per_frame"] = constants_module.BLOCKS_PER_FRAME
        return 0

    monkeypatch.setattr(cli, "InterlacedVideoFileSource", _FakeInterlacedSource)
    monkeypatch.setattr(cli, "_run_decode_pipeline", _fake_run_decode_pipeline)
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(video_path), "--brief"])

    try:
        assert cli.main() == 0
        assert captured["video_system"] == "ntsc"
        assert captured["frame_height"] == 221
        assert captured["blocks_per_frame"] == 13
    finally:
        cli._configure_video_system("pal")
        monkeypatch.delenv("VBS_VIDEO_SYSTEM", raising=False)


def test_main_without_arguments_matches_help_output(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["vbss.py"])

    assert cli.main() == 0
    no_args_output = capsys.readouterr().out

    monkeypatch.setattr(sys, "argv", ["vbss.py", "--help"])

    with pytest.raises(SystemExit) as excinfo:
        cli.main()

    assert excinfo.value.code == 0
    help_output = capsys.readouterr().out
    assert no_args_output == help_output


def test_main_launches_runtime_options_gui_only_with_params_gui(monkeypatch, tmp_path: Path):
    video_path = tmp_path / "capture.avi"
    video_path.write_bytes(b"stub")
    captured: dict[str, object] = {}

    def fake_select_runtime_options(parser: argparse.ArgumentParser, initial_argv: list[str]) -> list[str]:
        captured["initial_argv"] = list(initial_argv)
        return [str(video_path), "--brief", "--scan", "p", "--dry-run"]

    def fake_run_video_decode_input(
        args: argparse.Namespace,
        parser: argparse.ArgumentParser,
        *,
        input_path: Path,
        gui_vbss_path: Path | None,
        gui_initial_target: dict[str, object] | None,
        gui_vbss_dump=None,
    ) -> int:
        captured["args"] = args
        captured["input_path"] = input_path
        captured["gui_vbss_path"] = gui_vbss_path
        captured["gui_initial_target"] = gui_initial_target
        return 0

    monkeypatch.setattr("vbsdecode.runtime_options_gui.select_runtime_options", fake_select_runtime_options)
    monkeypatch.setattr(cli, "_run_video_decode_input", fake_run_video_decode_input)
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(video_path), "--wizard", "--wall"])

    assert cli.main() == 0

    assert captured["initial_argv"] == [str(video_path), "--wizard", "--wall"]
    assert captured["input_path"] == video_path.resolve()
    assert captured["gui_vbss_path"] is None
    assert captured["gui_initial_target"] is None
    args = captured["args"]
    assert isinstance(args, argparse.Namespace)
    assert args.brief is True
    assert args.scan == "p"
    assert args.dry_run is True
    assert args.wall is False
    assert args.params_gui is False


def test_main_does_not_launch_runtime_options_gui_for_bare_video(monkeypatch, tmp_path: Path):
    video_path = tmp_path / "capture.avi"
    video_path.write_bytes(b"stub")
    captured: dict[str, object] = {}

    def fail_select_runtime_options(parser: argparse.ArgumentParser, initial_argv: list[str]) -> list[str]:
        raise AssertionError("runtime options GUI must require --wizard")

    def fake_run_video_decode_input(args: argparse.Namespace, parser: argparse.ArgumentParser, **kwargs) -> int:
        captured["args"] = args
        return 0

    monkeypatch.setattr("vbsdecode.runtime_options_gui.select_runtime_options", fail_select_runtime_options)
    monkeypatch.setattr(cli, "_run_video_decode_input", fake_run_video_decode_input)
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(video_path)])

    assert cli.main() == 0
    assert captured["args"].params_gui is False


def test_main_params_gui_cancel_exits_without_running(monkeypatch, tmp_path: Path):
    video_path = tmp_path / "capture.avi"
    video_path.write_bytes(b"stub")

    def fail_run_video_decode_input(*args, **kwargs) -> int:
        raise AssertionError("cancelled wizard must not run the decoder")

    monkeypatch.setattr("vbsdecode.runtime_options_gui.select_runtime_options", lambda parser, initial_argv: None)
    monkeypatch.setattr(cli, "_run_video_decode_input", fail_run_video_decode_input)
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(video_path), "--wizard"])

    assert cli.main() == 0


def test_progress_message_helper_uses_shared_label_colon_format():
    assert (
        _progress_message("Assembling and repairing tracks", 4, 10)
        == "Assembling and repairing tracks: ████████░░░░░░░░░░░░ 40%"
    )


def test_progress_message_helper_falls_back_to_ascii_for_cp1250_stream():
    class Cp1250Stream(StringIO):
        encoding = "cp1250"

    assert (
        _progress_message("Assembling and repairing tracks", 4, 10, stream=Cp1250Stream())
        == "Assembling and repairing tracks: ########------------ 40%"
    )


def test_fast_chunk_progress_display_uses_shared_progress_style():
    class InteractiveStream(StringIO):
        def isatty(self) -> bool:
            return True

    stream = InteractiveStream()
    progress = _FastChunkProgressDisplay(stream=stream, width=12, total_attempts=3)

    progress.collecting(3, 12)

    assert stream.getvalue() == "\rCollecting blocks: ███░░░░░░░░░ 25% (3/12)"


def test_fast_chunk_progress_display_correcting_uses_shared_progress_style():
    class InteractiveStream(StringIO):
        def isatty(self) -> bool:
            return True

    stream = InteractiveStream()
    progress = _FastChunkProgressDisplay(stream=stream, width=12, total_attempts=2)

    progress.correcting(9, 12)

    assert stream.getvalue() == "\rCorrecting Reed-Solomon: █████████░░░ 75%"


def test_repair_progress_display_uses_shared_progress_style_without_prefix():
    class InteractiveStream(StringIO):
        def isatty(self) -> bool:
            return True

    stream = InteractiveStream()
    progress = _RepairProgressDisplay(total_work=10, stream=stream)

    progress.tick(0)

    assert stream.getvalue() == "\rRepairing track sectors: ██░░░░░░░░░░░░░░░░░░ 10%"


def test_repair_progress_display_uses_shared_progress_style_with_prefix():
    class InteractiveStream(StringIO):
        def isatty(self) -> bool:
            return True

    stream = InteractiveStream()
    progress = _RepairProgressDisplay(total_work=8, prefix="[T00]", stream=stream)

    progress.tick(0)

    assert stream.getvalue() == "\r[T00] Repairing: ██░░░░░░░░░░░░░░░░░░ 12%"


def test_main_passes_scan_window_to_decode_pipeline_for_video(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    video_path = tmp_path / "windowed.avi"
    video_path.write_bytes(b"stub")
    (tmp_path / "windowed").mkdir()
    captured: dict[str, object] = {}

    class FakeVideoSource:
        def __init__(
            self, path: Path, *, field_order: str = "tff", sample_effort: int = 1, levels: tuple[int, int] | None = None
        ):
            assert path == video_path.resolve()
            assert field_order == "tff"
            assert sample_effort == 1
            assert levels is None
            self.scan_mode = "i"
            self.scan_mode = "i"
            self.scan_mode = "i"

        @property
        def video_info(self) -> str:
            return "720x576, 25.00 fps, 50000 frames, 2000.0s"

        @property
        def supports_time_range(self) -> bool:
            return True

        @property
        def frame_count(self) -> int:
            return 50000

        @property
        def duration_seconds(self) -> float:
            return 2000.0

        def frame_index_from_seconds(self, seconds: float) -> int:
            return int(seconds * 25)

        def set_scan_mode(self, mode: str) -> None:
            self.scan_mode = mode

        def close(self) -> None:
            return None

    def fake_run_decode_pipeline(source, input_path, *, options):
        captured["source"] = source
        captured["input_path"] = input_path
        captured.update(vars(options))
        return 0

    monkeypatch.setattr(cli, "VideoFileSource", FakeVideoSource)
    monkeypatch.setattr(cli, "InterlacedVideoFileSource", FakeVideoSource)
    monkeypatch.setattr(cli, "_run_decode_pipeline", fake_run_decode_pipeline)
    monkeypatch.setattr(
        sys, "argv", ["vbss.py", str(video_path), "--scan", "p", "--scan-from", "00:10:00", "--scan-to", "00:25:00"]
    )

    assert cli.main() == 0
    assert captured["input_path"] == video_path.resolve()
    assert captured["scan_start"] == 15000
    assert captured["scan_stop"] == 37500
    assert captured["output_root"] == tmp_path / "windowed (1)"
    assert captured["invocation_options"]["scan"] == "p"
    invocation = captured["index_invocation"]
    assert invocation["argv"] == sys.argv
    assert invocation["options"]["scan_from"] == 600.0
    assert invocation["options"]["no_repair"] is False
    assert invocation["effective_options"]["scan"] == "p"
    assert invocation["effective_options"]["scan_start"] == 15000
    assert invocation["effective_options"]["scan_stop"] == 37500
    assert "Scan window:" in capsys.readouterr().out


def test_main_converts_frame_scan_window_from_physical_frames_for_interlaced_video(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    video_path = tmp_path / "windowed-interlaced.avi"
    video_path.write_bytes(b"stub")
    captured: dict[str, object] = {}

    class FakeInterlacedSource:
        def __init__(
            self, path: Path, *, field_order: str = "tff", sample_effort: int = 1, levels: tuple[int, int] | None = None
        ):
            assert path == video_path.resolve()
            assert field_order == "tff"
            assert sample_effort == 1
            assert levels is None
            self.scan_mode = "i"

        @property
        def video_info(self) -> str:
            return "720x576, 25.00 fps, 500 frames, 20.0s, interlaced (TFF)"

        @property
        def supports_time_range(self) -> bool:
            return True

        @property
        def frame_count(self) -> int:
            return 1000

        @property
        def duration_seconds(self) -> float:
            return 20.0

        def frame_index_from_seconds(self, seconds: float) -> int:
            return int(seconds * 50)

        def to_interlaced_frame_pair_base(self, frame_nr: int) -> int:
            return frame_nr * 2

        def to_progressive_frame_number(self, frame_nr: int) -> int:
            return frame_nr // 2

        def set_scan_mode(self, mode: str) -> None:
            self.scan_mode = mode

        def close(self) -> None:
            return None

    def fake_run_decode_pipeline(source, input_path, *, options):
        captured["source"] = source
        captured["input_path"] = input_path
        captured.update(vars(options))
        return 0

    monkeypatch.setattr(cli, "InterlacedVideoFileSource", FakeInterlacedSource)
    monkeypatch.setattr(cli, "_run_decode_pipeline", fake_run_decode_pipeline)
    monkeypatch.setattr(
        sys, "argv", ["vbss.py", str(video_path), "--scan", "i", "--scan-from", "12", "--scan-to", "20"]
    )

    assert cli.main() == 0
    assert captured["input_path"] == video_path.resolve()
    assert captured["scan_start"] == 24
    assert captured["scan_stop"] == 41
    assert captured["invocation_options"]["scan"] == "i"
    output = capsys.readouterr().out
    assert "Scan window: frame 12..frame 20 (frames 12-20)" in output


def test_main_reports_user_facing_scan_window_for_interlaced_timecode(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    video_path = tmp_path / "interlaced-timecode.avi"
    video_path.write_bytes(b"stub")
    captured: dict[str, object] = {}

    class FakeInterlacedSource:
        def __init__(
            self, path: Path, *, field_order: str = "tff", sample_effort: int = 1, levels: tuple[int, int] | None = None
        ):
            assert path == video_path.resolve()
            assert field_order == "tff"
            assert sample_effort == 1
            assert levels is None
            self.scan_mode = "i"

        @property
        def video_info(self) -> str:
            return "720x576, 25.00 fps, 500 frames, 20.0s, interlaced (TFF)"

        @property
        def supports_time_range(self) -> bool:
            return True

        @property
        def frame_count(self) -> int:
            return 1000

        @property
        def duration_seconds(self) -> float:
            return 20.0

        def frame_index_from_seconds(self, seconds: float) -> int:
            return int(seconds * 50)

        def to_interlaced_frame_pair_base(self, frame_nr: int) -> int:
            return frame_nr * 2

        def to_progressive_frame_number(self, frame_nr: int) -> int:
            return frame_nr // 2

        def set_scan_mode(self, mode: str) -> None:
            self.scan_mode = mode

        def close(self) -> None:
            return None

    def fake_run_decode_pipeline(source, input_path, *, options):
        captured["source"] = source
        captured["input_path"] = input_path
        captured.update(vars(options))
        return 0

    monkeypatch.setattr(cli, "InterlacedVideoFileSource", FakeInterlacedSource)
    monkeypatch.setattr(cli, "_run_decode_pipeline", fake_run_decode_pipeline)
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(video_path), "--scan", "i", "--scan-from", "00:00:12"])

    assert cli.main() == 0
    assert captured["scan_start"] == 600
    output = capsys.readouterr().out
    assert "Scan window: 00:00:12..end (frames 300-499)" in output


def test_main_uses_restore_backup_index_window_with_extended_index_columns(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    video_path = tmp_path / "restore-window-new.avi"
    video_path.write_bytes(b"stub")
    index_dir = tmp_path / "restore-window-new"
    index_dir.mkdir()
    _write_restore_index(
        index_dir / "index.json",
        (6, "Workbench3.0", 16526, 19717, 1, "adfw", 0.981),
    )
    captured: dict[str, object] = {}

    class FakeVideoSource:
        def __init__(
            self, path: Path, *, field_order: str = "tff", sample_effort: int = 1, levels: tuple[int, int] | None = None
        ):
            assert path == video_path.resolve()
            self.scan_mode = "p"

        @property
        def video_info(self) -> str:
            return "720x576, 25.00 fps, 25000 frames, 1000.0s"

        @property
        def supports_time_range(self) -> bool:
            return True

        @property
        def frame_count(self) -> int:
            return 25000

        @property
        def duration_seconds(self) -> float:
            return 1000.0

        def frame_index_from_seconds(self, seconds: float) -> int:
            return int(seconds * 25)

        def set_scan_mode(self, mode: str) -> None:
            self.scan_mode = mode

        def close(self) -> None:
            pass

    def fake_run_decode_pipeline(source, input_path, *, options):
        captured["input_path"] = input_path
        captured.update(vars(options))
        return 0

    monkeypatch.setattr(cli, "VideoFileSource", FakeVideoSource)
    monkeypatch.setattr(cli, "InterlacedVideoFileSource", FakeVideoSource)
    monkeypatch.setattr(cli, "_run_decode_pipeline", fake_run_decode_pipeline)
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(video_path), "--restore-backup", "6"])

    assert cli.main() == 0
    assert captured["scan_start"] == 16526
    assert captured["scan_stop"] == 19717
    assert captured["invocation_options"]["restore_backup"] == (6,)
    output = capsys.readouterr().out
    assert "Restore backup: 006 - Workbench3.0 (frames 16526-19717)" in output


def test_main_uses_restore_backup_index_window(monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    video_path = tmp_path / "restore-window.avi"
    video_path.write_bytes(b"stub")
    index_dir = tmp_path / "restore-window"
    index_dir.mkdir()
    _write_restore_index(
        index_dir / "index.json",
        (6, "Workbench3.0", 16526, 19717, 0, "", 0),
    )
    captured: dict[str, object] = {}

    class FakeVideoSource:
        def __init__(
            self, path: Path, *, field_order: str = "tff", sample_effort: int = 1, levels: tuple[int, int] | None = None
        ):
            assert path == video_path.resolve()
            self.scan_mode = "p"

        @property
        def video_info(self) -> str:
            return "720x576, 25.00 fps, 25000 frames, 1000.0s"

        @property
        def supports_time_range(self) -> bool:
            return True

        @property
        def frame_count(self) -> int:
            return 25000

        @property
        def duration_seconds(self) -> float:
            return 1000.0

        def frame_index_from_seconds(self, seconds: float) -> int:
            return int(seconds * 25)

        def set_scan_mode(self, mode: str) -> None:
            self.scan_mode = mode

        def close(self) -> None:
            return None

    def fake_run_decode_pipeline(source, input_path, *, options):
        captured.update(vars(options))
        return 0

    monkeypatch.setattr(cli, "VideoFileSource", FakeVideoSource)
    monkeypatch.setattr(cli, "InterlacedVideoFileSource", FakeVideoSource)
    monkeypatch.setattr(cli, "_run_decode_pipeline", fake_run_decode_pipeline)
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(video_path), "--restore-backup", "6"])

    assert cli.main() == 0
    assert captured["scan_start"] == 16526
    assert captured["scan_stop"] == 19717
    assert captured["invocation_options"]["restore_backup"] == (6,)
    output = capsys.readouterr().out
    assert "Restore backup: 006 - Workbench3.0 (frames 16526-19717)" in output
    assert "Scan window: frame 16526..frame 19717 (frames 16526-19717)" in output


def test_main_uses_restore_backup_dir_override(monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    video_path = tmp_path / "restore-dir.avi"
    video_path.write_bytes(b"stub")
    default_index_dir = tmp_path / "restore-dir"
    default_index_dir.mkdir()
    override_dir = tmp_path / "restore-dir (2)"
    override_dir.mkdir()
    _write_restore_index(
        override_dir / "index.json",
        (6, "Workbench3.0 (retry)", 26526, 29717, 0, "", 0),
    )
    captured: dict[str, object] = {}

    class FakeVideoSource:
        def __init__(
            self, path: Path, *, field_order: str = "tff", sample_effort: int = 1, levels: tuple[int, int] | None = None
        ):
            assert path == video_path.resolve()
            self.scan_mode = "p"

        @property
        def video_info(self) -> str:
            return "720x576, 25.00 fps, 25000 frames, 1000.0s"

        @property
        def supports_time_range(self) -> bool:
            return True

        @property
        def frame_count(self) -> int:
            return 35000

        @property
        def duration_seconds(self) -> float:
            return 1400.0

        def frame_index_from_seconds(self, seconds: float) -> int:
            return int(seconds * 25)

        def set_scan_mode(self, mode: str) -> None:
            self.scan_mode = mode

        def close(self) -> None:
            return None

    def fake_run_decode_pipeline(source, input_path, *, options):
        captured.update(vars(options))
        return 0

    monkeypatch.setattr(cli, "VideoFileSource", FakeVideoSource)
    monkeypatch.setattr(cli, "InterlacedVideoFileSource", FakeVideoSource)
    monkeypatch.setattr(cli, "_run_decode_pipeline", fake_run_decode_pipeline)
    monkeypatch.setattr(
        sys,
        "argv",
        ["vbss.py", str(video_path), "--restore-backup", "6", "--restore-index", str(override_dir)],
    )

    assert cli.main() == 0
    assert captured["scan_start"] == 26526
    assert captured["scan_stop"] == 29717
    assert captured["invocation_options"]["restore_backup_dir"] == str(override_dir.resolve())
    output = capsys.readouterr().out
    assert "Restore backup: 006 - Workbench3.0 (retry) (frames 26526-29717)" in output


def test_main_uses_restore_backup_index_override(monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    video_path = tmp_path / "restore-index.avi"
    video_path.write_bytes(b"stub")
    index_path = tmp_path / "chosen.json"
    _write_restore_index(
        index_path,
        (6, "Workbench3.0 custom", 36526, 39717, 0, "", 0),
    )
    captured: dict[str, object] = {}

    class FakeVideoSource:
        def __init__(
            self, path: Path, *, field_order: str = "tff", sample_effort: int = 1, levels: tuple[int, int] | None = None
        ):
            assert path == video_path.resolve()
            self.scan_mode = "p"

        @property
        def video_info(self) -> str:
            return "720x576, 25.00 fps, 25000 frames, 1000.0s"

        @property
        def supports_time_range(self) -> bool:
            return True

        @property
        def frame_count(self) -> int:
            return 45000

        @property
        def duration_seconds(self) -> float:
            return 1800.0

        def frame_index_from_seconds(self, seconds: float) -> int:
            return int(seconds * 25)

        def set_scan_mode(self, mode: str) -> None:
            self.scan_mode = mode

        def close(self) -> None:
            return None

    def fake_run_decode_pipeline(source, input_path, *, options):
        captured.update(vars(options))
        return 0

    monkeypatch.setattr(cli, "VideoFileSource", FakeVideoSource)
    monkeypatch.setattr(cli, "InterlacedVideoFileSource", FakeVideoSource)
    monkeypatch.setattr(cli, "_run_decode_pipeline", fake_run_decode_pipeline)
    monkeypatch.setattr(
        sys,
        "argv",
        ["vbss.py", str(video_path), "--restore-backup", "6", "--restore-index", str(index_path)],
    )

    assert cli.main() == 0
    assert captured["scan_start"] == 36526
    assert captured["scan_stop"] == 39717
    assert captured["invocation_options"]["restore_backup_index"] == str(index_path.resolve())
    output = capsys.readouterr().out
    assert "Restore backup: 006 - Workbench3.0 custom (frames 36526-39717)" in output


@pytest.mark.parametrize("tagged", [False, True])
@pytest.mark.parametrize("selection", ["incomplete", "bad"])
def test_main_uses_restore_incomplete_backups(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str], tagged, selection
):
    video_path = tmp_path / "restore-incomplete.avi"
    video_path.write_bytes(b"stub")
    index_dir = tmp_path / "restore-incomplete"
    index_dir.mkdir()
    if tagged:
        (index_dir / "logs").mkdir()
        index_dir = tmp_path / "restore-incomplete [96.67%,t=101,ok=83]"
        index_dir.mkdir()
    _write_restore_index(
        index_dir / "index.json",
        (1, "Disk 1", 496, 3475, 0, "tosec", 1),
        (2, "Disk 2", 4020, 6999, 2, "adfw", 0.981),
        (3, "Disk 3", 7000, 9999, 0, "adfw", 1),
        (4, "Disk 4", 10000, 12999, 5, "", 0),
        (5, "Disk 5", 13000, 15999, 0, "", 0),
    )
    captured: dict[str, object] = {}

    class FakeVideoSource:
        def __init__(
            self, path: Path, *, field_order: str = "tff", sample_effort: int = 1, levels: tuple[int, int] | None = None
        ):
            assert path == video_path.resolve()
            self.scan_mode = "p"

        @property
        def video_info(self) -> str:
            return "720x576, 25.00 fps, 25000 frames, 1000.0s"

        @property
        def supports_time_range(self) -> bool:
            return True

        @property
        def frame_count(self) -> int:
            return 25000

        @property
        def duration_seconds(self) -> float:
            return 1000.0

        def frame_index_from_seconds(self, seconds: float) -> int:
            return int(seconds * 25)

        def set_scan_mode(self, mode: str) -> None:
            self.scan_mode = mode

        def close(self) -> None:
            return None

    def fake_run_decode_pipeline(source, input_path, *, options):
        captured.update(vars(options))
        return 0

    monkeypatch.setattr(cli, "VideoFileSource", FakeVideoSource)
    monkeypatch.setattr(cli, "InterlacedVideoFileSource", FakeVideoSource)
    monkeypatch.setattr(cli, "_run_decode_pipeline", fake_run_decode_pipeline)
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(video_path), "--restore-backup", selection])

    assert cli.main() == 0
    assert captured["scan_start"] == 4020
    assert captured["scan_stop"] == 12999
    assert captured["invocation_options"]["restore_backup"] is None
    assert captured["invocation_options"]["restore_incomplete_backups"] is (selection == "incomplete")
    assert captured["invocation_options"]["restore_bad_backups"] is (selection == "bad")
    output = capsys.readouterr().out
    assert f"Restore {selection} backups: 002 (frames 4020-6999), 004 (frames 10000-12999)" in output
    assert captured["scan_windows"] == ((4020, 6999), (10000, 12999))
    assert "Scan window: frame 4020..frame 12999 (frames 4020-12999)" in output


def test_restore_bad_selects_errors_and_missing_independently_of_identification(tmp_path):
    from vbsdecode._backup_index import _resolve_incomplete_restore_backup_windows

    root = tmp_path / "capture"
    root.mkdir()
    index = root / "index.json"
    _write_restore_index(
        index,
        (1, "Clean 99.4", 100, 199, 0, "adfw", 0.994),
        (2, "Bad", 200, 299, 1, "", 0),
        (3, "Bad unused", 300, 399, 1, "adfw", 1),
        (4, "Missing", 400, 499, 0, "", 0),
        (5, "TOSEC with errors", 500, 599, 1, "tosec", 1),
        (6, "Clean", 600, 699, 0, "", 0),
    )
    payload = json.loads(index.read_text(encoding="utf-8"))
    payload["backups"][2]["bad_unused_sectors"] = 1
    payload["backups"][3]["missing_sectors"] = 11
    index.write_text(json.dumps(payload), encoding="utf-8")
    windows = _resolve_incomplete_restore_backup_windows(tmp_path / "capture.avi", bad_only=True)
    assert [window.backup_number for window in windows] == [2, 3, 4, 5]
    incomplete = _resolve_incomplete_restore_backup_windows(tmp_path / "capture.avi")
    assert [window.backup_number for window in incomplete] == [1, 2, 4]


def test_restore_index_requires_explicit_choice_when_multiple_indexes_exist(tmp_path):
    from vbsdecode._backup_index import _restore_backup_index_candidates

    video = tmp_path / "capture.avi"
    roots = [tmp_path / "capture", tmp_path / "capture [96.67%,t=101]"]
    for root in roots:
        root.mkdir()
        _write_restore_index(root / "index.json", (1, "Disk", 100, 200, 1, "", 0))
    with pytest.raises(ValueError, match="choose one with --restore-index"):
        _restore_backup_index_candidates(video)
    assert _restore_backup_index_candidates(video, restore_backup_dir=roots[0]) == (roots[0] / "index.json",)
    assert _restore_backup_index_candidates(video, restore_backup_index=roots[1] / "index.json") == (
        roots[1] / "index.json",
    )


def test_restore_index_does_not_match_another_video_with_longer_stem(tmp_path):
    from vbsdecode._backup_index import _restore_backup_index_candidates

    (tmp_path / "capture [other].avi").write_bytes(b"stub")
    other = tmp_path / "capture [other] [96.67%]"
    other.mkdir()
    _write_restore_index(other / "index.json", (1, "Other", 100, 200, 1, "", 0))
    assert _restore_backup_index_candidates(tmp_path / "capture.avi") == ()


def test_main_uses_restore_incomplete_backups_without_identification(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    video_path = tmp_path / "restore-incomplete-legacy.avi"
    video_path.write_bytes(b"stub")
    index_dir = tmp_path / "restore-incomplete-legacy"
    index_dir.mkdir()
    _write_restore_index(
        index_dir / "index.json",
        (1, "Disk 1", 496, 3475, 0, "", 0),
        (2, "Disk 2", 4020, 6999, 2, "", 0),
    )
    captured: dict[str, object] = {}

    class FakeVideoSource:
        def __init__(
            self, path: Path, *, field_order: str = "tff", sample_effort: int = 1, levels: tuple[int, int] | None = None
        ):
            assert path == video_path.resolve()
            self.scan_mode = "p"

        @property
        def video_info(self) -> str:
            return "720x576, 25.00 fps, 25000 frames, 1000.0s"

        @property
        def supports_time_range(self) -> bool:
            return True

        @property
        def frame_count(self) -> int:
            return 25000

        @property
        def duration_seconds(self) -> float:
            return 1000.0

        def frame_index_from_seconds(self, seconds: float) -> int:
            return int(seconds * 25)

        def set_scan_mode(self, mode: str) -> None:
            self.scan_mode = mode

        def close(self) -> None:
            return None

    def fake_run_decode_pipeline(source, input_path, *, options):
        captured.update(vars(options))
        return 0

    monkeypatch.setattr(cli, "VideoFileSource", FakeVideoSource)
    monkeypatch.setattr(cli, "InterlacedVideoFileSource", FakeVideoSource)
    monkeypatch.setattr(cli, "_run_decode_pipeline", fake_run_decode_pipeline)
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(video_path), "--restore-backup", "incomplete"])

    assert cli.main() == 0
    assert captured["scan_start"] == 4020
    assert captured["scan_stop"] == 6999
    output = capsys.readouterr().out
    assert "Restore incomplete backups: 002 (frames 4020-6999)" in output
    assert captured["scan_windows"] == ((4020, 6999),)


def test_main_uses_multiple_restore_backup_windows_from_csv(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    video_path = tmp_path / "restore-window-multi.avi"
    video_path.write_bytes(b"stub")
    index_dir = tmp_path / "restore-window-multi"
    index_dir.mkdir()
    _write_restore_index(
        index_dir / "index.json",
        (2, "Disk 2", 3194, 6381, 1, "adfw", 0.812),
        (3, "Disk 3", 6528, 9711, 1, "adfw", 0.975),
        (4, "Disk 4", 9856, 13044, 1, "adfw", 0.706),
    )
    captured: dict[str, object] = {}

    class FakeVideoSource:
        def __init__(
            self, path: Path, *, field_order: str = "tff", sample_effort: int = 1, levels: tuple[int, int] | None = None
        ):
            assert path == video_path.resolve()
            self.scan_mode = "p"

        @property
        def video_info(self) -> str:
            return "720x576, 25.00 fps, 25000 frames, 1000.0s"

        @property
        def supports_time_range(self) -> bool:
            return True

        @property
        def frame_count(self) -> int:
            return 25000

        @property
        def duration_seconds(self) -> float:
            return 1000.0

        def frame_index_from_seconds(self, seconds: float) -> int:
            return int(seconds * 25)

        def set_scan_mode(self, mode: str) -> None:
            self.scan_mode = mode

        def close(self) -> None:
            return None

    def fake_run_decode_pipeline(source, input_path, *, options):
        captured.update(vars(options))
        return 0

    monkeypatch.setattr(cli, "VideoFileSource", FakeVideoSource)
    monkeypatch.setattr(cli, "InterlacedVideoFileSource", FakeVideoSource)
    monkeypatch.setattr(cli, "_run_decode_pipeline", fake_run_decode_pipeline)
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(video_path), "--restore-backup", "002,003,004"])

    assert cli.main() == 0
    assert captured["scan_start"] == 3194
    assert captured["scan_stop"] == 13044
    assert captured["invocation_options"]["restore_backup"] == (2, 3, 4)
    output = capsys.readouterr().out
    assert "Restore backups: 002 (frames 3194-6381), 003 (frames 6528-9711), 004 (frames 9856-13044)" in output
    assert captured["scan_windows"] == ((3194, 6381), (6528, 9711), (9856, 13044))
    assert "Scan window: frame 3194..frame 13044 (frames 3194-13044)" in output


def test_main_uses_multiple_restore_backup_windows_from_range(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    video_path = tmp_path / "restore-window-range.avi"
    video_path.write_bytes(b"stub")
    index_dir = tmp_path / "restore-window-range"
    index_dir.mkdir()
    _write_restore_index(
        index_dir / "index.json",
        (2, "Disk 2", 3194, 6381, 1, "adfw", 0.812),
        (3, "Disk 3", 6528, 9711, 1, "adfw", 0.975),
        (4, "Disk 4", 9856, 13044, 1, "adfw", 0.706),
    )
    captured: dict[str, object] = {}

    class FakeVideoSource:
        def __init__(
            self, path: Path, *, field_order: str = "tff", sample_effort: int = 1, levels: tuple[int, int] | None = None
        ):
            assert path == video_path.resolve()
            self.scan_mode = "p"

        @property
        def video_info(self) -> str:
            return "720x576, 25.00 fps, 25000 frames, 1000.0s"

        @property
        def supports_time_range(self) -> bool:
            return True

        @property
        def frame_count(self) -> int:
            return 25000

        @property
        def duration_seconds(self) -> float:
            return 1000.0

        def frame_index_from_seconds(self, seconds: float) -> int:
            return int(seconds * 25)

        def set_scan_mode(self, mode: str) -> None:
            self.scan_mode = mode

        def close(self) -> None:
            return None

    def fake_run_decode_pipeline(source, input_path, *, options):
        captured.update(vars(options))
        return 0

    monkeypatch.setattr(cli, "VideoFileSource", FakeVideoSource)
    monkeypatch.setattr(cli, "InterlacedVideoFileSource", FakeVideoSource)
    monkeypatch.setattr(cli, "_run_decode_pipeline", fake_run_decode_pipeline)
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(video_path), "--restore-backup", "002-004"])

    assert cli.main() == 0
    assert captured["scan_start"] == 3194
    assert captured["scan_stop"] == 13044
    assert captured["invocation_options"]["restore_backup"] == (2, 3, 4)
    output = capsys.readouterr().out
    assert "Restore backups: 002 (frames 3194-6381), 003 (frames 6528-9711), 004 (frames 9856-13044)" in output
    assert captured["scan_windows"] == ((3194, 6381), (6528, 9711), (9856, 13044))


def test_main_reports_restore_backup_conflict_with_explicit_scan_window(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    video_path = tmp_path / "restore-conflict.avi"
    video_path.write_bytes(b"stub")

    monkeypatch.setattr(sys, "argv", ["vbss.py", str(video_path), "--restore-backup", "6", "--scan-from", "12"])

    with pytest.raises(SystemExit) as excinfo:
        cli.main()

    assert excinfo.value.code == 2
    assert "--restore-backup cannot be combined with --scan-from or --scan-to" in capsys.readouterr().err


def test_main_reports_restore_backup_override_without_restore_backup(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    video_path = tmp_path / "restore-missing-selection.avi"
    video_path.write_bytes(b"stub")
    override_dir = tmp_path / "restore-missing-selection (1)"
    override_dir.mkdir()

    monkeypatch.setattr(
        sys,
        "argv",
        ["vbss.py", str(video_path), "--restore-index", str(override_dir)],
    )

    with pytest.raises(SystemExit) as excinfo:
        cli.main()

    assert excinfo.value.code == 2
    assert ("--restore-index requires --restore-backup") in capsys.readouterr().err


def test_main_disables_autodetect_for_forced_interlaced_scan_mode(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    video_path = tmp_path / "forced-interlaced.avi"
    video_path.write_bytes(b"stub")
    captured: dict[str, object] = {}

    class FakeInterlacedSource:
        def __init__(
            self, path: Path, *, field_order: str = "tff", sample_effort: int = 1, levels: tuple[int, int] | None = None
        ):
            assert path == video_path.resolve()
            assert field_order == "tff"
            assert sample_effort == 1
            assert levels is None

        @property
        def video_info(self) -> str:
            return "720x576, 50.00 fps, 10 frames, 0.2s, interlaced (TFF)"

        @property
        def supports_time_range(self) -> bool:
            return True

        @property
        def frame_count(self) -> int:
            return 10

        @property
        def duration_seconds(self) -> float:
            return 0.2

        def frame_index_from_seconds(self, seconds: float) -> int:
            return int(seconds * 50)

        def set_scan_mode(self, mode: str) -> None:
            self.scan_mode = mode

        def close(self) -> None:
            return None

    def fake_run_decode_pipeline(source, input_path, *, options):
        captured["source"] = source
        captured.update(vars(options))
        return 0

    monkeypatch.setattr(cli, "InterlacedVideoFileSource", FakeInterlacedSource)
    monkeypatch.setattr(cli, "_run_decode_pipeline", fake_run_decode_pipeline)
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(video_path), "--scan", "i"])

    assert cli.main() == 0
    assert captured["invocation_options"]["scan"] == "i"
    output = capsys.readouterr().out
    assert "Opened video: 720x576 (ratio 1.25, assuming PAL), 50.00 fps, 10 frames, 0.2s" in output
    assert "Auto-detected video system:" not in output


def test_main_applies_prechecked_scan_mode_before_opened_video_log(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    video_path = tmp_path / "prechecked.avi"
    video_path.write_bytes(b"stub")
    captured: dict[str, object] = {}

    class FakeInterlacedSource:
        def __init__(
            self, path: Path, *, field_order: str = "tff", sample_effort: int = 1, levels: tuple[int, int] | None = None
        ):
            assert path == video_path.resolve()
            assert field_order == "tff"
            assert sample_effort == 1
            assert levels is None
            self.scan_mode = "i"

        @property
        def video_info(self) -> str:
            if self.scan_mode == "p":
                return "720x576, 25.00 fps, 1650 frames, 01:06.000s"
            return "720x576, 25.00 fps, 1650 frames, 01:06.000s, interlaced (TFF)"

        @property
        def supports_time_range(self) -> bool:
            return True

        @property
        def frame_count(self) -> int:
            return 1650

        @property
        def duration_seconds(self) -> float:
            return 66.0

        def frame_index_from_seconds(self, seconds: float) -> int:
            return int(seconds * 25)

        def set_scan_mode(self, mode: str) -> None:
            self.scan_mode = mode

        def close(self) -> None:
            return None

    def fake_run_decode_pipeline(source, input_path, *, options):
        captured["source"] = source
        captured.update(vars(options))
        return 0

    monkeypatch.setattr(cli, "InterlacedVideoFileSource", FakeInterlacedSource)
    monkeypatch.setattr(
        cli,
        "_detect_auto_scan_mode_from_sampled_data_frames",
        lambda source: _AutoScanModePrecheckResult(
            scan_mode="i",
            sampled_data_frame_ids=("432",),
            frame_nr=432,
            detection=SimpleNamespace(is_progressive=False, duplicated_pair_ratio=0.05, evaluated_pairs=48),
        ),
    )
    monkeypatch.setattr(cli, "_run_decode_pipeline", fake_run_decode_pipeline)
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(video_path)])

    assert cli.main() == 0
    assert captured["source"].scan_mode == "i"
    assert captured["invocation_options"]["scan"] == "i"
    output = capsys.readouterr().out
    assert "Opened video: 720x576 (ratio 1.25, assuming PAL), 25.00 fps, 1650 frames, 01:06.000s" in output
    assert "Video scan type detected: interlaced (analyzed frame(s): 432)" in output


def test_main_reuses_interlaced_source_for_precheck_when_rewind_is_supported(monkeypatch, tmp_path: Path):
    video_path = tmp_path / "prechecked-reuse.avi"
    video_path.write_bytes(b"stub")
    captured: dict[str, object] = {}

    class FakeInterlacedSource:
        init_count = 0
        rewind_count = 0

        def __init__(
            self, path: Path, *, field_order: str = "tff", sample_effort: int = 1, levels: tuple[int, int] | None = None
        ):
            assert path == video_path.resolve()
            assert field_order == "tff"
            assert sample_effort == 1
            assert levels is None
            type(self).init_count += 1
            self.scan_mode = "i"

        @property
        def video_info(self) -> str:
            return "720x576, 25.00 fps, 1650 frames, 01:06.000s"

        @property
        def supports_time_range(self) -> bool:
            return True

        @property
        def frame_count(self) -> int:
            return 1650

        @property
        def duration_seconds(self) -> float:
            return 66.0

        def frame_index_from_seconds(self, seconds: float) -> int:
            return int(seconds * 25)

        def rewind(self) -> None:
            type(self).rewind_count += 1

        def set_scan_mode(self, mode: str) -> None:
            self.scan_mode = mode

        def close(self) -> None:
            return None

    def fake_run_decode_pipeline(source, input_path, **kwargs):
        captured["source"] = source
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(cli, "InterlacedVideoFileSource", FakeInterlacedSource)
    monkeypatch.setattr(
        cli,
        "_detect_auto_scan_mode_from_sampled_data_frames",
        lambda source: _AutoScanModePrecheckResult(
            scan_mode="p",
            sampled_data_frame_ids=("647",),
            frame_nr=647,
            detection=SimpleNamespace(is_progressive=True, duplicated_pair_ratio=1.0, evaluated_pairs=24),
        ),
    )
    monkeypatch.setattr(cli, "_run_decode_pipeline", fake_run_decode_pipeline)
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(video_path)])

    assert cli.main() == 0
    assert FakeInterlacedSource.init_count == 1
    assert FakeInterlacedSource.rewind_count == 1
    assert captured["source"].scan_mode == "p"


def test_main_gui_vbss_infers_video_path_when_omitted(monkeypatch, tmp_path: Path):
    video_path = tmp_path / "capture.avi"
    video_path.write_bytes(b"stub")
    gui_vbss_path = tmp_path / "run.vbss"
    _vbs_dump_module.write_vbs_dump(
        gui_vbss_path,
        VbsDiskDump(
            label="Disk",
            source_path=str(video_path),
            first_data_frame=0,
            detected_vbs_version="1",
            invocation=None,
            tracks=(),
        ),
    )
    captured: dict[str, object] = {}
    reads = []
    original_read = Path.read_bytes

    def read_bytes(path):
        if path.resolve() == gui_vbss_path.resolve():
            reads.append(path)
        return original_read(path)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)

    class FakeVideoSource:
        def __init__(
            self,
            path: Path,
            *,
            field_order: str = "tff",
            sample_effort: int = 1,
            levels: tuple[int, int] | None = None,
        ):
            captured["source_path"] = path
            self.scan_mode = "i"

        @property
        def video_info(self) -> str:
            return "720x576, 50.00 fps, 100 frames, 2.0s"

        @property
        def fps(self) -> float:
            return 50.0

        def frame_numbers(self) -> list[int]:
            return [0]

        def load_gray(self, n: int) -> np.ndarray:
            return np.zeros((576, 720), dtype=np.uint8)

        def set_scan_mode(self, mode: str) -> None:
            self.scan_mode = mode

        def close(self) -> None:
            return None

    def fake_run_vbs_inspector(
        source, initial_bbox, initial_frame, initial_sample_effort=1, vbss_path=None, loaded_dump=None
    ):
        captured["vbss_path"] = vbss_path
        captured["loaded_dump"] = loaded_dump
        inspector = gui_module.VbsInspector(
            source, initial_bbox, initial_frame, vbss_path=vbss_path, loaded_dump=loaded_dump
        )
        assert inspector._load_current_vbss_dump() is loaded_dump
        assert inspector._load_current_vbss_dump() is loaded_dump

    import vbsdecode.gui as gui_module

    monkeypatch.setattr(cli, "VideoFileSource", FakeVideoSource)
    monkeypatch.setattr(cli, "InterlacedVideoFileSource", FakeVideoSource)
    monkeypatch.setattr(gui_module, "run_vbs_inspector", fake_run_vbs_inspector)
    monkeypatch.setattr(sys, "argv", ["vbss.py", "--inspect", str(gui_vbss_path)])

    assert cli.main() == 0
    assert captured["source_path"] == video_path.resolve()
    assert captured["vbss_path"] == gui_vbss_path.resolve()
    assert captured["loaded_dump"].source_path == str(video_path)
    assert len(reads) == 1


def test_main_rejects_directory_input(monkeypatch, tmp_path: Path):
    frame_dir = tmp_path / "frames"
    frame_dir.mkdir()

    monkeypatch.setattr(sys, "argv", ["vbss.py", str(frame_dir)])

    with pytest.raises(SystemExit) as excinfo:
        cli.main()

    assert excinfo.value.code == 2


def test_main_restores_gui_video_system_from_vbss_invocation(monkeypatch, tmp_path: Path):
    from vbsdecode import constants as constants_module

    video_path = tmp_path / "capture.avi"
    video_path.write_bytes(b"stub")
    gui_vbss_path = tmp_path / "capture.vbss"
    _vbs_dump_module.write_vbs_dump(
        gui_vbss_path,
        VbsDiskDump(
            label="Disk",
            source_path=str(video_path),
            first_data_frame=0,
            detected_vbs_version="1",
            invocation={"video_system": "ntsc", "ntsc_in_pal": True},
            tracks=(),
        ),
    )
    captured: dict[str, object] = {}

    class FakeVideoSource:
        def __init__(
            self,
            path: Path,
            *,
            field_order: str = "tff",
            sample_effort: int = 1,
            levels: tuple[int, int] | None = None,
        ):
            assert path == video_path.resolve()
            self.scan_mode = "i"
            self.ntsc_in_pal = False

        @property
        def video_info(self) -> str:
            return "720x576, 50.00 fps, 100 frames, 2.0s"

        @property
        def fps(self) -> float:
            return 50.0

        def frame_numbers(self) -> list[int]:
            return [0]

        def load_gray(self, n: int) -> np.ndarray:
            return np.zeros((576, 720), dtype=np.uint8)

        def set_scan_mode(self, mode: str) -> None:
            self.scan_mode = mode

        def close(self) -> None:
            return None

    def fake_run_vbs_inspector(
        source, initial_bbox, initial_frame, initial_sample_effort=1, vbss_path=None, loaded_dump=None
    ):
        captured["video_system"] = constants_module.VIDEO_SYSTEM
        captured["blocks_per_frame"] = constants_module.BLOCKS_PER_FRAME
        captured["ntsc_in_pal"] = source.ntsc_in_pal
        captured["vbss_path"] = vbss_path

    fake_gui_module = ModuleType("vbsdecode.gui")
    fake_gui_module.run_vbs_inspector = fake_run_vbs_inspector

    monkeypatch.setattr(cli, "VideoFileSource", FakeVideoSource)
    monkeypatch.setattr(cli, "InterlacedVideoFileSource", FakeVideoSource)
    monkeypatch.setitem(sys.modules, "vbsdecode.gui", fake_gui_module)
    monkeypatch.setattr(sys, "argv", ["vbss.py", "--inspect", str(gui_vbss_path)])

    try:
        assert cli.main() == 0
        assert captured["video_system"] == "ntsc"
        assert captured["blocks_per_frame"] == 13
        assert captured["ntsc_in_pal"] is True
        assert captured["vbss_path"] == gui_vbss_path.resolve()
    finally:
        cli._configure_video_system("pal")
        monkeypatch.delenv("VBS_VIDEO_SYSTEM", raising=False)


def test_main_passes_y0_jitter_to_decode_pipeline(monkeypatch, tmp_path: Path):
    video_path = tmp_path / "capture.avi"
    video_path.write_bytes(b"stub")
    captured: dict[str, object] = {}

    class FakeVideoSource:
        def __init__(
            self, path: Path, *, field_order: str = "tff", sample_effort: int = 1, levels: tuple[int, int] | None = None
        ):
            assert path == video_path.resolve()
            assert field_order == "tff"
            assert sample_effort == 1
            assert levels is None
            self.scan_mode = "i"

        @property
        def video_info(self) -> str:
            return "720x576, 50.00 fps, 10 frames, 0.2s"

        @property
        def fps(self) -> float:
            return 50.0

        @property
        def supports_time_range(self) -> bool:
            return True

        @property
        def frame_count(self) -> int:
            return 10

        @property
        def duration_seconds(self) -> float:
            return 0.2

        def frame_index_from_seconds(self, seconds: float) -> int:
            return int(seconds * 50)

        def set_scan_mode(self, mode: str) -> None:
            self.scan_mode = mode

        def close(self) -> None:
            return None

    def fake_run_decode_pipeline(source, input_path, *, options):
        captured["input_path"] = input_path
        captured.update(vars(options))
        return 0

    monkeypatch.setattr(cli, "InterlacedVideoFileSource", FakeVideoSource)
    monkeypatch.setattr(cli, "_run_decode_pipeline", fake_run_decode_pipeline)
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(video_path), "--scan", "i", "--y0-jitter", "2"])

    assert cli.main() == 0
    assert captured["input_path"] == video_path.resolve()
    assert captured["y0_jitter"] == 2
    assert captured["supplied_cli_options"] == ("--scan", "--y0-jitter")


def test_main_passes_sample_effort_to_source(monkeypatch, tmp_path: Path):
    video_path = tmp_path / "sample-effort.avi"
    video_path.write_bytes(b"stub")
    captured: dict[str, object] = {}

    class FakeVideoSource:
        def __init__(self, path: Path, *, sample_effort: int = 1, levels: tuple[int, int] | None = None):
            captured["path"] = path
            captured["sample_effort"] = sample_effort
            assert levels is None

        @property
        def video_info(self) -> str:
            return "720x576, 25.00 fps, 10 frames, 0.4s"

        @property
        def supports_time_range(self) -> bool:
            return True

        @property
        def frame_count(self) -> int:
            return 10

        @property
        def duration_seconds(self) -> float:
            return 0.4

        def frame_index_from_seconds(self, seconds: float) -> int:
            return int(seconds * 25)

        def set_scan_mode(self, mode: str) -> None:
            self.scan_mode = mode

        def close(self) -> None:
            return None

    monkeypatch.setattr(cli, "VideoFileSource", FakeVideoSource)
    monkeypatch.setattr(cli, "_run_decode_pipeline", lambda *args, **kwargs: 0)
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(video_path), "--scan", "p", "--sample-effort", "5"])

    assert cli.main() == 0
    assert captured == {
        "path": video_path.resolve(),
        "sample_effort": 5,
    }


def test_main_passes_vbs_mode_to_decode_pipeline(monkeypatch, tmp_path: Path):
    video_path = tmp_path / "vbs-force.avi"
    video_path.write_bytes(b"stub")
    captured: dict[str, object] = {}

    class FakeVideoSource:
        def __init__(self, path: Path, *, sample_effort: int = 1, levels: tuple[int, int] | None = None):
            assert path == video_path.resolve()
            assert sample_effort == 1
            assert levels is None

        @property
        def video_info(self) -> str:
            return "720x576, 25.00 fps, 10 frames, 0.4s"

        @property
        def supports_time_range(self) -> bool:
            return True

        @property
        def frame_count(self) -> int:
            return 10

        @property
        def duration_seconds(self) -> float:
            return 0.4

        def frame_index_from_seconds(self, seconds: float) -> int:
            return int(seconds * 25)

        def set_scan_mode(self, mode: str) -> None:
            self.scan_mode = mode

        def close(self) -> None:
            return None

    def fake_run_decode_pipeline(source, input_path, *, options):
        captured.update(vars(options))
        return 0

    monkeypatch.setattr(cli, "VideoFileSource", FakeVideoSource)
    monkeypatch.setattr(cli, "_run_decode_pipeline", fake_run_decode_pipeline)
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(video_path), "--scan", "p", "--vbs", "1"])

    assert cli.main() == 0
    assert captured["vbs_mode"] == "crc8"


def test_main_passes_desperate_repair_flag_to_decode_pipeline(monkeypatch, tmp_path: Path):
    video_path = tmp_path / "desperate.avi"
    video_path.write_bytes(b"stub")
    captured: dict[str, object] = {}

    class FakeVideoSource:
        def __init__(self, path: Path, *, sample_effort: int = 1, levels: tuple[int, int] | None = None):
            assert path == video_path.resolve()
            assert sample_effort == 1
            assert levels is None

        @property
        def video_info(self) -> str:
            return "720x576, 25.00 fps, 10 frames, 0.4s"

        @property
        def supports_time_range(self) -> bool:
            return True

        @property
        def frame_count(self) -> int:
            return 10

        @property
        def duration_seconds(self) -> float:
            return 0.4

        def frame_index_from_seconds(self, seconds: float) -> int:
            return int(seconds * 25)

        def set_scan_mode(self, mode: str) -> None:
            self.scan_mode = mode

        def close(self) -> None:
            return None

    def fake_run_decode_pipeline(source, input_path, *, options):
        captured.update(vars(options))
        return 0

    monkeypatch.setattr(cli, "VideoFileSource", FakeVideoSource)
    monkeypatch.setattr(cli, "_run_decode_pipeline", fake_run_decode_pipeline)
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(video_path), "--scan", "p", "--repair-blocks", "mix"])

    assert cli.main() == 0
    assert captured["desperate_repair"] is True
    assert captured["repair"] is True


def test_main_passes_repair_budget_to_decode_pipeline(monkeypatch, tmp_path: Path):
    video_path = tmp_path / "repair-budget.avi"
    video_path.write_bytes(b"stub")
    captured: dict[str, object] = {}

    class FakeVideoSource:
        def __init__(self, path: Path, *, sample_effort: int = 1, levels: tuple[int, int] | None = None):
            assert path == video_path.resolve()
            assert sample_effort == 1
            assert levels is None

        @property
        def video_info(self) -> str:
            return "720x576, 25.00 fps, 10 frames, 0.4s"

        @property
        def supports_time_range(self) -> bool:
            return True

        @property
        def frame_count(self) -> int:
            return 10

        @property
        def duration_seconds(self) -> float:
            return 0.4

        def frame_index_from_seconds(self, seconds: float) -> int:
            return int(seconds * 25)

        def set_scan_mode(self, mode: str) -> None:
            self.scan_mode = mode

        def close(self) -> None:
            return None

    def fake_run_decode_pipeline(source, input_path, *, options):
        captured.update(vars(options))
        return 0

    monkeypatch.setattr(cli, "VideoFileSource", FakeVideoSource)
    monkeypatch.setattr(cli, "_run_decode_pipeline", fake_run_decode_pipeline)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "vbss.py",
            str(video_path),
            "--scan",
            "p",
            "--repair-max-candidates-per-block",
            "5",
            "--repair-max-combinations",
            "2048",
            "--repair-max-passes",
            "7",
            "--verify-amiga-dos",
            "--dos-crc-repair-max-passes",
            "9",
        ],
    )

    assert cli.main() == 0
    assert captured["repair_budget"] == RepairBudget(
        max_candidates_per_block=5,
        max_combinations=2048,
        max_passes=7,
        dos_crc_max_passes=9,
    )


def test_main_enables_repair_without_desperate_repair(monkeypatch, tmp_path: Path):
    video_path = tmp_path / "normal.avi"
    video_path.write_bytes(b"stub")
    captured: dict[str, object] = {}

    class FakeVideoSource:
        def __init__(self, path: Path, *, sample_effort: int = 1, levels: tuple[int, int] | None = None):
            assert path == video_path.resolve()
            assert sample_effort == 1
            assert levels is None

        @property
        def video_info(self) -> str:
            return "720x576, 25.00 fps, 10 frames, 0.4s"

        @property
        def supports_time_range(self) -> bool:
            return True

        @property
        def frame_count(self) -> int:
            return 10

        @property
        def duration_seconds(self) -> float:
            return 0.4

        def frame_index_from_seconds(self, seconds: float) -> int:
            return int(seconds * 25)

        def set_scan_mode(self, mode: str) -> None:
            self.scan_mode = mode

        def close(self) -> None:
            return None

    def fake_run_decode_pipeline(source, input_path, *, options):
        captured.update(vars(options))
        return 0

    monkeypatch.setattr(cli, "VideoFileSource", FakeVideoSource)
    monkeypatch.setattr(cli, "_run_decode_pipeline", fake_run_decode_pipeline)
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(video_path), "--scan", "p"])

    assert cli.main() == 0
    assert captured["desperate_repair"] is False
    assert captured["repair"] is True


def test_main_passes_skip_redundant_repeats_flag_to_decode_pipeline(monkeypatch, tmp_path: Path):
    video_path = tmp_path / "capture.avi"
    video_path.write_bytes(b"stub")
    captured: dict[str, object] = {}

    class FakeVideoSource:
        def __init__(self, path: Path, *, sample_effort: int = 1, levels: tuple[int, int] | None = None):
            assert path == video_path.resolve()
            assert sample_effort == 1
            assert levels is None

        @property
        def video_info(self) -> str:
            return "720x576, 25.00 fps, 10 frames, 0.4s"

        @property
        def fps(self) -> float:
            return 25.0

        @property
        def supports_time_range(self) -> bool:
            return True

        @property
        def frame_count(self) -> int:
            return 10

        @property
        def duration_seconds(self) -> float:
            return 0.4

        def frame_index_from_seconds(self, seconds: float) -> int:
            return int(seconds * 25)

        def set_scan_mode(self, mode: str) -> None:
            self.scan_mode = mode

        def close(self) -> None:
            return None

    def fake_run_decode_pipeline(source, input_path, *, options):
        captured.update(vars(options))
        return 0

    monkeypatch.setattr(cli, "VideoFileSource", FakeVideoSource)
    monkeypatch.setattr(cli, "_run_decode_pipeline", fake_run_decode_pipeline)
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(video_path), "--scan", "p", "--skip-redundant-repeats"])

    assert cli.main() == 0
    assert captured["skip_redundant_repeats"] is True


def test_main_passes_repair_blocks_flag_to_decode_pipeline(monkeypatch, tmp_path: Path):
    video_path = tmp_path / "capture.avi"
    video_path.write_bytes(b"stub")
    captured: dict[str, object] = {}

    class FakeVideoSource:
        def __init__(self, path: Path, *, sample_effort: int = 1, levels: tuple[int, int] | None = None):
            assert path == video_path.resolve()
            assert sample_effort == 1
            assert levels is None

        @property
        def video_info(self) -> str:
            return "720x576, 25.00 fps, 10 frames, 0.4s"

        @property
        def fps(self) -> float:
            return 25.0

        @property
        def supports_time_range(self) -> bool:
            return True

        @property
        def frame_count(self) -> int:
            return 10

        @property
        def duration_seconds(self) -> float:
            return 0.4

        def frame_index_from_seconds(self, seconds: float) -> int:
            return int(seconds * 25)

        def set_scan_mode(self, mode: str) -> None:
            self.scan_mode = mode

        def close(self) -> None:
            return None

    def fake_run_decode_pipeline(source, input_path, *, options):
        captured.update(vars(options))
        return 0

    monkeypatch.setattr(cli, "VideoFileSource", FakeVideoSource)
    monkeypatch.setattr(cli, "_run_decode_pipeline", fake_run_decode_pipeline)
    monkeypatch.setattr(
        sys,
        "argv",
        ["vbss.py", str(video_path), "--scan", "p", "--repair-blocks", "sync,known"],
    )

    assert cli.main() == 0
    assert captured["repair_blocks"] == ("sync", "known")


def test_main_passes_split_flag_to_decode_pipeline(monkeypatch, tmp_path: Path):
    video_path = tmp_path / "split-me.avi"
    video_path.write_bytes(b"stub")
    captured: dict[str, object] = {}

    class FakeVideoSource:
        def __init__(self, path: Path, *, sample_effort: int = 1, levels: tuple[int, int] | None = None):
            assert path == video_path.resolve()
            assert sample_effort == 1
            assert levels is None

        @property
        def video_info(self) -> str:
            return "720x576, 50.00 fps, 10 frames, 0.2s"

        @property
        def fps(self) -> float:
            return 50.0

        @property
        def supports_time_range(self) -> bool:
            return True

        @property
        def frame_count(self) -> int:
            return 10

        @property
        def duration_seconds(self) -> float:
            return 0.2

        def frame_index_from_seconds(self, seconds: float) -> int:
            return int(seconds * 50)

        def set_scan_mode(self, mode: str) -> None:
            self.scan_mode = mode

        def close(self) -> None:
            return None

    def fake_run_decode_pipeline(source, input_path, *, options):
        captured.update(vars(options))
        return 0

    monkeypatch.setattr(cli, "VideoFileSource", FakeVideoSource)
    monkeypatch.setattr(cli, "_run_decode_pipeline", fake_run_decode_pipeline)
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(video_path), "--scan", "p", "--split-video"])

    assert cli.main() == 0
    assert captured["split"] is True


def test_main_passes_split_log_flag_to_decode_pipeline(monkeypatch, tmp_path: Path):
    video_path = tmp_path / "capture.avi"
    video_path.write_bytes(b"stub")
    captured: dict[str, object] = {}

    class FakeVideoSource:
        def __init__(
            self, path: Path, *, field_order: str = "tff", sample_effort: int = 1, levels: tuple[int, int] | None = None
        ):
            assert path == video_path.resolve()
            self.scan_mode = "i"

        @property
        def video_info(self) -> str:
            return "720x576, 25.00 fps, 10 frames, 0.4s"

        @property
        def supports_time_range(self) -> bool:
            return True

        def set_scan_mode(self, mode: str) -> None:
            self.scan_mode = mode

        def close(self) -> None:
            return None

    def fake_run_decode_pipeline(source, input_path, *, options):
        captured.update(vars(options))
        return 0

    monkeypatch.setattr(cli, "VideoFileSource", FakeVideoSource)
    monkeypatch.setattr(cli, "InterlacedVideoFileSource", FakeVideoSource)
    monkeypatch.setattr(cli, "_run_decode_pipeline", fake_run_decode_pipeline)
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(video_path)])

    assert cli.main() == 0
    assert captured["split_log"] is True


def test_main_passes_output_format_to_decode_pipeline(monkeypatch, tmp_path: Path):
    video_path = tmp_path / "capture.avi"
    video_path.write_bytes(b"stub")
    captured: dict[str, object] = {}

    class FakeVideoSource:
        def __init__(
            self, path: Path, *, field_order: str = "tff", sample_effort: int = 1, levels: tuple[int, int] | None = None
        ):
            assert path == video_path.resolve()
            self.scan_mode = "i"

        @property
        def video_info(self) -> str:
            return "720x576, 25.00 fps, 10 frames, 0.4s"

        @property
        def supports_time_range(self) -> bool:
            return True

        def set_scan_mode(self, mode: str) -> None:
            self.scan_mode = mode

        def close(self) -> None:
            return None

    def fake_run_decode_pipeline(source, input_path, *, options):
        captured.update(vars(options))
        return 0

    monkeypatch.setattr(cli, "VideoFileSource", FakeVideoSource)
    monkeypatch.setattr(cli, "InterlacedVideoFileSource", FakeVideoSource)
    monkeypatch.setattr(cli, "_run_decode_pipeline", fake_run_decode_pipeline)
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(video_path), "--output-format", "eadf:ext"])

    assert cli.main() == 0
    assert captured["output_format"] == "eadf:ext"


def test_main_rejects_removed_jobs_flag(monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    video_path = tmp_path / "capture.avi"
    video_path.write_bytes(b"stub")

    monkeypatch.setattr(sys, "argv", ["vbss.py", str(video_path), "--jobs", "1"])
    with pytest.raises(SystemExit) as excinfo:
        cli.main()

    assert excinfo.value.code == 2
    assert "unrecognized arguments: --jobs 1" in capsys.readouterr().err


def test_main_routes_positional_vbs_to_merge(monkeypatch, tmp_path: Path):
    dump = tmp_path / "capture.vbss"
    dump.write_text("{}", encoding="utf-8")
    captured: dict[str, object] = {}

    def fake_merge_vbs_to_adf(input_paths, *, options):
        captured["input_paths"] = input_paths
        captured.update(vars(options))
        return _MergeResult(
            output_path=tmp_path / "out.adf", correct_tracks=0, bad_tracks=0, correct_sectors=0, bad_sectors=0
        )

    monkeypatch.setattr(cli, "_merge_vbs_to_adf", fake_merge_vbs_to_adf)
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(dump)])

    assert cli.main() == 0
    assert captured["input_paths"] == (dump.resolve(),)
    assert captured["vbs_mode"] == "auto"


def test_main_routes_multiple_positional_vbs_to_merge_with_flag(monkeypatch, tmp_path: Path):
    dump1 = tmp_path / "take1.vbss"
    dump2 = tmp_path / "take2.vbss"
    dump1.write_text("{}", encoding="utf-8")
    dump2.write_text("{}", encoding="utf-8")
    captured: dict[str, object] = {}

    def fake_merge_vbs_to_adf(input_paths, *, options):
        captured["input_paths"] = input_paths
        captured.update(vars(options))
        return _MergeResult(
            output_path=tmp_path / "out.adf", correct_tracks=0, bad_tracks=0, correct_sectors=0, bad_sectors=0
        )

    monkeypatch.setattr(cli, "_merge_vbs_to_adf", fake_merge_vbs_to_adf)
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(dump1), str(dump2), "--merge", "--vbs", "2"])

    assert cli.main() == 0
    assert captured["input_paths"] == (dump1.resolve(), dump2.resolve())
    assert captured["vbs_mode"] == "sum"


def test_main_routes_vbs3_flag_to_sum_mode_for_vbss_merge(monkeypatch, tmp_path: Path):
    dump = tmp_path / "capture.vbss"
    dump.write_text("{}", encoding="utf-8")
    captured: dict[str, object] = {}

    def fake_merge_vbs_to_adf(input_paths, *, options):
        captured["input_paths"] = input_paths
        captured.update(vars(options))
        return _MergeResult(
            output_path=tmp_path / "out.adf", correct_tracks=0, bad_tracks=0, correct_sectors=0, bad_sectors=0
        )

    monkeypatch.setattr(cli, "_merge_vbs_to_adf", fake_merge_vbs_to_adf)
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(dump), "--vbs", "3"])

    assert cli.main() == 0
    assert captured["vbs_mode"] == "sum"


def test_main_passes_desperate_repair_flag_to_merge_vbs(monkeypatch, tmp_path: Path):
    dump = tmp_path / "capture.vbss"
    dump.write_text("{}", encoding="utf-8")
    captured: dict[str, object] = {}

    def fake_merge_vbs_to_adf(input_paths, *, options):
        captured["input_paths"] = input_paths
        captured.update(vars(options))
        return _MergeResult(
            output_path=tmp_path / "out.adf", correct_tracks=0, bad_tracks=0, correct_sectors=0, bad_sectors=0
        )

    monkeypatch.setattr(cli, "_merge_vbs_to_adf", fake_merge_vbs_to_adf)
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(dump), "--repair-blocks", "mix"])

    assert cli.main() == 0
    assert captured["desperate_repair"] is True
    assert captured["repair"] is True


def test_main_passes_repair_blocks_flag_to_merge_vbs(monkeypatch, tmp_path: Path):
    dump = tmp_path / "capture.vbss"
    dump.write_text("{}", encoding="utf-8")
    captured: dict[str, object] = {}

    def fake_merge_vbs_to_adf(input_paths, *, options):
        captured["input_paths"] = input_paths
        captured.update(vars(options))
        return _MergeResult(
            output_path=tmp_path / "out.adf", correct_tracks=0, bad_tracks=0, correct_sectors=0, bad_sectors=0
        )

    monkeypatch.setattr(cli, "_merge_vbs_to_adf", fake_merge_vbs_to_adf)
    monkeypatch.setattr(
        sys,
        "argv",
        ["vbss.py", str(dump), "--repair-blocks", "sync,column-mix,known"],
    )

    assert cli.main() == 0
    assert captured["repair_blocks"] == ("sync", "column-mix", "known")


def test_main_passes_id_flag_to_merge_vbs(monkeypatch, tmp_path: Path):
    dump = tmp_path / "capture.vbss"
    dump.write_text("{}", encoding="utf-8")
    captured: dict[str, object] = {}

    def fake_merge_vbs_to_adf(input_paths, *, options):
        captured["input_paths"] = input_paths
        captured.update(vars(options))
        return _MergeResult(
            output_path=tmp_path / "out.adf", correct_tracks=0, bad_tracks=0, correct_sectors=0, bad_sectors=0
        )

    monkeypatch.setattr(cli, "_merge_vbs_to_adf", fake_merge_vbs_to_adf)
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(dump), "--id"])

    assert cli.main() == 0
    assert captured["identify_disk"] is True


def test_main_passes_repair_budget_to_merge_vbs(monkeypatch, tmp_path: Path):
    dump = tmp_path / "capture.vbss"
    dump.write_text("{}", encoding="utf-8")
    captured: dict[str, object] = {}

    def fake_merge_vbs_to_adf(input_paths, *, options):
        captured["input_paths"] = input_paths
        captured.update(vars(options))
        return _MergeResult(
            output_path=tmp_path / "out.adf", correct_tracks=0, bad_tracks=0, correct_sectors=0, bad_sectors=0
        )

    monkeypatch.setattr(cli, "_merge_vbs_to_adf", fake_merge_vbs_to_adf)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "vbss.py",
            str(dump),
            "--repair-max-candidates-per-block",
            "4",
            "--repair-max-combinations",
            "1024",
            "--repair-max-passes",
            "6",
            "--verify-amiga-dos",
            "--dos-crc-repair-max-passes",
            "8",
        ],
    )

    assert cli.main() == 0
    assert captured["repair_budget"] == RepairBudget(
        max_candidates_per_block=4,
        max_combinations=1024,
        max_passes=6,
        dos_crc_max_passes=8,
    )


@pytest.mark.parametrize(
    ("option_args", "message"),
    (
        (
            ("--dos-crc-repair-max-passes", "8"),
            "--dos-crc-repair-max-passes requires --verify-amiga-dos",
        ),
        (
            ("--repair-blocks", "adf-w"),
            "--repair-blocks category adf-w requires --id",
        ),
    ),
)
def test_main_rejects_inactive_repair_options(
    monkeypatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    option_args: tuple[str, ...],
    message: str,
):
    dump = tmp_path / "capture.vbss"
    dump.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(dump), *option_args])

    with pytest.raises(SystemExit) as excinfo:
        cli.main()

    assert excinfo.value.code == 2
    assert message in capsys.readouterr().err


def test_main_forwards_phase2_flags_to_merge_vbs(monkeypatch, tmp_path: Path):
    dump = tmp_path / "capture.vbss"
    dump.write_text("{}", encoding="utf-8")
    captured: dict[str, object] = {}

    def fake_merge_vbs_to_adf(input_paths, *, options):
        captured["input_paths"] = input_paths
        captured.update(vars(options))
        return _MergeResult(
            output_path=tmp_path / "out.adf", correct_tracks=0, bad_tracks=0, correct_sectors=0, bad_sectors=0
        )

    monkeypatch.setattr(cli, "_merge_vbs_to_adf", fake_merge_vbs_to_adf)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "vbss.py",
            str(dump),
            "--verify-amiga-dos",
            "--repair-blocks",
            "mix",
            "--block-selection",
            "vbs",
            "--output-format",
            "eadf:ext",
            "--very-verbose",
            "--log-errors",
            "--brief",
            "--wall",
            "--id",
        ],
    )

    assert cli.main() == 0
    assert captured["verify_amiga_dos"] is True
    assert captured["repair"] is True
    assert captured["desperate_repair"] is True
    assert captured["block_selection"] == "vbs"
    assert captured["output_format"] == "eadf:ext"
    assert captured["verbose"] is True
    assert captured["very_verbose"] is True
    assert captured["log_errors"] is True
    assert captured["brief"] is True
    assert captured["show_wall_time"] is True
    assert captured["identify_disk"] is True


def test_main_enables_repair_for_merge_vbs_without_desperate_repair(monkeypatch, tmp_path: Path):
    dump = tmp_path / "capture.vbss"
    dump.write_text("{}", encoding="utf-8")
    captured: dict[str, object] = {}

    def fake_merge_vbs_to_adf(input_paths, *, options):
        captured["input_paths"] = input_paths
        captured.update(vars(options))
        return _MergeResult(
            output_path=tmp_path / "out.adf", correct_tracks=0, bad_tracks=0, correct_sectors=0, bad_sectors=0
        )

    monkeypatch.setattr(cli, "_merge_vbs_to_adf", fake_merge_vbs_to_adf)
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(dump)])

    assert cli.main() == 0
    assert captured["desperate_repair"] is False
    assert captured["repair"] is True


def test_main_passes_log_errors_flag_to_decode_pipeline(monkeypatch, tmp_path: Path):
    video_path = tmp_path / "log-errors.avi"
    video_path.write_bytes(b"stub")
    captured: dict[str, object] = {}

    class FakeVideoSource:
        def __init__(
            self, path: Path, *, field_order: str = "tff", sample_effort: int = 1, levels: tuple[int, int] | None = None
        ):
            assert path == video_path.resolve()
            assert field_order == "tff"
            assert sample_effort == 1
            assert levels is None
            self.scan_mode = "i"

        @property
        def video_info(self) -> str:
            return "720x576, 25.00 fps, 10 frames, 0.4s"

        @property
        def supports_time_range(self) -> bool:
            return True

        @property
        def frame_count(self) -> int:
            return 10

        @property
        def duration_seconds(self) -> float:
            return 0.4

        def frame_index_from_seconds(self, seconds: float) -> int:
            return int(seconds * 25)

        def set_scan_mode(self, mode: str) -> None:
            self.scan_mode = mode

        def close(self) -> None:
            return None

    def fake_run_decode_pipeline(source, input_path, *, options):
        captured.update(vars(options))
        return 0

    monkeypatch.setattr(cli, "InterlacedVideoFileSource", FakeVideoSource)
    monkeypatch.setattr(cli, "_run_decode_pipeline", fake_run_decode_pipeline)
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(video_path), "--log-errors"])

    assert cli.main() == 0
    assert captured["log_errors"] is True


def test_main_passes_log_errors_flag_to_merge_vbs(monkeypatch, tmp_path: Path):
    dump = tmp_path / "capture.vbss"
    dump.write_text("{}", encoding="utf-8")
    captured: dict[str, object] = {}

    def fake_merge_vbs_to_adf(input_paths, *, options):
        captured["input_paths"] = input_paths
        captured.update(vars(options))
        return _MergeResult(
            output_path=tmp_path / "out.adf", correct_tracks=0, bad_tracks=0, correct_sectors=0, bad_sectors=0
        )

    monkeypatch.setattr(cli, "_merge_vbs_to_adf", fake_merge_vbs_to_adf)
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(dump), "--log-errors"])

    assert cli.main() == 0
    assert captured["log_errors"] is True


def test_main_passes_dry_run_flag_to_decode_pipeline_and_skips_log_file(monkeypatch, tmp_path: Path):
    video_path = tmp_path / "dry-run.avi"
    video_path.write_bytes(b"stub")
    captured: dict[str, object] = {}

    class FakeVideoSource:
        def __init__(self, path: Path, *, sample_effort: int = 1, levels: tuple[int, int] | None = None):
            assert path == video_path.resolve()
            assert sample_effort == 1
            assert levels is None

        @property
        def video_info(self) -> str:
            return "720x576, 25.00 fps, 10 frames, 0.4s"

        @property
        def supports_time_range(self) -> bool:
            return True

        @property
        def frame_count(self) -> int:
            return 10

        @property
        def duration_seconds(self) -> float:
            return 0.4

        def frame_index_from_seconds(self, seconds: float) -> int:
            return int(seconds * 25)

        def set_scan_mode(self, mode: str) -> None:
            self.scan_mode = mode

        def close(self) -> None:
            return None

    def fake_run_decode_pipeline(source, input_path, *, options):
        captured.update(vars(options))
        return 0

    monkeypatch.setattr(cli, "VideoFileSource", FakeVideoSource)
    monkeypatch.setattr(cli, "_run_decode_pipeline", fake_run_decode_pipeline)
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(video_path), "--scan", "p", "--dry-run"])

    assert cli.main() == 0
    assert captured["dry_run"] is True
    assert not (tmp_path / "dry-run").exists()


@pytest.mark.parametrize("result_code", [0, 1])
def test_main_writes_log_for_non_interactive_output(monkeypatch, tmp_path: Path, result_code):
    video_path = tmp_path / "captured.avi"
    video_path.write_bytes(b"stub")
    captured: dict[str, object] = {}

    class FakeVideoSource:
        def __init__(self, path: Path, *, sample_effort: int = 1, levels: tuple[int, int] | None = None):
            assert path == video_path.resolve()
            assert sample_effort == 1
            assert levels is None

        @property
        def video_info(self) -> str:
            return "720x576, 25.00 fps, 10 frames, 0.4s"

        @property
        def supports_time_range(self) -> bool:
            return True

        @property
        def frame_count(self) -> int:
            return 10

        @property
        def duration_seconds(self) -> float:
            return 0.4

        def frame_index_from_seconds(self, seconds: float) -> int:
            return int(seconds * 25)

        def set_scan_mode(self, mode: str) -> None:
            self.scan_mode = mode

        def close(self) -> None:
            return None

    class FakeStream:
        def __init__(self) -> None:
            self.buffer: list[str] = []

        def write(self, data: str) -> int:
            self.buffer.append(data)
            return len(data)

        def flush(self) -> None:
            return None

        def isatty(self) -> bool:
            return False

    def fake_run_decode_pipeline(source, input_path, *, options):
        captured.update(vars(options))
        print("pipeline failed" if result_code else "pipeline completed")
        return result_code

    monkeypatch.setattr(cli, "VideoFileSource", FakeVideoSource)
    monkeypatch.setattr(cli, "_run_decode_pipeline", fake_run_decode_pipeline)
    monkeypatch.setattr(sys, "stdout", FakeStream())
    monkeypatch.setattr(sys, "stderr", FakeStream())
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(video_path), "--scan", "p"])

    assert cli.main() == result_code
    assert captured["dry_run"] is False
    log_path = tmp_path / "captured" / "logs" / "000 - captured.log"
    assert ("pipeline failed" if result_code else "pipeline completed") in log_path.read_text(encoding="utf-8")


def test_main_creates_output_dir_before_interactive_log(monkeypatch, tmp_path: Path):
    video_path = tmp_path / "captured.avi"
    video_path.write_bytes(b"stub")
    captured: dict[str, object] = {}

    class FakeVideoSource:
        def __init__(self, path: Path, *, sample_effort: int = 1, levels: tuple[int, int] | None = None):
            assert path == video_path.resolve()

        @property
        def video_info(self) -> str:
            return "720x576, 25.00 fps, 10 frames, 0.4s"

        def set_scan_mode(self, mode: str) -> None:
            self.scan_mode = mode

        def close(self) -> None:
            return None

    class FakeStream:
        def __init__(self) -> None:
            self.buffer: list[str] = []

        def write(self, data: str) -> int:
            self.buffer.append(data)
            return len(data)

        def flush(self) -> None:
            return None

        def isatty(self) -> bool:
            return True

    def fake_run_decode_pipeline(source, input_path, *, options):
        captured.update(vars(options))
        return 0

    monkeypatch.setattr(cli, "VideoFileSource", FakeVideoSource)
    monkeypatch.setattr(cli, "_run_decode_pipeline", fake_run_decode_pipeline)
    monkeypatch.setattr(sys, "stdout", FakeStream())
    monkeypatch.setattr(sys, "stderr", FakeStream())
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(video_path), "--scan", "p"])

    assert cli.main() == 0
    assert captured["output_root"] == tmp_path / "captured"
    assert (tmp_path / "captured" / "logs" / "000 - captured.log").is_file()


def test_main_uses_plain_output_dir_before_interactive_log(monkeypatch, tmp_path: Path):
    video_path = tmp_path / "captured.avi"
    video_path.write_bytes(b"stub")
    captured: dict[str, object] = {}

    class FakeVideoSource:
        def __init__(self, path: Path, *, sample_effort: int = 1, levels: tuple[int, int] | None = None):
            assert path == video_path.resolve()

        @property
        def video_info(self) -> str:
            return "720x576, 25.00 fps, 10 frames, 0.4s"

        def set_scan_mode(self, mode: str) -> None:
            self.scan_mode = mode

        def close(self) -> None:
            return None

    class FakeStream:
        def __init__(self) -> None:
            self.buffer: list[str] = []

        def write(self, data: str) -> int:
            self.buffer.append(data)
            return len(data)

        def flush(self) -> None:
            return None

        def isatty(self) -> bool:
            return True

    def fake_run_decode_pipeline(source, input_path, *, options):
        captured.update(vars(options))
        return 0

    monkeypatch.setattr(cli, "VideoFileSource", FakeVideoSource)
    monkeypatch.setattr(cli, "_run_decode_pipeline", fake_run_decode_pipeline)
    monkeypatch.setattr(sys, "stdout", FakeStream())
    monkeypatch.setattr(sys, "stderr", FakeStream())
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(video_path), "--scan", "p"])

    assert cli.main() == 0
    assert captured["output_root"] == tmp_path / "captured"
    assert (tmp_path / "captured" / "logs" / "000 - captured.log").is_file()


def test_run_video_decode_input_appends_summary_tag_dir(monkeypatch, tmp_path: Path):
    video_path = tmp_path / "capture.avi"
    video_path.write_bytes(b"stub")

    parser = cli._build_arg_parser()
    args = parser.parse_args([str(video_path)])
    args.video_path = [str(video_path)]

    class FakeStream:
        def write(self, _data: str) -> int:
            return 0

        def flush(self) -> None:
            return None

        def isatty(self) -> bool:
            return True

    class FakePreparedVideo:
        scan_start = 0
        scan_stop = None
        scan_windows = None
        restore_backup_numbers = None
        restore_baseline = None
        vbs_mode = "auto"
        detect_vbs3_marker = False
        invocation_options = {}

        class Source:
            def close(self) -> None:
                return None

        source = Source()

    def fake_prepare_video_decode_context(*_args, **_kwargs):
        return FakePreparedVideo()

    def fake_run_decode_pipeline(_source, _input_path, *, options):
        options.output_root.mkdir(parents=True, exist_ok=True)
        options.on_summary_tags(("87.57%", "t=17", "ok=6", "bs=133", "time=18s"))
        return 0

    monkeypatch.setattr(cli, "_prepare_video_decode_context", fake_prepare_video_decode_context)
    monkeypatch.setattr(cli, "_run_decode_pipeline", fake_run_decode_pipeline)
    monkeypatch.setattr(sys, "stdout", FakeStream())
    monkeypatch.setattr(sys, "stderr", FakeStream())

    rc = video_runner._run_video_decode_input(
        args,
        input_path=video_path,
        gui_vbss_path=None,
        deps=cli._video_decode_runner_deps(args, parser),
    )

    assert rc == 0
    assert not (tmp_path / "capture").exists()
    assert (tmp_path / "capture [87.57%,t=17,ok=6,bs=133,time=18s]").is_dir()


def test_retag_video_output_root_retries_at_exit_when_directory_is_busy(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    output_root = tmp_path / "capture"
    output_root.mkdir()

    callbacks: list[tuple[object, tuple[object, ...]]] = []
    rename_attempts = 0
    original_rename = Path.rename

    def fake_register(callback, *callback_args):
        callbacks.append((callback, callback_args))

    def fake_rename(source_path: Path, target_path: Path) -> None:
        nonlocal rename_attempts
        rename_attempts += 1
        if rename_attempts == 1:
            raise PermissionError("busy")
        original_rename(source_path, target_path)

    monkeypatch.setattr(cli.atexit, "register", fake_register)
    monkeypatch.setattr(cli, "_rename_output_root_path", fake_rename)

    args = SimpleNamespace(tag_dir=True, output_dir=None, dry_run=False)

    returned_root = cli._retag_video_output_root(args, output_root, ("87.57%", "t=17", "ok=6", "bs=133"))

    assert returned_root == output_root
    assert callbacks
    callback, callback_args = callbacks[0]
    marker_path = output_root / "capture [87.57%,t=17,ok=6,bs=133].dir"
    assert marker_path.is_file()
    callback(*callback_args)

    assert rename_attempts == 2
    assert not output_root.exists()
    assert (tmp_path / "capture [87.57%,t=17,ok=6,bs=133]").is_dir()
    assert not (tmp_path / "capture [87.57%,t=17,ok=6,bs=133]" / marker_path.name).exists()
    out = capsys.readouterr().out
    assert "retry final tag rename at process exit" in out


def test_retag_video_output_root_writes_marker_when_rename_fails(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    output_root = tmp_path / "capture"
    output_root.mkdir()

    def fake_rename(_source_path: Path, _target_path: Path) -> None:
        raise OSError("busy")

    monkeypatch.setattr(cli, "_rename_output_root_path", fake_rename)

    args = SimpleNamespace(tag_dir=True, output_dir=None, dry_run=False)

    returned_root = cli._retag_video_output_root(args, output_root, ("87.57%", "t=17", "ok=6", "bs=133"))

    assert returned_root == output_root
    assert (output_root / "capture [87.57%,t=17,ok=6,bs=133].dir").is_file()
    assert "Rename target marker:" in capsys.readouterr().out


def test_main_rejects_non_video_extension(monkeypatch, tmp_path: Path):
    image_path = tmp_path / "frame.png"
    image_path.write_bytes(b"stub")

    monkeypatch.setattr(sys, "argv", ["vbss.py", str(image_path), "--split-video"])

    with pytest.raises(SystemExit) as excinfo:
        cli.main()

    assert excinfo.value.code == 2


def test_main_reports_missing_video_file_without_stacktrace(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    missing_path = tmp_path / "missing.avi"

    monkeypatch.setattr(sys, "argv", ["vbss.py", str(missing_path)])

    assert cli.main() == 1

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Traceback" not in captured.err
    assert "Error: input video file does not exist:" in captured.err
    assert str(missing_path.resolve()) in captured.err


def test_main_passes_output_dir_to_video_decode_pipeline(monkeypatch, tmp_path: Path):
    video_path = tmp_path / "capture.avi"
    video_path.write_bytes(b"stub")
    output_dir = (tmp_path / "custom-output").resolve()
    captured: dict[str, object] = {}

    class FakeVideoSource:
        def __init__(self, path: Path, *, sample_effort: int = 1, levels: tuple[int, int] | None = None):
            assert path == video_path.resolve()
            assert sample_effort == 1
            assert levels is None

        @property
        def video_info(self) -> str:
            return "720x576, 25.00 fps, 10 frames, 0.4s"

        @property
        def supports_time_range(self) -> bool:
            return True

        @property
        def frame_count(self) -> int:
            return 10

        @property
        def duration_seconds(self) -> float:
            return 0.4

        def frame_index_from_seconds(self, seconds: float) -> int:
            return int(seconds * 25)

        def set_scan_mode(self, mode: str) -> None:
            self.scan_mode = mode

        def close(self) -> None:
            return None

    def fake_run_decode_pipeline(source, input_path, *, options):
        captured.update(vars(options))
        return 0

    monkeypatch.setattr(cli, "VideoFileSource", FakeVideoSource)
    monkeypatch.setattr(cli, "_run_decode_pipeline", fake_run_decode_pipeline)
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(video_path), "--scan", "p", "--output-dir", str(output_dir)])

    assert cli.main() == 0
    assert captured["output_root"] == output_dir


def _write_inspect_dump(video_path: Path, dump_path: Path) -> None:
    dump_path.parent.mkdir(parents=True, exist_ok=True)
    _vbs_dump_module.write_vbs_dump(
        dump_path,
        VbsDiskDump(
            label="Disk",
            source_path=str(video_path),
            first_data_frame=0,
            detected_vbs_version="1",
            invocation=None,
            tracks=(),
        ),
    )


@pytest.mark.parametrize("inspect_first", (False, True))
def test_main_inspect_without_dump_uses_only_output_dir_dump(monkeypatch, tmp_path: Path, inspect_first: bool):
    video_path = tmp_path / "Game (1993)[cr].avi"
    video_path.write_bytes(b"stub")
    dump_path = tmp_path / "Game (1993)[cr][97.38%,t=1,ok=0,bs=46,time=24s]" / "vbss" / "001 - Game.vbss"
    _write_inspect_dump(video_path, dump_path)
    # Output directory of a sibling video whose stem extends this one must not count as ambiguity.
    (tmp_path / "Game (1993)[cr][a].avi").write_bytes(b"stub")
    _write_inspect_dump(video_path, tmp_path / "Game (1993)[cr][a]" / "vbss" / "001 - Other.vbss")
    captured: dict[str, object] = {}

    def fake_run_video_decode_input(args, parser, *, input_path, gui_vbss_path, **kwargs):
        captured["input_path"] = input_path
        captured["gui_vbss_path"] = gui_vbss_path
        return 0

    monkeypatch.setattr(cli, "_run_video_decode_input", fake_run_video_decode_input)
    argv = ["--inspect", str(video_path)] if inspect_first else [str(video_path), "--inspect"]
    monkeypatch.setattr(sys, "argv", ["vbss.py", *argv])

    assert cli.main() == 0
    assert captured["input_path"] == video_path.resolve()
    assert captured["gui_vbss_path"] == dump_path.resolve()


def test_main_inspect_without_dump_rejects_ambiguous_output_dirs(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    video_path = tmp_path / "capture.avi"
    video_path.write_bytes(b"stub")
    _write_inspect_dump(video_path, tmp_path / "capture [99.00%,t=1,ok=0,bs=1,5s]" / "vbss" / "001 - A.vbss")
    _write_inspect_dump(video_path, tmp_path / "capture (1)" / "vbss" / "001 - A.vbss")
    monkeypatch.setattr(
        cli, "_run_video_decode_input", lambda *args, **kwargs: pytest.fail("inspector should not start")
    )
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(video_path), "--inspect"])

    assert cli.main() == 1
    assert "--inspect found 2 output directories for capture.avi" in capsys.readouterr().err


def test_main_inspect_without_dump_rejects_multiple_backups(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    video_path = tmp_path / "capture.avi"
    video_path.write_bytes(b"stub")
    _write_inspect_dump(video_path, tmp_path / "capture" / "vbss" / "001 - A.vbss")
    _write_inspect_dump(video_path, tmp_path / "capture" / "vbss" / "002 - B.vbss")
    monkeypatch.setattr(sys, "argv", ["vbss.py", str(video_path), "--inspect"])

    assert cli.main() == 1
    assert "--inspect found 2 backups in" in capsys.readouterr().err
