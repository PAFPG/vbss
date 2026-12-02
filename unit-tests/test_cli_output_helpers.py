from __future__ import annotations

import sys
from io import StringIO
from pathlib import Path

import pytest

from vbsdecode import _cli_output_helpers as output_helpers
from vbsdecode import _cli_presentation as presentation
from vbsdecode import _output_paths as output_paths
from vbsdecode._ambiguity_outputs import _problem_sector_suffix_tag
from vbsdecode.file_restore import FileBackupResumeSignal


@pytest.mark.parametrize(
    "bad,unused,expected",
    [
        ((1666, 1685), (1666, 1685), "[bu 1666,1685]"),
        ((1, 5, 8, 1450, 1451, 1452), (1450, 1451, 1452), "[b 1,5,8][bu 1450-1452]"),
        ((1228, 1231), (), "[b 1228,1231]"),
    ],
)
def test_bad_unused_suffix(bad, unused, expected):
    assert (
        _problem_sector_suffix_tag(
            all_bad_sectors=tuple(divmod(sector, 11) for sector in bad),
            bad_unused_sectors=tuple(divmod(sector, 11) for sector in unused),
            missing_track_nrs=(),
            interrupted=False,
            compact_suffix=True,
        )
        == expected
    )


@pytest.mark.parametrize("tag", ["[bu 1666,1685]", "[b 1,5,8][bu 1450-1452]"])
def test_adfid_preserves_bad_unused_tags(tag):
    from vbsdecode.cli_adf_ident import _existing_bad_sector_tag, _final_output_label

    label = f"Disk {tag}"
    assert _existing_bad_sector_tag(label) == tag
    assert _final_output_label(label, ((0, 1),), preserved_bad_tag=tag) == label


def test_tee_writer_logs_progress_once_without_changing_console_output() -> None:
    stream = StringIO()
    log_file = StringIO()
    writer = output_helpers._TeeWriter(stream, log_file)
    messages = []
    labels = (
        "Assembling and repairing tracks",
        "Repairing track sectors",
        "Scanning checksum-valid alternatives",
    )
    for label in labels:
        for bar in ("-------------------- 0%", "\u2588\u2591 50%", "#################### 100%"):
            messages.append(f"\r\x1b[32m{label}: {bar}\x1b[0m   ")
        messages.append("\r" + " " * 80 + "\r")
    messages.append("\x1b[32mFinished\x1b[0m\n")

    for message in messages:
        assert writer.write(message) == len(message)
        writer.flush()

    assert stream.getvalue() == "".join(messages)
    assert log_file.getvalue() == "".join(f"{label}...\n" for label in labels) + "Finished\n"


def test_tee_writer_preserves_output_when_console_write_fails() -> None:
    class BrokenStream:
        def write(self, data: str) -> int:
            raise UnicodeEncodeError("cp1250", data, 0, 1, "unsupported")

    log_file = StringIO()
    writer = output_helpers._TeeWriter(BrokenStream(), log_file)

    with pytest.raises(UnicodeEncodeError):
        writer.write("✅ result")
    assert log_file.getvalue() == "✅ result"


def test_tee_writer_logs_repeated_operation_after_clear() -> None:
    log_file = StringIO()
    writer = output_helpers._TeeWriter(StringIO(), log_file)

    for _ in range(2):
        writer.write("\rRepairing track sectors: ##-- 50%")
        writer.write("\rRepairing track sectors: #### 100%")
        writer.write("\r" + " " * 50 + "\r")

    assert log_file.getvalue() == "Repairing track sectors...\n" * 2


def test_log_invocation_header_uses_cli_presentation_and_command(monkeypatch) -> None:
    log_file = StringIO()
    monkeypatch.setattr(sys, "argv", ("vbss.py", "--help"))

    output_helpers._log_invocation_header(log_file)

    assert log_file.getvalue() == f"{presentation._PROGRAM_VERSION}\nCommand: vbss.py --help\n\n"


def test_unique_output_path_with_companion_suffixes_avoids_existing_log(tmp_path: Path):
    output_path = tmp_path / "001 - Disk_One.vbss"
    output_path.with_suffix(".log").write_text("existing", encoding="utf-8")

    unique_path = output_helpers._unique_output_path_with_companion_suffixes(
        output_path,
        (".log",),
        output_stem=output_paths._output_stem,
        output_suffix=output_paths._output_suffix,
    )

    assert unique_path == tmp_path / "001 - Disk_One (1).vbss"


def test_auto_merged_vbs_output_path_uses_adf_subdir_and_preserves_numeric_prefix(monkeypatch, tmp_path: Path):
    merge_cwd = tmp_path / "merge-cwd"
    merge_cwd.mkdir()
    monkeypatch.chdir(merge_cwd)

    first_input_dir = tmp_path / "src-a"
    second_input_dir = tmp_path / "src-b"
    first_input_dir.mkdir()
    second_input_dir.mkdir()
    output_path = output_paths._auto_merged_vbs_output_path(
        (
            first_input_dir / "011 - Disk One.vbss",
            second_input_dir / "011 - Game One.vbss",
        ),
        "Zoo",
    )

    assert output_path == first_input_dir / "adf" / "011 - Zoo.adf"


def test_auto_merged_vbs_output_path_uses_explicit_output_root(tmp_path: Path):
    output_root = tmp_path / "take-merged"

    output_path = output_paths._auto_merged_vbs_output_path(
        (tmp_path / "src-a" / "011 - Disk One.vbss",),
        "Zoo",
        output_root=output_root,
    )

    assert output_path == output_root / "011 - Zoo.adf"


def test_tee_writer_logs_progress_with_counter_suffix_once() -> None:
    log_file = StringIO()
    writer = output_helpers._TeeWriter(StringIO(), log_file)

    for done in (3, 6, 9):
        writer.write(f"\rCollecting blocks: ##-- {done}% ({done}/1013) (attempt #1/9)")
    writer.write("\r  Chunk decoding attempt #1 was not successful, retrying...\n")
    writer.write("\rCorrecting Reed-Solomon: #### 100% (attempt #2/9)")

    assert log_file.getvalue() == (
        "Collecting blocks...\n"
        "  Chunk decoding attempt #1 was not successful, retrying...\n"
        "Correcting Reed-Solomon...\n"
    )


def test_tee_writer_logs_frame_prefixed_scan_progress_once() -> None:
    log_file = StringIO()
    writer = output_helpers._TeeWriter(StringIO(), log_file)

    for frame in range(3):
        writer.write(f"\r[{frame}A, 00:00.{frame * 40:03d}s] Analyzing frames: ##-- {frame}%")
    writer.write("\r" + " " * 40 + "\r")
    writer.write("[3A, 00:00.120s] Backup header found (Floppy Backup): Demo\n")
    writer.write("\r[4A, 00:00.160s] Analyzing frames: ##-- 4%")

    assert log_file.getvalue() == (
        "[0A, 00:00.000s] Analyzing frames...\n"
        "[3A, 00:00.120s] Backup header found (Floppy Backup): Demo\n"
        "[4A, 00:00.160s] Analyzing frames...\n"
    )


def test_capture_split_backup_output_propagates_frozen_dataclass_exceptions() -> None:
    signal = FileBackupResumeSignal(label="Demo", resume_frame=10, last_frame=9, reason="no tree")
    original_stdout = sys.stdout

    with pytest.raises(FileBackupResumeSignal) as raised, output_helpers._capture_split_backup_output(True) as buffer:
        print("captured")
        raise signal

    assert raised.value is signal
    assert sys.stdout is original_stdout
    assert buffer is not None
    assert buffer.getvalue() == "captured\n"
