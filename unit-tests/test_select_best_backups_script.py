from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest


def load_script():
    name = "select_best_backups_script"
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).resolve().parents[1] / "scripts" / "select-best-backups.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


script = load_script()


def test_expand_patterns_literal_brackets_order_and_duplicates(tmp_path):
    parent = tmp_path / "VBS[franc]"
    parent.mkdir()
    first = parent / "tape 1 [95%]"
    second = parent / "tape 2 [99%]"
    first.mkdir()
    second.mkdir()
    (parent / "tape 3.txt").write_text("not a directory")
    assert script.expand_directories([second, parent / "tape ?*"]) == [second, first]
    assert script.expand_directories([first]) == [first]
    with pytest.raises(ValueError, match="No directories match"):
        script.expand_directories([parent / "missing*"])


def test_cli_wildcard_copies_and_logs_inputs(tmp_path):
    source = tmp_path / "capture[zee]"
    write_backup(source, "001 - Disk[TOSEC].adf")
    out = tmp_path / "out"
    assert script.main([str(tmp_path / "capture*"), "--out", str(out)]) == 0
    assert (out / "001 - Disk[TOSEC].adf").exists()
    assert f"INPUT {source}" in (out / "selection.log").read_text(encoding="utf-8")


def entry(name, *, source="unknown", score=None, bad=0, md5=None):
    return script.Entry(Path(name), md5 or name, source, score, bad, None, frozenset())


def write_backup(directory, name, *, bad=0, seed=1, log_md5=None):
    directory.mkdir(exist_ok=True)
    data = bytes([seed, seed + 1]) * 256
    path = directory / name
    path.write_bytes(data)
    logs = directory / "logs"
    logs.mkdir(exist_ok=True)
    md5 = log_md5 or hashlib.md5(data).hexdigest()
    (logs / f"{path.stem}.log").write_text(
        f"  MFM Sectors CRC: 1700 correct, 60 bad\n"
        f"  Disk Sectors: 1700 (96%) correct, {bad} (4%) bad\n"
        f"  AmigaDOS Sectors CRC: 1600 correct, 160 bad\n"
        f"  ADF fingerprint: CRC32 12345678, MD5 {md5}\n",
        encoding="utf-8",
    )
    return path


def test_strict_quality_order():
    tosec = entry("tosec", source="TOSEC", bad=50)
    adfw = entry("adfw", source="ADF-W", score=99.4, bad=10)
    weaker = entry("weaker", source="ADF-W", score=99.3, bad=0)
    unknown = entry("unknown", bad=0)
    assert tosec.quality > adfw.quality > weaker.quality > unknown.quality
    assert replace(adfw, bad=9).quality > adfw.quality > replace(adfw, bad=None).quality


def test_log_uses_disk_sectors_and_requires_matching_md5(tmp_path):
    write_backup(tmp_path, "001 - Disk[ADF-W 99.4%].adf", bad=129)
    write_backup(tmp_path, "002 - Other.adf", seed=3, log_md5="0" * 32)
    messages = []
    entries = script.read_directory(tmp_path, messages)
    assert entries[0].bad == 129
    assert entries[0].score == 99.4
    assert entries[1].bad is None
    assert any("UNKNOWN" in message for message in messages)


def test_shift_and_renamed_neighbor():
    groups = [[entry(f"left/{number:03d} - {label}.adf")] for number, label in enumerate(("First", "Old", "Last"), 1)]
    entries = [
        entry(f"right/{number:03d} - {label}.adf") for number, label in enumerate(("Extra", "First", "New", "Last"), 7)
    ]
    messages = []
    merged = script.merge_groups(groups, entries, messages)
    assert [len(group) for group in merged] == [1, 2, 2, 2]
    assert merged[2][0].name_key == "old"
    assert merged[2][1].name_key == "new"
    assert any("NEIGHBORS" in message for message in messages)


@pytest.mark.parametrize(
    "summary,expected",
    [
        ("1760 (100%) correct", 0),
        ("484 (27%) correct, 11 (0%) bad, 1265 (71%) missing", 1276),
        ("484 (27%) correct, 1276 (71%) missing", 1276),
    ],
)
def test_log_complete_and_missing_sectors(tmp_path, summary, expected):
    path = write_backup(tmp_path, "001 - Disk[ADF-W].adf")
    log = tmp_path / "logs" / f"{path.stem}.log"
    log.write_text(
        f"Disk Sectors: {summary}\nADF fingerprint: MD5 {hashlib.md5(path.read_bytes()).hexdigest()}\n",
        encoding="utf-8",
    )
    parsed = script.read_directory(tmp_path, [])[0]
    assert parsed.bad == expected
    assert parsed.source == "ADF-W"
    assert parsed.score == 100.0
    assert parsed.quality > entry("partial", source="ADF-W", score=99.9, bad=0).quality


def test_index_alone_does_not_match():
    merged = script.merge_groups([[entry("left/001 - First.adf")]], [entry("right/001 - Other.adf")], [])
    assert len(merged) == 2


def test_repeated_disks_keep_occurrences():
    groups = [[entry(f"left/{number:03d} - Same.adf")] for number in range(1, 4)]
    entries = [entry(f"right/{number:03d} - Same.adf") for number in range(1, 4)]
    merged = script.merge_groups(groups, entries, [])
    assert len(merged) == 3
    assert all(len(group) == 2 for group in merged)


def test_content_matches_different_names_but_not_blank_images():
    left = replace(entry("First.adf"), sectors=frozenset((number, number * 7) for number in range(30)))
    right = replace(entry("Other.adf"), sectors=left.sectors)
    assert script.evidence(left, right) == 80
    assert script.evidence(entry("unknown.adf", md5="same"), entry("ndos.adf", md5="same")) == 0


@pytest.mark.parametrize("same_score,same_bad", [(True, False), (False, True), (True, True)])
def test_md5_difference_reported_for_either_tie(tmp_path, same_score, same_bad):
    left = entry("left/001 - Disk.adf", source="ADF-W", score=99.4, bad=1)
    right = entry("right/001 - Disk.adf", source="ADF-W", score=99.4 if same_score else 98, bad=1 if same_bad else 2)
    messages = []
    script.write_selection([[left, right]], tmp_path / "out", messages, dry_run=True)
    assert any("MD5 DIFFERENCE" in message for message in messages)


def test_cli_copies_winner_and_records_all_candidates(tmp_path):
    left, right, out = (tmp_path / name for name in ("left[1]", "right[2]", "out"))
    write_backup(left, "001 - Disk[ADF-W 99.4%].adf", bad=2, seed=1)
    winner = write_backup(right, "004 - Disk[TOSEC].adf", bad=3, seed=2)
    assert script.main([str(left), str(right), "--out", str(out)]) == 0
    assert (out / "001 - Disk[TOSEC].adf").read_bytes() == winner.read_bytes()
    report = json.loads((out / "selection.json").read_text(encoding="utf-8"))
    assert len(report[0]["candidates"]) == 2
    assert report[0]["selected"]["bad_sectors"] == 3
    with pytest.raises(SystemExit):
        script.main([str(left), "--out", str(out)])


def test_dry_run_does_not_create_output_and_tie_prefers_first_directory(tmp_path):
    left, right, out = (tmp_path / name for name in ("left", "right", "out"))
    write_backup(left, "001 - Disk[ADF-W 99.4%].adf", seed=1)
    write_backup(right, "001 - Disk[ADF-W 99.4%].adf", seed=2)
    assert script.main([str(left), str(right), "--out", str(out), "--dry-run"]) == 0
    assert not out.exists()
    assert script.main([str(left), str(right), "--out", str(out)]) == 0
    report = json.loads((out / "selection.json").read_text(encoding="utf-8"))
    assert Path(report[0]["selected"]["path"]).parent == left
