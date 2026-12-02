from __future__ import annotations

import json
import queue
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from vbsdecode import cli
from vbsdecode._restore_runs import RestoreRun, comparison, matches_filter, progress_text
from vbsdecode.restore_browser import RestoreCatalog, attention_status, needs_attention, settings_argv


def _entry(number=1, *, bad=4):
    return {
        "backup_number": number,
        "backup_name": f"Disk {number}",
        "decoded": True,
        "bad_sectors": bad,
        "missing_sectors": 0,
        "unconfirmed_sectors": 0,
        "bad_unused_sectors": 0,
        "missing_unused_sectors": 0,
        "start": {"frame": 100},
        "end": {"frame": 200},
    }


@pytest.fixture
def catalog(tmp_path):
    parser = cli._build_arg_parser()
    video = tmp_path / "source.avi"
    video.touch()
    directory = tmp_path / "restores"
    directory.mkdir()
    (directory / "vbss").mkdir()
    (directory / "vbss" / "001 - Disk 1.vbss").touch()
    options = vars(parser.parse_args([str(video), "--id", "--sample-effort", "3"]))
    payload = {
        "kind": "video",
        "backups": [_entry(), _entry(2, bad=0)],
        "invocation": {"options": options, "working_directory": str(tmp_path)},
    }
    (directory / "index.json").write_text(json.dumps(payload, default=str), encoding="utf-8")
    return RestoreCatalog(directory, parser)


def test_settings_preserve_defaults_and_limit_vbss_options():
    parser = cli._build_arg_parser()
    options = vars(
        parser.parse_args(
            [
                "source.avi",
                "--id",
                "--id-threshold",
                "92",
                "--repair-blocks",
                "known,sync",
                "--scan",
                "i",
                "--restore-backup",
                "4",
                "--output-dir",
                "other",
            ]
        )
    )
    video = settings_argv(parser, options, "video")
    parsed = parser.parse_args(video)
    assert parsed.id_threshold == 0.92
    assert parsed.repair_blocks == ("known", "sync")
    assert parsed.scan == "i"
    assert parsed.restore_backup is None
    assert parsed.output_dir is None
    vbss = settings_argv(parser, options, "vbss")
    assert "--scan" not in vbss
    assert "--sample-effort" not in vbss
    assert parser.parse_args(vbss).id is True


@pytest.mark.parametrize(
    "entry,expected",
    [
        (_entry(bad=0), False),
        (_entry(), True),
        ({}, True),
        ({**_entry(bad=0), "missing_sectors": 1}, True),
        ({**_entry(bad=0), "unconfirmed_sectors": 1}, True),
        ({**_entry(bad=0), "interrupted": True}, True),
        ({"decoded": True, "file_backup": {"files": 2, "recovered_files": 1}}, True),
    ],
)
def test_attention_filter(entry, expected):
    assert needs_attention(entry) is expected


def test_unknown_identification_and_perfect_score_are_not_recovery_errors():
    entry = {**_entry(bad=0), "disk_identification": None, "score": "100.00%"}
    assert attention_status(entry) == ""
    assert not needs_attention(entry)
    entry["unconfirmed_sectors"] = 4
    assert attention_status(entry) == "unconfirmed"
    assert needs_attention(entry)
    entry["bad_sectors"] = 1
    assert attention_status(entry) == "bad"


def test_catalog_restores_settings_per_backup(catalog):
    first, second = catalog.backups
    assert first.dump_path.name == "001 - Disk 1.vbss"
    assert second.dump_path is None
    first.settings["vbss"] = ["--id", "--repair-max-passes", "12"]
    catalog.save()
    loaded = RestoreCatalog(catalog.directory, catalog.parser)
    assert loaded.parser.parse_args(loaded.backups[0].settings["vbss"]).repair_max_passes == 12
    assert loaded.parser.parse_args(loaded.backups[1].settings["vbss"]).repair_max_passes == 4


@pytest.mark.parametrize("recorded", ["missing-invocation", "stale-invocation", "stale-state", "explicit-state"])
def test_catalog_resolves_recorded_source_beside_restore_directory(catalog, recorded):
    expected = catalog.video_path
    catalog.payload["source"] = expected.name
    if recorded == "missing-invocation":
        catalog.payload.pop("invocation")
    elif recorded == "stale-invocation":
        catalog.payload["invocation"]["options"]["video_path"] = ["missing/source.avi"]
    elif recorded == "stale-state":
        catalog.video_path = catalog.directory / "missing.avi"
        catalog.save()
    else:
        expected = catalog.directory.parent / "explicit.avi"
        expected.touch()
        catalog.video_path = expected
        catalog.save()
    catalog.index_path.write_text(json.dumps(catalog.payload), encoding="utf-8")
    loaded = RestoreCatalog(catalog.directory, catalog.parser)
    assert loaded.video_path == expected


@pytest.mark.parametrize("kind,source", [("vbss", "source.avi"), ("video", "source.mkv"), ("video", None)])
def test_catalog_does_not_guess_source_name_or_use_video_for_vbss_index(catalog, kind, source):
    catalog.payload.pop("invocation")
    catalog.payload.update(kind=kind, source=source)
    catalog.index_path.write_text(json.dumps(catalog.payload), encoding="utf-8")
    loaded = RestoreCatalog(catalog.directory, catalog.parser)
    assert loaded.video_path is None


def test_commands_keep_input_window_and_outputs_isolated(catalog, tmp_path):
    first = catalog.backups[0]
    original = catalog.index_path.read_bytes()
    output = tmp_path / "trial"
    video = catalog.command(first, "video", output)
    assert video[video.index("--restore-index") + 1] == str(catalog.index_path)
    assert video[video.index("--restore-backup") + 1] == "1"
    assert video[video.index("--output-dir") + 1] == str(output)
    assert "--dry-run" not in video
    vbss = catalog.command(first, "vbss", output)
    assert str(first.dump_path) in vbss
    assert "--restore-index" not in vbss
    assert "--scan" not in vbss
    assert vbss[-2:] == ["--output-dir", str(output)]
    assert catalog.index_path.read_bytes() == original


def test_dependent_limits_are_preserved_but_omitted_when_disabled(catalog, tmp_path):
    backup = catalog.backups[0]
    backup.settings["vbss"] = ["--dos-crc-repair-max-passes", "12", "--id-threshold", "96"]
    stored = catalog.normalize_settings(backup.settings["vbss"], "vbss")
    assert catalog.parser.parse_args(stored).dos_crc_repair_max_passes == 12
    assert catalog.parser.parse_args(stored).id_threshold == 0.96
    command = catalog.command(backup, "vbss", tmp_path / "trial")
    assert "--dos-crc-repair-max-passes" not in command
    assert "--id-threshold" not in command
    backup.settings["vbss"].extend(["--verify-amiga-dos", "--id"])
    command = catalog.command(backup, "vbss", tmp_path / "trial")
    assert command[command.index("--dos-crc-repair-max-passes") + 1] == "12"
    assert command[command.index("--id-threshold") + 1] == "96"


def test_ambiguous_dump_requires_selection(catalog):
    (catalog.directory / "vbss" / "001 - another.vbss").touch()
    loaded = RestoreCatalog(catalog.directory, catalog.parser)
    assert len(loaded.backups[0].dump_candidates) == 2
    with pytest.raises(ValueError, match="unambiguous"):
        loaded.command(loaded.backups[0], "vbss", catalog.directory / "trial")


def test_test_run_compares_without_replacing_current_result(catalog):
    run = RestoreRun.create(catalog.directory, "Test", "video", {1: []})
    output = run.directory / "001"
    output.mkdir()
    (output / "index.json").write_text(json.dumps({"backups": [_entry(bad=1)]}), encoding="utf-8")
    first = catalog.backups[0]
    current = run.read_result(1, None)
    status, details = comparison(first.entry, current)
    assert status == "better"
    assert "4 -> 1" in details
    assert first.entry["bad_sectors"] == 4
    assert first.result_index is None


def test_reopening_catalog_keeps_original_baseline(catalog):
    original = catalog.index_path.read_bytes()
    run = RestoreRun.create(catalog.directory, "Recovery", "video", {1: []})
    output = run.directory / "001"
    output.mkdir()
    (output / "index.json").write_text(json.dumps({"backups": [_entry(bad=0)]}), encoding="utf-8")
    run.read_result(1, None)
    run.save()
    loaded = RestoreCatalog(catalog.directory, catalog.parser)
    assert loaded.backups[0].entry["bad_sectors"] == 4
    assert needs_attention(loaded.backups[0].entry)
    assert catalog.index_path.read_bytes() == original


def test_undecoded_result_does_not_replace_current_quality(catalog):
    run = RestoreRun.create(catalog.directory, "Recovery", "video", {1: []})
    output = run.directory / "001"
    output.mkdir()
    entry = {**_entry(), "decoded": False}
    (output / "index.json").write_text(json.dumps({"backups": [entry]}), encoding="utf-8")
    with pytest.raises(ValueError, match="exactly one decoded"):
        run.read_result(1, None)
    assert catalog.backups[0].result_index is None


def test_invalid_index_and_duplicate_numbers_are_rejected(tmp_path):
    path = tmp_path / "index.json"
    path.write_text(json.dumps({"backups": [_entry(), _entry()]}), encoding="utf-8")
    with pytest.raises(ValueError, match="unique"):
        RestoreCatalog(tmp_path, cli._build_arg_parser())


def test_missing_source_and_missing_metrics_are_not_invented(catalog):
    catalog.video_path = Path("does-not-exist.avi")
    with pytest.raises(ValueError, match="source video"):
        catalog.command(catalog.backups[0], "video", catalog.directory / "trial")
    assert needs_attention({"decoded": True})


def test_relative_artifact_paths_are_relative_to_index_not_working_directory(catalog):
    payload = catalog.payload
    payload["backups"][0]["dump_path"] = "vbss/001 - Disk 1.vbss"
    catalog.index_path.write_text(json.dumps(payload), encoding="utf-8")
    loaded = RestoreCatalog(catalog.directory, catalog.parser)
    assert loaded.backups[0].dump_path == catalog.directory / "vbss" / "001 - Disk 1.vbss"


def test_cli_opens_restore_browser_without_video_input(catalog, monkeypatch):
    from vbsdecode import restore_browser_gui

    calls = []
    monkeypatch.setattr(restore_browser_gui, "run_restore_browser", lambda path, parser: calls.append(path) or 0)
    monkeypatch.setattr(sys, "argv", ["vbss.py", "--restore-browser", str(catalog.directory)])
    assert cli.main() == 0
    assert calls == [catalog.directory]


def test_cli_restore_browser_missing_index_is_reported(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["vbss.py", "--restore-browser", str(tmp_path)])
    assert cli.main() == 1
    assert "index.json" in capsys.readouterr().err


@pytest.mark.parametrize(
    "exit_code,cancelled",
    [
        (0, False),
        (1, False),
        (0, True),
    ],
)
def test_worker_keeps_isolated_results_and_baseline(catalog, monkeypatch, exit_code, cancelled):
    from vbsdecode import restore_browser_gui

    output_dirs = []

    class Process:
        def __init__(self, command, **kwargs):
            assert kwargs["env"]["PYTHONIOENCODING"] == "utf-8"
            assert "--dry-run" not in command
            output = Path(command[command.index("--output-dir") + 1])
            output_dirs.append(output)
            (output / "index.json").write_text(json.dumps({"backups": [_entry(bad=1)]}), encoding="utf-8")
            self.stdout = iter(["Decoder output\n"])

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def wait(self):
            if cancelled:
                browser._cancelled.set()
            return exit_code

    monkeypatch.setattr(restore_browser_gui.subprocess, "Popen", Process)
    stopped = []
    monkeypatch.setattr(restore_browser_gui, "stop_process", lambda process: stopped.append(process))
    browser = restore_browser_gui.RestoreBrowser.__new__(restore_browser_gui.RestoreBrowser)
    browser.catalog = catalog
    browser._events = queue.Queue()
    browser._cancelled = threading.Event()
    browser._process = None
    run = RestoreRun.create(catalog.directory, "Recovery", "vbss", {1: catalog.backups[0].settings["vbss"]})
    browser._worker([catalog.backups[0]], run)
    events = list(browser._events.queue)
    assert events[-1][0] == "done"
    if cancelled:
        assert "Cancelled" in events[-1][1]
    elif exit_code == 0:
        assert comparison(catalog.backups[0].entry, run.results[1])[0] == "better"
        assert (output_dirs[0] / "001 - run.log").read_text() == "Decoder output\n"
    else:
        assert "code 1" in run.errors[1]
    assert catalog.backups[0].entry["bad_sectors"] == 4
    assert output_dirs[0].exists()
    assert browser._process is None
    assert RestoreRun.load(run.directory / "run.json").state == ("cancelled" if cancelled else "finished")


@pytest.mark.integration
@pytest.mark.parametrize("dry_run", [False, True])
def test_worker_runs_real_vbss_decoder(catalog, monkeypatch, dry_run):
    from vbsdecode.restore_browser_gui import RestoreBrowser

    fixture = Path(__file__).parent / "fixtures" / "integration" / "noisy-rabbit.vbss"
    if not fixture.is_file():
        pytest.skip("Optional integration dump is absent")
    monkeypatch.setenv("OPENCV_LOG_LEVEL", "ERROR")
    backup = catalog.backups[0]
    backup.dump_path = fixture.resolve()
    backup.settings["vbss"] = ["--no-repair", "--brief"]
    browser = RestoreBrowser.__new__(RestoreBrowser)
    browser.catalog = catalog
    browser._events = queue.Queue()
    browser._cancelled = threading.Event()
    browser._process = None
    run = RestoreRun.create(catalog.directory, "Integration", "vbss", {1: backup.settings["vbss"]}, dry_run=dry_run)
    browser._worker([backup], run)
    events = list(browser._events.queue)
    assert events[-1][0] == "done", "".join(str(value) for _kind, value in events)
    assert not run.errors, run.errors
    assert type(run.results[1]["bad_sectors"]) is int
    if dry_run:
        assert run.results[1]["output_path"] is None
        assert run.results[1]["dump_path"] is None
        assert list(run.directory.iterdir()) == [run.directory / "run.json"]
    else:
        assert Path(run.results[1]["output_path"]).is_file()
        assert Path(run.results[1]["dump_path"]).is_file()
    assert backup.entry["bad_sectors"] == 4


@pytest.fixture
def browser(catalog, monkeypatch, tmp_path):
    import tkinter as tk

    from vbsdecode.restore_browser_gui import RestoreBrowser

    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    try:
        window = RestoreBrowser(catalog)
    except tk.TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    window.root.withdraw()
    try:
        yield window
    finally:
        window.root.destroy()


def test_browser_filters_good_results_and_displays_selected_parameters(browser):
    assert browser._tree.get_children() == ("1", "2")
    parameters = dict(browser._parameters.item(row, "values") for row in browser._parameters.get_children())
    assert parameters == {"ID": "Yes", "Sample effort": "3"}
    browser._filter.set("Attention")
    browser._refresh_rows()
    assert browser._tree.get_children() == ("1",)
    browser._filter.set("All")
    browser._refresh_rows()
    assert browser._tree.get_children() == ("1", "2")
    browser._search.set("Disk 2")
    assert browser._tree.get_children() == ("2",)


def test_browser_reuses_wizard_and_applies_advanced_limits(browser, monkeypatch):
    from vbsdecode import restore_browser_gui

    backup = browser.catalog.backups[0]
    backup.settings["vbss"] = ["--id", "--repair-max-passes", "12"]
    captured = {}

    def select_options(parser, argv, **kwargs):
        captured.update(kwargs)
        return [argv[0], "--id", "--repair-blocks", "known,sync", "--repair-max-passes", "9"]

    monkeypatch.setattr(restore_browser_gui, "select_runtime_options", select_options)
    browser._profile.set("Custom settings")
    browser._profile_changed()
    parsed = browser.catalog.parser.parse_args(browser._custom_settings)
    assert parsed.repair_max_passes == 9
    assert parsed.repair_blocks == ("known", "sync")
    assert captured["settings_only"] is True
    assert captured["parent"] is browser.root
    assert "--scan" in captured["allowed_options"]
    assert "--output-dir" not in captured["allowed_options"]
    assert browser._profile.get() == "Current Settings (unsaved)"
    assert backup.settings["vbss"] == ["--id", "--repair-max-passes", "12"]


def test_settings_dialog_applies_without_destroying_parent(browser):
    from vbsdecode.restore_browser import editable_actions
    from vbsdecode.runtime_options_gui import _RuntimeOptionsGui

    parser = browser.catalog.parser
    allowed = frozenset(option for action in editable_actions(parser, "vbss") for option in action.option_strings)
    dialog = _RuntimeOptionsGui(
        parser,
        [str(browser.catalog.backups[0].dump_path), "--id"],
        parent=browser.root,
        settings_only=True,
        allowed_options=allowed,
    )
    assert dialog._control("--scan") is None
    assert dialog._control("--restore-index") is None
    assert dialog._control("--id") is not None
    dialog._run_selected()
    assert "--id" in dialog._result
    assert browser.root.winfo_exists()


def test_property_tables_are_sorted_and_nested_values_are_not_json(browser):
    backup = browser.catalog.backups[0]
    backup.entry["disk_identification"] = {
        "selected_source": "adfw",
        "adfw": {"best_match": {"similarity_ratio": 0.98, "name": "Test"}},
    }
    browser._selection_changed()
    rows = [browser._details.item(row, "values") for row in browser._details.get_children()]
    labels = [row[0] for row in rows]
    assert labels == sorted(labels, key=str.casefold)
    values = dict(rows)
    assert values["Disk identification / ADF-W / Best match / Similarity ratio"] == "0.98"
    assert values["Start / Frame"] == "100"
    assert values["Backup number"] == "1"
    assert not any(value.startswith(("{", "[")) for _label, value in rows)


def test_selected_backup_lists_saved_sector_numbers(browser):
    backup = browser.catalog.backups[0]
    backup.entry["sector_status_tooltip"] = "Bad: 0,1690\nBad unused: 1690\nMissing: 1738-1748\nMissing unused: none"
    browser._selection_changed()
    values = dict(browser._details.item(row, "values") for row in browser._details.get_children())
    assert values["Sector numbers / Bad"] == "0,1690"
    assert values["Sector numbers / Bad unused"] == "1690"
    assert values["Sector numbers / Missing"] == "1738-1748"
    assert values["Sector numbers / Missing unused"] == "none"
    assert "Sector status tooltip" not in values


def test_parameters_live_under_profile_and_not_in_bottom_notebook(browser):
    assert browser._notebook.tabs() == (str(browser._output_page),)
    assert browser._parameters.master.master == browser._profile_picker.master.master
    assert int(browser._parameters.master.grid_info()["row"]) > int(browser._profile_picker.master.grid_info()["row"])


def test_saved_parameters_hide_defaults_without_modifying_them(browser):
    backup = browser.catalog.backups[0]
    defaults = vars(browser.catalog.parser.parse_args([]))
    backup.settings["video"] = settings_argv(browser.catalog.parser, defaults, "video")
    original = list(backup.settings["video"])
    browser._selection_changed()
    assert browser._parameters.get_children() == ()
    assert backup.settings["video"] == original
    backup.settings["video"].extend(["--sample-effort", "5", "--repair-max-passes", "12"])
    browser._selection_changed()
    rows = [browser._parameters.item(row, "values") for row in browser._parameters.get_children()]
    assert rows == [("Repair max passes", "12"), ("Sample effort", "5")]


@pytest.mark.parametrize(
    "identification,green",
    [
        ({"selected_source": "tosec"}, True),
        ({"selected_source": "adfw", "selected_similarity_ratio": 1.0}, True),
        ({"selected_source": "adfw", "adfw": {"best_match": {"similarity_ratio": 1.0}}}, True),
        ({"selected_source": "adfw", "selected_similarity_ratio": 0.99999}, False),
        ({"selected_source": "adfw", "selected_similarity_ratio": 1.01}, False),
        ({"selected_source": "adfw", "selected_similarity_ratio": True}, False),
        (None, False),
    ],
)
def test_full_matches_are_green_without_treating_rounding_as_exact(browser, identification, green):
    browser.catalog.backups[0].entry["disk_identification"] = identification
    browser._refresh_rows()
    tags = browser._tree.item("1", "tags")
    assert ("match" in tags) is green
    assert ("bad" in tags) is not green
    assert str(browser._tree.tag_configure("match", "foreground")) == "#1a7f37"


def test_decoder_output_uses_one_half_dark_and_consolas_only_for_log(browser):
    assert browser._output.cget("background") == "#282c34"
    assert browser._output.cget("foreground") == "#dcdfe4"
    assert browser._output.cget("selectbackground") == "#474e5d"
    assert "Consolas" in str(browser._output.cget("font"))
    assert browser._notebook.tabs() == (str(browser._output_page),)


def test_unconfirmed_only_is_amber_not_bad_and_unknown_id_alone_is_not_attention(browser):
    entry = browser.catalog.backups[0].entry
    entry.update(bad_sectors=0, unconfirmed_sectors=4, score="99.00%", disk_identification=None)
    browser._refresh_rows()
    assert browser._tree.item("1", "tags") == ("unconfirmed",)
    assert browser._tree.set("1", "unconfirmed") == "4"
    entry["unconfirmed_sectors"] = 0
    browser._filter.set("Attention")
    browser._refresh_rows()
    assert "1" not in browser._tree.get_children()
    browser._filter.set("All")
    browser._refresh_rows()
    assert not browser._tree.item("1", "tags")


def test_row_hover_uses_recorded_sector_tooltip_and_hides_when_leaving_row(browser, monkeypatch):
    from vbsdecode import restore_browser_gui

    entry = browser.catalog.backups[0].entry
    entry.update(sector_status_tooltip="Bad: 0,1690\nMissing: 1738-1748", unconfirmed_sectors=3)
    shown = []
    hidden = []
    monkeypatch.setattr(browser._tree, "identify_row", lambda y: "1" if y < 20 else "")
    monkeypatch.setattr(browser._tree, "winfo_viewable", lambda: True)

    def show_tooltip(master, x, y, title, body):
        shown.append((title, body))
        return SimpleNamespace(destroy=lambda: hidden.append(True))

    monkeypatch.setattr(restore_browser_gui, "show_tooltip_window", show_tooltip)
    tooltip = browser._row_tooltip
    tooltip._motion(SimpleNamespace(y=10, x_root=100, y_root=200))
    tooltip._cancel_pending()
    tooltip._show()
    assert shown[0][0] == "Backup 001 - Sector status"
    assert shown[0][1].startswith(entry["sector_status_tooltip"])
    assert "Unconfirmed: 3" in shown[0][1]
    tooltip._motion(SimpleNamespace(y=30, x_root=100, y_root=220))
    assert hidden == [True]
    assert tooltip._after_id is None


def test_video_range_uses_original_index_even_after_vbss_reassembly(catalog):
    backup = catalog.backups[0]
    backup.entry = {**_entry(), "start": None, "end": None}
    backup.result_index = catalog.directory / "other-index.json"
    assert catalog.video_range(backup) == (100, 200)
    catalog.payload["backups"][0]["end"] = {"frame": 50}
    with pytest.raises(ValueError, match="invalid video frame window"):
        catalog.video_range(backup)


@pytest.mark.parametrize("returncode,cancelled", [(0, False), (1, False), (0, True)])
def test_video_extraction_stream_copies_without_decoding_and_preserves_destination(
    catalog,
    tmp_path,
    monkeypatch,
    returncode,
    cancelled,
):
    from vbsdecode import restore_browser_gui

    closed = []

    class MetadataSource:
        source_fps = 25.0

        def __init__(self, path):
            assert path == catalog.video_path

        def has_frame(self, frame):
            return 0 <= frame < 1000

        def source_frame_span(self, first, last):
            return first, last + 1

        def close(self):
            closed.append(True)

    monkeypatch.setattr(restore_browser_gui, "VideoFileSource", MetadataSource)
    browser = restore_browser_gui.RestoreBrowser.__new__(restore_browser_gui.RestoreBrowser)
    browser._events = queue.Queue()
    browser._cancelled = threading.Event()
    destination = tmp_path / "backup.avi"
    destination.write_bytes(b"old clip")
    commands = []

    def run_process(command):
        commands.append(command)
        Path(command[-1]).write_bytes(b"copied clip")
        if cancelled:
            browser._cancelled.set()
        return returncode

    monkeypatch.setattr(browser, "_run_process", run_process)
    original = catalog.index_path.read_bytes()
    browser._extract_worker(catalog.video_path, ((destination, 100, 200),))
    assert closed == [True]
    command = commands[0]
    assert command[command.index("-ss") + 1] == "1.980000"
    assert command[command.index("-i") + 2 : command.index("-map")] == ["-ss", "2.980000", "-to", "9.020000"]
    assert command[command.index("-c") + 1] == "copy"
    assert "-an" in command and "-nostdin" in command
    assert "vbss.py" not in command
    assert destination.read_bytes() == (b"copied clip" if returncode == 0 and not cancelled else b"old clip")
    assert not list(tmp_path.glob(".vbss-extract-*"))
    assert catalog.index_path.read_bytes() == original
    assert list(browser._events.queue)[-1][0] == ("export-error" if returncode else "exported")


def test_extract_video_requester_suggests_name_and_starts_export_not_decoder(browser, monkeypatch, tmp_path):
    from vbsdecode import restore_browser_gui

    requested = {}
    threads = []
    output = tmp_path / "selected.avi"

    def save_dialog(**kwargs):
        requested.update(kwargs)
        return str(output)

    def thread(**kwargs):
        threads.append(kwargs)
        return SimpleNamespace(start=lambda: None)

    monkeypatch.setattr(restore_browser_gui, "ffmpeg_copy_available", lambda: True)
    monkeypatch.setattr(restore_browser_gui.filedialog, "asksaveasfilename", save_dialog)
    monkeypatch.setattr(restore_browser_gui.threading, "Thread", thread)
    browser._extract_backup_video()
    assert requested["initialfile"].startswith("001_")
    assert requested["initialfile"].endswith(".avi")
    assert threads[0]["target"] == browser._extract_worker
    assert threads[0]["args"] == (browser.catalog.video_path, ((output, 100, 200),))


def test_extract_video_cannot_overwrite_source(browser, monkeypatch):
    from vbsdecode import restore_browser_gui

    errors = []
    monkeypatch.setattr(restore_browser_gui, "ffmpeg_copy_available", lambda: True)
    monkeypatch.setattr(
        restore_browser_gui.filedialog,
        "asksaveasfilename",
        lambda **kwargs: str(browser.catalog.video_path),
    )
    monkeypatch.setattr(restore_browser_gui.messagebox, "showerror", lambda *args, **kwargs: errors.append(args))
    browser._extract_backup_video()
    assert "source video cannot be overwritten" in errors[0][1]
    assert not browser._running


def test_extract_video_multiple_backups_uses_one_folder(browser, monkeypatch, tmp_path):
    from vbsdecode import restore_browser_gui

    browser._tree.selection_set(("1", "2"))
    browser.catalog.payload["backups"][1]["start"]["frame"] = 300
    browser.catalog.payload["backups"][1]["end"]["frame"] = 400
    existing = tmp_path / "001_Disk_1.avi"
    existing.write_bytes(b"old clip")
    requests = []
    threads = []

    def choose_folder(**kwargs):
        requests.append(kwargs)
        return str(tmp_path)

    def thread(**kwargs):
        threads.append(kwargs)
        return SimpleNamespace(start=lambda: None)

    monkeypatch.setattr(restore_browser_gui, "ffmpeg_copy_available", lambda: True)
    monkeypatch.setattr(restore_browser_gui.filedialog, "askdirectory", choose_folder)
    monkeypatch.setattr(
        restore_browser_gui.filedialog,
        "asksaveasfilename",
        lambda **kwargs: pytest.fail("Save dialog"),
    )
    monkeypatch.setattr(restore_browser_gui.threading, "Thread", thread)

    browser._extract_backup_video()

    assert len(requests) == len(threads) == 1
    assert threads[0]["target"] == browser._extract_worker
    assert threads[0]["args"] == (
        browser.catalog.video_path,
        (
            (tmp_path / "001_Disk_1 (1).avi", 100, 200),
            (tmp_path / "002_Disk_2.avi", 300, 400),
        ),
    )
    assert existing.read_bytes() == b"old clip"


@pytest.mark.integration
def test_extract_video_with_real_ffmpeg(tmp_path):
    from vbsdecode import restore_browser_gui

    fixture = Path(__file__).parents[1] / "e2e-tests" / "fixtures" / "noisy-rabbit-winuae-A1200.avi"
    if not fixture.is_file() or not restore_browser_gui.ffmpeg_copy_available():
        pytest.skip("Optional video fixture or FFmpeg is absent")
    browser = restore_browser_gui.RestoreBrowser.__new__(restore_browser_gui.RestoreBrowser)
    browser._events = queue.Queue()
    browser._cancelled = threading.Event()
    browser._process = None
    output = tmp_path / "backup.avi"
    second_output = tmp_path / "second.avi"
    browser._extract_worker(fixture.resolve(), ((output, 0, 4), (second_output, 10, 14)))
    events = list(browser._events.queue)
    assert events[-1][0] == "exported", "".join(str(value) for _kind, value in events)
    assert output.is_file() and output.stat().st_size > 0
    assert second_output.is_file() and second_output.stat().st_size > 0


def test_profiles_roundtrip_excludes_paths_and_workflow(catalog, monkeypatch, tmp_path):
    from vbsdecode._run_profiles import load_profiles, profile_tokens, save_profile

    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    argv = profile_tokens(
        catalog.parser,
        [
            "capture.avi",
            "--output-dir",
            "elsewhere",
            "--restore-backup",
            "2",
            "--id",
            "--repair-max-combinations",
            "4096",
            "--use-python-mfm",
        ],
    )
    save_profile("VHS recovery", argv)
    saved = load_profiles()["VHS recovery"]
    parsed = catalog.parser.parse_args(saved)
    assert parsed.video_path == [] and parsed.output_dir is None and parsed.restore_backup is None
    assert parsed.repair_max_combinations == 4096 and parsed.use_python_mfm
    with pytest.raises(ValueError, match="name"):
        save_profile("  ", argv)


def test_wizard_loads_profile_without_changing_input_or_losing_limits(browser):
    from vbsdecode._run_profiles import save_profile
    from vbsdecode.runtime_options_gui import _RuntimeOptionsGui

    save_profile("Recovery", ["--id", "--repair-max-passes", "12", "--use-python-mfm"])
    dialog = _RuntimeOptionsGui(browser.catalog.parser, ["capture.avi", "--brief"], parent=browser.root)
    try:
        dialog._profile.set("Recovery")
        dialog._load_profile()
        args = browser.catalog.parser.parse_args(dialog._selected_argv())
        assert args.video_path == ["capture.avi"]
        assert args.repair_max_passes == 12 and args.use_python_mfm and args.id
        assert not args.brief
        assert "--dos-crc-repair-max-passes" not in dialog._selected_argv()
        cli._validate_option_dependencies(args, browser.catalog.parser, dialog._selected_argv())
    finally:
        dialog._root.destroy()


@pytest.mark.parametrize(
    "category,entry,expected",
    [
        ("<100%", {"quality_score_bp": 9900, "recovery_score_bp": 10000}, True),
        ("<100%", {"recovery_score_bp": 9999}, True),
        ("<100%", {"recovery_score_bp": 10000}, False),
        ("<100%", {"score": "99.00%"}, True),
        ("<100%", {}, False),
        ("MFM bads", {"sector_status_tooltip": "Bad MFM: 0-3\nBad DOS: none"}, True),
        ("DOS bads", {"sector_status_tooltip": "Bad MFM: 0-3\nBad DOS: none"}, False),
        ("DOS bads", {"sector_status_tooltip": "Bad DOS: 12"}, True),
        ("MFM bads", {"bad_sectors": 2}, False),
    ],
)
def test_run_filters_use_recorded_metadata(category, entry, expected):
    assert matches_filter(entry, category) is expected


def test_run_tab_keeps_all_rows_and_uses_result_metrics(browser):
    run = RestoreRun.create(browser.catalog.directory, "Recovery", "vbss", {1: ["--no-repair"]})
    run.results[1] = _entry(bad=1)
    browser._add_run_tab(run)
    assert browser._tree.get_children() == ("1", "2")
    assert browser._tree.set("1", "comparison") == "better"
    assert browser._tree.set("1", "bad") == "1"
    assert browser._tree.item("2", "tags") == ("disabled",)
    browser._select_all()
    assert browser._tree.selection() == ("1",)
    assert browser._selected().entry["bad_sectors"] == 1
    browser._run_notebook.select(next(iter(browser._run_views)))
    browser._switch_run()
    assert browser._tree.set("1", "bad") == "4"
    assert browser._run_notebook.tab(0, "text") == "Default run"


def test_run_comparison_does_not_mislabel_mixed_or_unknown():
    assert comparison(_entry(), _entry(bad=5))[0] == "worse"
    assert comparison(_entry(), _entry())[0] == ""
    label, detail = comparison(_entry(), {**_entry(bad=1), "unconfirmed_sectors": 2})
    assert label == "" and "Mixed" in detail


def test_batch_start_snapshots_profile_and_selected_rows(browser, monkeypatch):
    from vbsdecode import restore_browser_gui
    from vbsdecode._run_profiles import save_profile

    backup = browser.catalog.backups[1]
    backup.dump_path = browser.catalog.backups[0].dump_path
    save_profile("Recovery", ["--repair-max-combinations", "4096", "--use-python-mfm"])
    browser._reload_profiles()
    browser._profile.set("Recovery")
    browser._mode.set("vbss")
    browser._select_all()
    threads = []
    monkeypatch.setattr(
        restore_browser_gui.threading, "Thread", lambda **kwargs: SimpleNamespace(start=lambda: threads.append(kwargs))
    )
    browser._start("vbss")
    backups, run = threads[0]["args"]
    assert run.selected == [1, 2]
    assert all(
        browser.catalog.parser.parse_args(item.settings["vbss"]).repair_max_combinations == 4096 for item in backups
    )
    assert all("--use-python-mfm" not in item.settings["vbss"] for item in backups)
    assert str(browser._progress.cget("mode")) == "determinate"
    assert browser._progress.cget("maximum") == 2
    assert browser._active_run is run
    browser._running = False


def test_batch_continues_after_failure_and_emits_incremental_results(catalog, monkeypatch):
    from vbsdecode.restore_browser_gui import RestoreBrowser

    catalog.backups[1].dump_path = catalog.backups[0].dump_path
    browser = RestoreBrowser.__new__(RestoreBrowser)
    browser.catalog = catalog
    browser._events = queue.Queue()
    browser._cancelled = threading.Event()
    browser._process = None
    run = RestoreRun.create(catalog.directory, "Batch", "vbss", {1: [], 2: []})
    calls = []

    def process(command, log_path):
        calls.append(command)
        if len(calls) == 1:
            return 1
        assert any(kind == "backup" for kind, _payload in browser._events.queue)
        output = Path(command[-1])
        (output / "index.json").write_text(json.dumps({"backups": [_entry(2, bad=0)]}), encoding="utf-8")
        return 0

    monkeypatch.setattr(browser, "_run_process", process)
    browser._worker(catalog.backups, run)
    assert 1 in run.errors and 2 in run.results
    assert [payload[1] for kind, payload in browser._events.queue if kind == "backup"] == [1, 2]
    assert RestoreRun.load(run.directory / "run.json").results[2]["bad_sectors"] == 0
    assert catalog.backups[0].entry["bad_sectors"] == 4


def test_copy_run_to_catalog_preserves_baseline_and_uses_new_variant_numbers(catalog):
    run = RestoreRun.create(catalog.directory, "Recovery", "vbss", {1: []})
    output = run.directory / "001"
    output.mkdir()
    image = output / "001 - Disk 1.adf"
    image.write_bytes(b"recovered image")
    dump = output / "001 - Disk 1.vbss"
    dump.write_bytes(b"source dump")
    (output / "001 - run.log").write_text("decoder log", encoding="utf-8")
    run.results[1] = {**_entry(bad=0), "output_path": str(image), "dump_path": str(dump)}
    original = catalog.index_path.read_bytes()
    paths = run.copy_to_catalog(1, catalog.directory)
    assert {path.suffix for path in paths} == {".adf", ".vbss", ".log"}
    assert all(path.name.startswith("001_1 - ") for path in paths)
    assert (catalog.directory / "001_1 - Disk 1.adf").read_bytes() == b"recovered image"
    assert all(path.name.startswith("001_2 - ") for path in run.copy_to_catalog(1, catalog.directory))
    assert catalog.index_path.read_bytes() == original
    assert catalog.backups[0].entry["bad_sectors"] == 4
    run.results[1]["output_path"] = str(catalog.index_path)
    with pytest.raises(ValueError, match="outside"):
        run.copy_to_catalog(1, catalog.directory)


def test_progress_is_completed_backup_fraction_with_time_estimates():
    text = progress_text(3, 10, 60)
    assert "30%" in text and "elapsed 60s" in text and "remaining ~140s" in text and "finish ~" in text
    assert "remaining" not in progress_text(0, 10, 1)
    assert "100%" in progress_text(10, 10, 200)


def test_poll_updates_result_tab_and_real_progress_before_batch_finishes(browser):
    import time

    run = RestoreRun.create(browser.catalog.directory, "Live", "vbss", {1: [], 2: []})
    browser._add_run_tab(run)
    browser._batch_run = run
    browser._started_at = time.monotonic() - 10
    browser._running = True
    browser._progress.configure(mode="determinate", maximum=2, value=0)
    run.results[1] = _entry(bad=0)
    browser._events.put(("backup", (run, 1)))
    browser._poll()
    assert browser._running
    assert browser._tree.set("1", "bad") == "0"
    assert browser._tree.set("1", "comparison") == "better"
    assert browser._progress.cget("value") == 1
    assert "50%" in browser._status.get() and "remaining" in browser._status.get()
    assert browser.catalog.backups[0].entry["bad_sectors"] == 4
    browser._events.put(("done", "Finished"))
    browser._poll()
    assert not browser._running


def test_reopening_browser_restores_run_tabs_without_changing_default(browser):
    from vbsdecode.restore_browser_gui import RestoreBrowser

    run = RestoreRun.create(browser.catalog.directory, "Saved profile", "vbss", {1: []})
    run.results[1] = _entry(bad=0)
    run.save()
    reopened = RestoreBrowser(browser.catalog)
    reopened.root.withdraw()
    try:
        assert len(reopened._run_views) == 2
        loaded, table, _tooltip = list(reopened._run_views.values())[1]
        assert loaded.state == "interrupted"
        assert table.set("1", "comparison") == "better"
        assert reopened._default_tree.set("1", "bad") == "4"
    finally:
        reopened.root.destroy()


def test_copy_directory_result_and_multiple_logs(catalog):
    run = RestoreRun.create(catalog.directory, "Files", "video", {1: []})
    output = run.directory / "001"
    output.mkdir()
    files = output / "restored-files"
    files.mkdir()
    (files / "document.txt").write_text("restored", encoding="utf-8")
    (output / "capture.log").write_text("source", encoding="utf-8")
    (output / "run.log").write_text("run", encoding="utf-8")
    run.results[1] = {**_entry(bad=0), "output_path": str(files)}
    paths = run.copy_to_catalog(1, catalog.directory)
    assert len(paths) == 3
    assert (paths[0] / "document.txt").read_text() == "restored"
    assert len({path.name for path in paths}) == 3


@pytest.mark.parametrize("size", ["960x640", "1380x900"])
def test_browser_controls_fit_window(browser, size):
    from tkinter import ttk

    browser.root.geometry(size)
    browser.root.deiconify()
    browser.root.update()
    left = browser.root.winfo_rootx()
    right = left + browser.root.winfo_width()
    top = browser.root.winfo_rooty()
    bottom = top + browser.root.winfo_height()

    def check_children(parent):
        for widget in parent.winfo_children():
            if isinstance(widget, (ttk.Button, ttk.Combobox, ttk.Entry)) and widget.winfo_viewable():
                assert widget.winfo_rootx() >= left
                assert widget.winfo_rootx() + widget.winfo_width() <= right, str(widget)
                assert widget.winfo_rooty() >= top
                assert widget.winfo_rooty() + widget.winfo_height() <= bottom, str(widget)
            check_children(widget)

    check_children(browser.root)


def test_select_none_clears_selection_and_survives_refresh(browser):
    browser._select_all()
    assert browser._tree.selection() == ("1", "2")
    browser._select_none()
    assert browser._tree.selection() == ()
    assert browser._details.get_children() == ()
    browser._refresh_rows()
    assert browser._tree.selection() == ()
    assert not hasattr(browser, "_errors_only")


@pytest.mark.parametrize("state", ["unselected", "pending", "failed"])
def test_run_rows_without_result_only_show_number_and_name(browser, state):
    run = RestoreRun.create(browser.catalog.directory, "Pending", "vbss", {1: []})
    if state == "failed":
        run.errors[1] = "Decoder failed"
    browser._add_run_tab(run)
    row = "2" if state == "unselected" else "1"
    assert browser._tree.item(row, "values") == (f"{int(row):03d}", f"Disk {row}", *("-",) * 7)


@pytest.mark.parametrize("column", ["number", "bad", "missing", "unused", "unconfirmed", "score"])
def test_backup_columns_sort_numerically_in_both_directions_and_survive_refresh(browser, column):
    first, second = browser.catalog.backups
    first.entry.update(
        bad_sectors=12, missing_sectors=12, bad_unused_sectors=12, unconfirmed_sectors=12, quality_score_bp=10000
    )
    second.entry.update(
        bad_sectors=2, missing_sectors=2, bad_unused_sectors=2, unconfirmed_sectors=2, quality_score_bp=9500
    )
    browser._refresh_rows()
    callback = browser._tree.heading(column, "command")
    browser.root.tk.call(callback)
    ascending = ("1", "2") if column == "number" else ("2", "1")
    assert browser._tree.get_children() == ascending
    browser.root.tk.call(callback)
    assert browser._tree.get_children() == tuple(reversed(ascending))
    browser._refresh_rows()
    assert browser._tree.get_children() == tuple(reversed(ascending))


def test_run_sort_keeps_placeholders_last_in_both_directions(browser):
    run = RestoreRun.create(browser.catalog.directory, "Partial", "vbss", {2: []})
    run.results[2] = _entry(2, bad=2)
    browser._add_run_tab(run)
    browser._sort_table(browser._tree, "bad")
    assert browser._tree.get_children() == ("2", "1")
    browser._sort_table(browser._tree, "bad")
    assert browser._tree.get_children() == ("2", "1")


@pytest.mark.parametrize("column", ["label", "id", "comparison"])
def test_text_columns_sort_case_insensitively(browser, column):
    browser._tree.set("1", column, "Zulu")
    browser._tree.set("2", column, "alpha")
    callback = browser._tree.heading(column, "command")
    browser.root.tk.call(callback)
    assert browser._tree.get_children() == ("2", "1")
    browser.root.tk.call(callback)
    assert browser._tree.get_children() == ("1", "2")


@pytest.mark.parametrize("identification", [None, {}, {"selected_source": None}])
@pytest.mark.parametrize("unconfirmed", [0, 4])
def test_clean_100_percent_unidentified_restore_is_green(browser, identification, unconfirmed):
    browser.catalog.backups[0].entry.update(
        bad_sectors=0,
        missing_sectors=0,
        unconfirmed_sectors=unconfirmed,
        quality_score_bp=10000,
        disk_identification=identification,
    )
    browser._refresh_rows()
    assert browser._tree.item("1", "tags") == ("match",)


@pytest.mark.parametrize(
    "change",
    [
        {"bad_sectors": 1},
        {"missing_sectors": 1},
        {"missing_sectors": None},
        {"decoded": False},
        {"interrupted": True},
        {"quality_score_bp": 9999},
    ],
)
def test_bad_incomplete_or_unknown_restore_is_not_green(browser, change):
    browser.catalog.backups[0].entry.update(
        bad_sectors=0,
        missing_sectors=0,
        quality_score_bp=10000,
        disk_identification=None,
    )
    browser.catalog.backups[0].entry.update(change)
    browser._refresh_rows()
    assert "match" not in browser._tree.item("1", "tags")


def test_custom_dialog_saved_profile_is_selected_and_parameters_are_shown(browser, monkeypatch):
    from vbsdecode import restore_browser_gui
    from vbsdecode._run_profiles import save_profile

    def configure(parser, argv, **kwargs):
        save_profile("Recovery", ["--repair-max-passes", "12"])
        kwargs["on_profile_applied"]("Recovery")
        return [*argv[:1], "--repair-max-passes", "12"]

    monkeypatch.setattr(restore_browser_gui, "select_runtime_options", configure)
    browser._profile.set("Custom settings")
    browser._profile_changed()
    assert browser._profile.get() == "Recovery"
    assert "Recovery" in browser._profile_picker.cget("values")
    rows = dict(browser._parameters.item(row, "values") for row in browser._parameters.get_children())
    assert rows == {"Repair max passes": "12"}


def test_custom_dialog_cancel_restores_previous_profile(browser, monkeypatch):
    from vbsdecode import restore_browser_gui
    from vbsdecode._run_profiles import save_profile

    save_profile("Recovery", ["--repair-max-passes", "12"])
    browser._reload_profiles()
    browser._profile.set("Recovery")
    browser._profile_changed()
    monkeypatch.setattr(restore_browser_gui, "select_runtime_options", lambda *args, **kwargs: None)
    browser._profile.set("Custom settings")
    browser._profile_changed()
    assert browser._profile.get() == "Recovery"
    assert browser._custom_settings is None


@pytest.mark.parametrize("modified", [False, True])
def test_wizard_reports_profile_name_only_while_settings_match(browser, modified):
    from vbsdecode._run_profiles import save_profile
    from vbsdecode.runtime_options_gui import _RuntimeOptionsGui

    save_profile("Recovery", ["--repair-max-passes", "12"])
    applied = []
    dialog = _RuntimeOptionsGui(
        browser.catalog.parser,
        [],
        parent=browser.root,
        settings_only=True,
        on_profile_applied=applied.append,
    )
    dialog._profile.set("Recovery")
    dialog._load_profile()
    if modified:
        dialog._control("--repair-max-passes").load(["13"])
    dialog._run_selected()
    assert applied == [None if modified else "Recovery"]


def test_profile_parameter_tooltip_contains_full_value(browser, monkeypatch):
    table = browser._parameters
    text = "known,sync,column-mix,sparse-line-mix,sparse-row-mix,bit-vote"
    browser._set_properties(table, [("Repair blocks", text)])
    row = table.get_children()[0]
    monkeypatch.setattr(table, "identify_row", lambda y: row)
    tooltip = browser._parameter_tooltip
    tooltip._motion(SimpleNamespace(y=5))
    tooltip._cancel_pending()
    assert tooltip.title == "Repair blocks"
    assert tooltip.body == text


@pytest.mark.parametrize("mode", ["video", "vbss"])
def test_decode_buttons_use_custom_settings_and_snapshot_dry_run(browser, monkeypatch, mode):
    from vbsdecode import restore_browser_gui

    browser._custom_settings = ["--repair-max-passes", "12", "--sample-effort", "3"]
    browser._profile.set("Current Settings (unsaved)")
    browser._dry_run.set(True)
    threads = []
    monkeypatch.setattr(
        restore_browser_gui.threading, "Thread", lambda **kwargs: SimpleNamespace(start=lambda: threads.append(kwargs))
    )
    browser._start(mode)
    backups, run = threads[0]["args"]
    parsed = browser.catalog.parser.parse_args(backups[0].settings[mode])
    assert parsed.repair_max_passes == 12
    assert parsed.sample_effort == (3 if mode == "video" else 1)
    assert run.mode == mode and run.dry_run
    assert run.profile_name == "Current Settings (unsaved)"
    assert browser._copy_button.instate(["disabled"])
    browser._running = False


@pytest.mark.parametrize("outcome", ["success", "error", "cancelled"])
def test_dry_run_removes_backup_files_but_preserves_metrics(catalog, monkeypatch, outcome):
    from vbsdecode.restore_browser_gui import RestoreBrowser

    browser = RestoreBrowser.__new__(RestoreBrowser)
    browser.catalog = catalog
    browser._events = queue.Queue()
    browser._cancelled = threading.Event()
    browser._process = None
    run = RestoreRun.create(catalog.directory, "Dry", "vbss", {1: []}, dry_run=True, profile_name="Recovery")
    directories = []

    def decode(command, log_path):
        output = Path(command[-1])
        directories.append(output)
        assert log_path is None
        image = output / "result.adf"
        image.write_bytes(b"trial")
        entry = {**_entry(bad=0), "output_path": str(image), "dump_path": "source.vbss"}
        (output / "index.json").write_text(json.dumps({"backups": [entry]}), encoding="utf-8")
        if outcome == "cancelled":
            browser._cancelled.set()
        return 1 if outcome == "error" else 0

    monkeypatch.setattr(browser, "_run_process", decode)
    browser._worker([catalog.backups[0]], run)
    assert not directories[0].exists()
    assert list(run.directory.iterdir()) == [run.directory / "run.json"]
    loaded = RestoreRun.load(run.directory / "run.json")
    assert loaded.dry_run and loaded.profile_name == "Recovery"
    if outcome == "success":
        assert loaded.results[1]["bad_sectors"] == 0
        assert loaded.results[1]["output_path"] is None and loaded.results[1]["dump_path"] is None
    elif outcome == "error":
        assert "code 1" in loaded.errors[1]
    else:
        assert loaded.state == "cancelled"
    with pytest.raises(ValueError, match="Dry run"):
        loaded.copy_to_catalog(1, catalog.directory)


def test_copy_button_requires_existing_saved_result(browser):
    run = RestoreRun.create(browser.catalog.directory, "Saved", "vbss", {1: []})
    output = run.directory / "001"
    output.mkdir()
    image = output / "result.adf"
    run.results[1] = {**_entry(bad=0), "output_path": str(image)}
    browser._add_run_tab(run)
    assert browser._copy_button.instate(["disabled"])
    image.touch()
    browser._selection_changed()
    assert browser._copy_button.instate(["!disabled"])
    image.unlink()
    browser._selection_changed()
    assert browser._copy_button.instate(["disabled"])


def test_new_panel_has_no_mode_radios_or_legacy_actions(browser):
    from tkinter import ttk

    buttons = []

    def collect(parent):
        for widget in parent.winfo_children():
            assert not isinstance(widget, ttk.Radiobutton)
            if isinstance(widget, ttk.Button):
                buttons.append(widget.cget("text"))
            collect(widget)

    collect(browser.root)
    expected = {"Inspect", "Decode from video", "Decode from VBSS", "Stop decoding", "Copy result to catalog"}
    assert expected <= set(buttons)
    assert not {"Locate dump", "Locate video", "Video Settings", "VBSS Settings", "Test Run", "Run"} & set(buttons)


def test_context_menu_keeps_inspect_but_has_no_settings_actions(browser, monkeypatch):
    from vbsdecode import restore_browser_gui

    labels = []

    class Menu:
        def __init__(self, *args, **kwargs):
            pass

        def add_command(self, *, label, command):
            labels.append(label)

        def tk_popup(self, *args):
            pass

        def grab_release(self):
            pass

    monkeypatch.setattr(restore_browser_gui.tk, "Menu", Menu)
    monkeypatch.setattr(browser._tree, "identify_row", lambda y: "1")
    browser._context_menu(SimpleNamespace(y=10, x_root=100, y_root=100))
    assert labels == ["Inspect", "Extract backup video", "Decode from video", "Decode from VBSS"]


def test_delete_run_removes_manifest_and_artifacts_but_keeps_catalog(catalog):
    run = RestoreRun.create(catalog.directory, "Disposable", "vbss", {1: []})
    output = run.directory / "001"
    output.mkdir()
    (output / "result.adf").write_bytes(b"run result")
    (output / "result.vbss").write_bytes(b"run dump")
    (output / "result.log").write_text("run log", encoding="utf-8")
    exported = catalog.directory / "001_1 - Saved.adf"
    exported.write_bytes(b"exported result")
    original = catalog.index_path.read_bytes()
    source_dump = catalog.backups[0].dump_path
    run.delete(catalog.directory)
    assert not run.directory.exists()
    assert not list((catalog.directory / "restore-runs").glob("*/run.json"))
    assert catalog.index_path.read_bytes() == original
    assert source_dump.is_file()
    assert exported.read_bytes() == b"exported result"


def test_delete_run_rejects_directories_outside_owned_run_root(catalog, tmp_path):
    run = RestoreRun.create(catalog.directory, "Safe", "vbss", {1: []})
    run.directory = tmp_path / "unrelated"
    run.directory.mkdir()
    protected = run.directory / "keep.txt"
    protected.write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match="Only a run directory"):
        run.delete(catalog.directory)
    assert protected.read_text() == "keep"


@pytest.mark.parametrize("dry_run", [False, True])
def test_click_run_close_removes_tab_files_and_manifest(browser, dry_run):
    run = RestoreRun.create(browser.catalog.directory, "Close", "vbss", {1: []}, dry_run=dry_run)
    browser._add_run_tab(run)
    page = browser._run_notebook.select()
    table = browser._tree
    browser._sort_table(table, "number")
    browser.root.deiconify()
    browser.root.update()
    notebook = browser._run_notebook
    assert not notebook.tab(0, "image")
    assert notebook.tab(page, "image")
    coordinates = []
    for y in range(4, 36, 3):
        positions = [
            x
            for x in range(notebook.winfo_width())
            if notebook.identify(x, y) in ("label", "image") and notebook.index(f"@{x},{y}") == 1
        ]
        if positions:
            coordinates = [(positions[0] + 2, y), (positions[-1] - 5, y)]
            break
    assert coordinates
    title, close = coordinates
    assert browser._run_close_at(*title) is None
    assert browser._run_close_at(*close) == page
    notebook.event_generate("<ButtonPress-1>", x=title[0], y=title[1])
    notebook.event_generate("<ButtonRelease-1>", x=title[0], y=title[1])
    browser.root.update()
    assert page in notebook.tabs()
    notebook.event_generate("<ButtonPress-1>", x=close[0], y=close[1])
    notebook.event_generate("<ButtonRelease-1>", x=close[0], y=close[1])
    browser.root.update()
    assert page not in notebook.tabs()
    assert page not in browser._run_views and table not in browser._table_sorts
    assert not run.directory.exists()
    assert browser._active_run is None and browser._tree is browser._default_tree
    assert len(notebook.tabs()) == 1


def test_closing_inactive_run_keeps_other_run_and_default(browser):
    first = RestoreRun.create(browser.catalog.directory, "First", "vbss", {1: []})
    browser._add_run_tab(first)
    first_page = browser._run_notebook.select()
    second = RestoreRun.create(browser.catalog.directory, "Second", "vbss", {1: []})
    browser._add_run_tab(second)
    selected = browser._run_notebook.select()
    default = browser._run_notebook.tabs()[0]
    assert not browser._close_run_tab(default)
    assert browser._close_run_tab(first_page)
    assert browser._run_notebook.select() == selected
    assert browser._active_run is second
    assert second.directory.is_dir() and not first.directory.exists()
    assert list((browser.catalog.directory / "restore-runs").glob("*/run.json")) == [second.directory / "run.json"]


def test_current_batch_cannot_be_closed_until_worker_finishes(browser):
    run = RestoreRun.create(browser.catalog.directory, "Busy", "vbss", {1: []})
    browser._add_run_tab(run)
    page = browser._run_notebook.select()
    browser._batch_run = run
    browser._running = True
    assert not browser._close_run_tab(page)
    assert run.directory.is_dir() and page in browser._run_notebook.tabs()
    assert "Stop decoding" in browser._status.get()
    browser._batch_run = None
    browser._running = False
    assert browser._close_run_tab(page)


def test_failed_run_deletion_keeps_tab_and_reports_error(browser, monkeypatch):
    from vbsdecode import restore_browser_gui

    run = RestoreRun.create(browser.catalog.directory, "Locked", "vbss", {1: []})
    browser._add_run_tab(run)
    page = browser._run_notebook.select()
    errors = []

    def fail_delete(self, catalog_dir):
        raise OSError("Files are locked")

    monkeypatch.setattr(RestoreRun, "delete", fail_delete)
    monkeypatch.setattr(restore_browser_gui.messagebox, "showerror", lambda *args, **kwargs: errors.append(args))
    assert not browser._close_run_tab(page)
    assert page in browser._run_notebook.tabs() and run.directory.is_dir()
    assert "Files are locked" in errors[0][1]


def test_closed_run_does_not_return_when_browser_reopens(browser):
    from vbsdecode.restore_browser_gui import RestoreBrowser

    run = RestoreRun.create(browser.catalog.directory, "Removed", "vbss", {1: []})
    browser._add_run_tab(run)
    assert browser._close_run_tab(browser._run_notebook.select())
    reopened = RestoreBrowser(browser.catalog)
    reopened.root.withdraw()
    try:
        assert len(reopened._run_notebook.tabs()) == 1
        assert reopened._run_notebook.tab(0, "text") == "Default run"
        assert not list((browser.catalog.directory / "restore-runs").glob("*/run.json"))
    finally:
        reopened.root.destroy()


def test_output_scrollbars_control_both_axes(browser):
    browser.root.deiconify()
    browser._set_text(browser._output, "\n".join(f"Line {number}: " + "x" * 400 for number in range(200)))
    browser.root.update()
    assert browser._output.cget("wrap") == "none"
    assert browser._output_y_scroll.winfo_viewable()
    assert browser._output_x_scroll.winfo_viewable()
    browser.root.tk.call(browser._output_y_scroll.cget("command"), "moveto", 0.4)
    browser.root.tk.call(browser._output_x_scroll.cget("command"), "moveto", 0.3)
    browser.root.update_idletasks()
    assert browser._output.yview()[0] == pytest.approx(0.4, abs=0.01)
    assert browser._output.xview()[0] == pytest.approx(0.3, abs=0.01)


def test_detach_output_and_window_close_preserve_content_selection_and_scroll(browser):
    browser.root.deiconify()
    text = "\n".join(f"Line {number}: " + "x" * 400 for number in range(200))
    browser._set_text(browser._output, text)
    browser.root.update()
    browser._output.yview_moveto(0.4)
    browser._output.xview_moveto(0.2)
    browser._output.tag_add("sel", "4.0", "4.4")
    browser._output_detach_button.invoke()
    browser.root.update()
    window = browser._output_window
    assert window is not None and tuple(map(int, window.resizable())) == (1, 1)
    assert not browser._notebook.winfo_viewable()
    assert browser._output.get("1.0", "end-1c") == text
    assert tuple(map(str, browser._output.tag_ranges("sel"))) == ("4.0", "4.4")
    assert browser._output.yview()[0] == pytest.approx(0.4, abs=0.01)
    assert browser._output.xview()[0] == pytest.approx(0.2, abs=0.01)
    assert browser._output.cget("state") == "disabled"
    browser.root.tk.call(window.protocol("WM_DELETE_WINDOW"))
    browser.root.update()
    assert browser._output_window is None
    assert not window.winfo_exists()
    assert browser._notebook.winfo_viewable()
    assert browser._output.get("1.0", "end-1c") == text
    assert tuple(map(str, browser._output.tag_ranges("sel"))) == ("4.0", "4.4")
    assert browser._output.yview()[0] == pytest.approx(0.4, abs=0.01)
    assert browser._output.xview()[0] == pytest.approx(0.2, abs=0.01)


def test_output_continues_streaming_across_detach_and_attach(browser):
    browser.root.deiconify()
    browser.root.update()
    browser._set_text(browser._output, "Before\n")
    browser._detach_output()
    window = browser._output_window
    browser._detach_output()
    assert browser._output_window is window
    browser._events.put(("output", "Detached\n"))
    browser._poll()
    browser._output_detach_button.invoke()
    browser._events.put(("output", "Attached\n"))
    browser._poll()
    assert browser._output.get("1.0", "end-1c") == "Before\nDetached\nAttached\n"
    assert browser._output_window is None
    browser._attach_output()
    assert browser._output.get("1.0", "end-1c") == "Before\nDetached\nAttached\n"


def test_output_append_respects_manual_scroll_and_follows_bottom(browser):
    browser.root.deiconify()
    browser._set_text(browser._output, "\n".join(f"Line {number}" for number in range(200)))
    browser.root.update()
    browser._output.yview_moveto(0.3)
    top = browser._output.index("@0,0")
    browser._append_output("\nNext line")
    browser.root.update_idletasks()
    assert browser._output.index("@0,0") == top
    browser._output.see("end")
    browser._append_output("\nLatest line")
    browser.root.update_idletasks()
    assert browser._output.yview()[1] == pytest.approx(1.0)


def test_start_operation_keeps_output_detached(browser):
    browser._detach_output()
    window = browser._output_window
    browser._begin_operation("Starting")
    assert browser._output_window is window
    browser._append_output("New run\n")
    browser._attach_output()
    assert browser._output.get("1.0", "end-1c") == "New run\n"
    browser._running = False
