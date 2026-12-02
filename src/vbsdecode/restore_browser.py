from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from ._atomic_replace import replace_file
from ._cli_merge_dir import _collect_merge_dir_vbss_paths, _disk_index_from_vbss_path
from ._output_paths import _VIDEO_SUFFIXES

_WORKFLOW_DESTS = frozenset(
    {
        "video_path",
        "help",
        "params_gui",
        "restore_browser",
        "gui",
        "gui_track",
        "gui_sector",
        "gui_frame",
        "gui_slot",
        "edit",
        "merge",
        "merge_dir",
        "dry_run",
        "output_dir",
        "restore_backup",
        "restore_index",
        "use_vbss",
        "scan_from",
        "scan_to",
        "restore_count",
        "split",
        "tag_dir",
    }
)


def editable_actions(parser: argparse.ArgumentParser, mode: str) -> list[argparse.Action]:
    from .cli import _VIDEO_DECODE_ONLY_OPTIONS

    return [
        action
        for action in parser._actions
        if action.option_strings
        and action.dest not in _WORKFLOW_DESTS
        and (mode == "video" or not set(action.option_strings).intersection(_VIDEO_DECODE_ONLY_OPTIONS))
    ]


def settings_argv(
    parser: argparse.ArgumentParser,
    options: dict,
    mode: str,
    *,
    for_run: bool = False,
    only_changes: bool = False,
) -> list[str]:
    tokens: list[str] = []
    for action in editable_actions(parser, mode):
        if for_run and (
            (action.dest == "dos_crc_repair_max_passes" and not options.get("verify_amiga_dos"))
            or (action.dest == "id_threshold" and not options.get("id"))
        ):
            continue
        value = options.get(action.dest, action.default)
        if only_changes and value == action.default:
            continue
        if value is None or value == argparse.SUPPRESS:
            continue
        option = action.option_strings[-1]
        if isinstance(action, argparse._StoreTrueAction):
            if value is True:
                tokens.append(option)
        elif isinstance(action, argparse._StoreFalseAction):
            if value is False:
                tokens.append(option)
        elif action.dest == "repair_blocks":
            tokens.extend((option, ",".join(value) if value else "none"))
        elif action.dest == "id_threshold":
            tokens.extend((option, f"{float(value) * 100:g}"))
        elif isinstance(value, (list, tuple)):
            tokens.extend((option, *(str(item) for item in value)))
        else:
            tokens.extend((option, str(value)))
    return tokens


def attention_status(entry: dict) -> str:
    if entry.get("decoded") is not True or entry.get("interrupted") is True:
        return "bad"
    files = entry.get("file_backup")
    if isinstance(files, dict):
        return (
            "bad"
            if any(
                type(files.get(total)) is not int or files.get(total) != files.get(restored)
                for total, restored in (("files", "recovered_files"), ("directories", "recovered_directories"))
            )
            else ""
        )
    if any(type(entry.get(key)) is not int or entry[key] > 0 for key in ("bad_sectors", "missing_sectors")):
        return "bad"
    unconfirmed = entry.get("unconfirmed_sectors")
    return "unconfirmed" if type(unconfirmed) is not int or unconfirmed > 0 else ""


def needs_attention(entry: dict) -> bool:
    return bool(attention_status(entry))


def decoder_command() -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable]
    script = Path(__file__).resolve().parents[2] / "vbss.py"
    return [sys.executable, str(script)] if script.is_file() else [sys.executable, "-m", "vbsdecode.cli"]


@dataclass
class RestoreBackup:
    number: int
    entry: dict
    dump_candidates: tuple[Path, ...] = ()
    settings: dict[str, list[str]] = field(default_factory=dict)
    dump_path: Path | None = None
    result_index: Path | None = None


class RestoreCatalog:
    def __init__(self, directory: Path, parser: argparse.ArgumentParser) -> None:
        self.index_path = directory.resolve() / "index.json"
        self.directory = self.index_path.parent
        self.parser = parser
        self.payload = json.loads(self.index_path.read_text(encoding="utf-8"))
        if not isinstance(self.payload, dict) or not isinstance(self.payload.get("backups"), list):
            raise ValueError("index.json must contain a backups list")
        self.invocation = self.payload.get("invocation") or {}
        if not isinstance(self.invocation, dict):
            raise ValueError("Invalid invocation in index.json")
        options = self.invocation.get("options") or {}
        if not isinstance(options, dict):
            raise ValueError("Invalid invocation options in index.json")
        self.has_saved_settings = bool(options)
        self.video_path: Path | None = None
        inputs = options.get("video_path", [])
        if self.payload.get("kind") == "video" and isinstance(inputs, list) and len(inputs) == 1:
            self.video_path = self._recorded_path(inputs[0])
        self.backups: list[RestoreBackup] = []
        dumps = _collect_merge_dir_vbss_paths(self.directory)
        numbers: set[int] = set()
        for entry in self.payload["backups"]:
            if not isinstance(entry, dict):
                raise ValueError("Invalid backup entry in index.json")
            number = entry.get("backup_number")
            if type(number) is not int or number < 1 or number in numbers:
                raise ValueError("Backup numbers must be unique positive integers")
            numbers.add(number)
            candidates = tuple(path for path in dumps if _disk_index_from_vbss_path(path) == number)
            recorded = entry.get("dump_path")
            if isinstance(recorded, str):
                candidates = ((self.directory / recorded).resolve(),)
            backup = RestoreBackup(number, dict(entry), candidates)
            backup.dump_path = candidates[0] if len(candidates) == 1 else None
            backup.settings = {mode: settings_argv(parser, options, mode) for mode in ("video", "vbss")}
            self.backups.append(backup)
        self._load_state()
        if self.payload.get("kind") == "video" and (self.video_path is None or not self.video_path.is_file()):
            source = self.payload.get("source")
            if (
                isinstance(source, str)
                and Path(source).name == source
                and Path(source).suffix.lower() in _VIDEO_SUFFIXES
            ):
                candidate = self.directory.parent / source
                if candidate.is_file():
                    self.video_path = candidate.resolve()

    def _recorded_path(self, value: str) -> Path:
        path = Path(value)
        base = Path(self.invocation.get("working_directory") or self.directory)
        return path.resolve() if path.is_absolute() else (base / path).resolve()

    def _load_state(self) -> None:
        path = self.directory / "restore-browser.json"
        if not path.is_file():
            return
        state = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(state, dict) or state.get("version") != 1:
            raise ValueError("Unsupported restore-browser.json")
        if isinstance(state.get("video_path"), str):
            self.video_path = Path(state["video_path"])
        for backup in self.backups:
            saved = state.get("backups", {}).get(str(backup.number), {})
            for mode, argv in saved.get("settings", {}).items():
                if mode in ("video", "vbss") and isinstance(argv, list) and all(isinstance(arg, str) for arg in argv):
                    backup.settings[mode] = self.normalize_settings(argv, mode)
            if isinstance(saved.get("dump_path"), str):
                backup.dump_path = Path(saved["dump_path"])

    def normalize_settings(self, argv: list[str], mode: str, *, for_run: bool = False) -> list[str]:
        try:
            parsed = self.parser.parse_args(argv)
        except SystemExit as exc:
            raise ValueError("Invalid saved decoder settings") from exc
        return settings_argv(self.parser, vars(parsed), mode, for_run=for_run)

    def save(self) -> None:
        state = {
            "version": 1,
            "video_path": str(self.video_path) if self.video_path is not None else None,
            "backups": {
                str(backup.number): {
                    "settings": backup.settings,
                    "dump_path": str(backup.dump_path) if backup.dump_path is not None else None,
                    "result_index": str(backup.result_index) if backup.result_index is not None else None,
                }
                for backup in self.backups
            },
        }
        path = self.directory / "restore-browser.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        replace_file(temporary, path)

    def video_range(self, backup: RestoreBackup) -> tuple[int, int]:
        original = next((entry for entry in self.payload["backups"] if entry["backup_number"] == backup.number), None)
        if original is None:
            raise ValueError("This backup is absent from the source index")
        bounds = []
        for key in ("start", "end"):
            position = original.get(key)
            if not isinstance(position, dict) or type(position.get("frame")) is not int:
                raise ValueError("This backup has no stored video frame window")
            bounds.append(position["frame"])
        first_frame, last_frame = bounds
        if first_frame < 0 or last_frame < first_frame:
            raise ValueError("This backup has an invalid video frame window")
        return first_frame, last_frame

    def command(self, backup: RestoreBackup, mode: str, output_dir: Path) -> list[str]:
        settings = self.normalize_settings(backup.settings[mode], mode, for_run=True)
        if mode == "video":
            if self.video_path is None or not self.video_path.is_file():
                raise ValueError(f"Recorded source video is unavailable: {self.video_path}")
            self.video_range(backup)
            inputs = [
                str(self.video_path),
                "--restore-backup",
                str(backup.number),
                "--restore-index",
                str(self.index_path),
            ]
        elif mode == "vbss":
            if backup.dump_path is None or not backup.dump_path.is_file():
                raise ValueError(f"No unambiguous existing .vbss dump for backup {backup.number:03d}")
            if isinstance(backup.entry.get("file_backup"), dict):
                raise ValueError("Direct .vbss reassembly is available for Floppy backups only; select Video")
            inputs = [str(backup.dump_path)]
        else:
            raise ValueError(f"Unknown run mode: {mode}")
        return [*decoder_command(), *inputs, *settings, "--output-dir", str(output_dir)]


def stop_process(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        process.terminate()
