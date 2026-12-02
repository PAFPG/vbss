from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from ._atomic_replace import replace_file


def profile_path() -> Path:
    base = Path(os.environ.get("APPDATA") or Path.home() / ".config")
    return base / "vbss" / "profiles.json"


def load_profiles() -> dict[str, list[str]]:
    path = profile_path()
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("version") != 1:
        raise ValueError("Unsupported decoder profiles file")
    profiles = payload.get("profiles")
    if not isinstance(profiles, dict) or any(
        not isinstance(name, str)
        or not name.strip()
        or not isinstance(argv, list)
        or any(not isinstance(token, str) for token in argv)
        for name, argv in profiles.items()
    ):
        raise ValueError("Invalid decoder profiles")
    return profiles


def save_profile(name: str, argv: list[str]) -> None:
    name = name.strip()
    if not name:
        raise ValueError("Enter a profile name")
    profiles = load_profiles()
    profiles[name] = list(argv)
    path = profile_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps({"version": 1, "profiles": profiles}, indent=2) + "\n", encoding="utf-8")
    replace_file(temporary, path)


def profile_tokens(parser: argparse.ArgumentParser, argv: list[str]) -> list[str]:
    from .restore_browser import settings_argv

    try:
        parsed = parser.parse_args(argv)
    except SystemExit as exc:
        raise ValueError("Invalid options in decoder profile") from exc
    return settings_argv(parser, vars(parsed), "video", only_changes=True)
