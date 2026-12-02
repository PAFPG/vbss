from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT_SUFFIX = ".exe" if os.name == "nt" else ""
_CONSOLE_SCRIPT_DIR = Path(sys.executable).resolve().parent


@pytest.mark.parametrize(
    ("command", "expected_text"),
    (
        ((sys.executable, str(_REPO_ROOT / "vbss.py"), "--help"), "Video Backup System Salvager"),
        ((str(_CONSOLE_SCRIPT_DIR / f"vbss{_SCRIPT_SUFFIX}"), "--help"), "Video Backup System Salvager"),
        ((str(_CONSOLE_SCRIPT_DIR / f"vbse{_SCRIPT_SUFFIX}"), "--help"), "usage:"),
        ((str(_CONSOLE_SCRIPT_DIR / f"adfid{_SCRIPT_SUFFIX}"), "--help"), "usage:"),
    ),
)
def test_cli_help_process_smoke(command: tuple[str, ...], expected_text: str) -> None:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"

    result = subprocess.run(
        command,
        cwd=_REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert expected_text in result.stdout
