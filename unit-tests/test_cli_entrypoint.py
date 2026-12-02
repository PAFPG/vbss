from __future__ import annotations

import os
import sys
from types import ModuleType, SimpleNamespace

from vbsdecode import cli_entrypoint


def test_main_relaunches_with_opencv_logging_configured(monkeypatch) -> None:
    monkeypatch.delenv("OPENCV_LOG_LEVEL", raising=False)
    monkeypatch.setenv("PYTHONPATH", "existing-path")
    monkeypatch.setattr(sys, "argv", ["vbss", "--help"])
    captured: dict[str, object] = {}

    def fake_run(command, *, env, check):
        captured["command"] = command
        captured["env"] = env
        captured["check"] = check
        return SimpleNamespace(returncode=23)

    monkeypatch.setattr(cli_entrypoint.subprocess, "run", fake_run)

    assert cli_entrypoint.main() == 23
    assert captured["command"] == [sys.executable, "-m", "vbsdecode.cli_entrypoint", "--help"]
    assert captured["check"] is False
    child_env = captured["env"]
    assert child_env["OPENCV_LOG_LEVEL"] == "ERROR"
    assert child_env["OPENBLAS_NUM_THREADS"] == "1"
    assert child_env["PYTHONPATH"].split(os.pathsep) == [
        str(cli_entrypoint.Path(cli_entrypoint.__file__).resolve().parents[1]),
        "existing-path",
    ]


def test_main_preserves_explicit_opencv_log_level(monkeypatch) -> None:
    monkeypatch.setenv("OPENCV_LOG_LEVEL", "SILENT")
    fake_cli = ModuleType("vbsdecode.cli")
    fake_cli.main = lambda: 17
    monkeypatch.setitem(sys.modules, "vbsdecode.cli", fake_cli)

    def fail_run(*_args, **_kwargs):
        raise AssertionError("explicit OPENCV_LOG_LEVEL must not spawn a child")

    monkeypatch.setattr(cli_entrypoint.subprocess, "run", fail_run)

    assert cli_entrypoint.main() == 17


def test_main_limits_openblas_before_freeze_support(monkeypatch) -> None:
    import multiprocessing

    monkeypatch.setenv("OPENCV_LOG_LEVEL", "ERROR")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "32")
    fake_cli = ModuleType("vbsdecode.cli")
    fake_cli.main = lambda: 17
    monkeypatch.setitem(sys.modules, "vbsdecode.cli", fake_cli)
    captured: list[str] = []

    def fake_freeze_support():
        captured.append(os.environ["OPENBLAS_NUM_THREADS"])

    monkeypatch.setattr(multiprocessing, "freeze_support", fake_freeze_support)

    assert cli_entrypoint.main() == 17
    assert captured == ["1"]
