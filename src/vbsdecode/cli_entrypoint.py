from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def _child_environment() -> dict[str, str]:
    env = os.environ.copy()
    env["OPENCV_LOG_LEVEL"] = "ERROR"
    src_dir = str(Path(__file__).resolve().parents[1])
    python_path = env.get("PYTHONPATH")
    env["PYTHONPATH"] = os.pathsep.join((src_dir, python_path)) if python_path else src_dir
    return env


def _child_command() -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable, *sys.argv[1:]]
    return [sys.executable, "-m", "vbsdecode.cli_entrypoint", *sys.argv[1:]]


def main() -> int:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    if "OPENCV_LOG_LEVEL" not in os.environ:
        result = subprocess.run(
            _child_command(),
            env=_child_environment(),
            check=False,
        )
        return result.returncode

    from multiprocessing import freeze_support

    freeze_support()

    from .cli import main as cli_main

    return cli_main()


if __name__ == "__main__":
    raise SystemExit(main())
