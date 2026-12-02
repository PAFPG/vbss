from __future__ import annotations

import json
import sys
from pathlib import Path

_DISTRIBUTION_NAME = "vbss"
_DIRECT_URL_METADATA = "direct_url.json"


def _pyinstaller_databases_dir() -> Path | None:
    if not getattr(sys, "frozen", False):
        return None
    bundle_dir = getattr(sys, "_MEIPASS", None)
    if not isinstance(bundle_dir, str):
        return None
    return Path(bundle_dir) / "databases"


def _read_direct_url_text() -> str | None:
    from importlib.metadata import PackageNotFoundError, distribution

    try:
        return distribution(_DISTRIBUTION_NAME).read_text(_DIRECT_URL_METADATA)
    except PackageNotFoundError:
        return None


def _installed_project_dir() -> Path | None:
    from urllib.parse import unquote, urlparse
    from urllib.request import url2pathname

    direct_url_text = _read_direct_url_text()
    if not direct_url_text:
        return None

    try:
        direct_url = json.loads(direct_url_text)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(direct_url, dict):
        return None

    source_url = direct_url.get("url")
    if not isinstance(source_url, str):
        return None
    parsed_url = urlparse(source_url)
    if parsed_url.scheme != "file":
        return None

    url_path = f"//{parsed_url.netloc}{parsed_url.path}" if parsed_url.netloc else parsed_url.path
    return Path(url2pathname(unquote(url_path))).resolve()


def default_databases_dir() -> Path:
    pyinstaller_databases_dir = _pyinstaller_databases_dir()
    if pyinstaller_databases_dir is not None:
        return pyinstaller_databases_dir

    installed_project_dir = _installed_project_dir()
    if installed_project_dir is not None:
        databases_dir = installed_project_dir / "databases"
        if databases_dir.is_dir():
            return databases_dir

    module_path = Path(__file__).resolve()
    for parent in module_path.parents:
        databases_dir = parent / "databases"
        if (parent / "pyproject.toml").is_file() and databases_dir.is_dir():
            return databases_dir

    return module_path.parents[2] / "databases"
