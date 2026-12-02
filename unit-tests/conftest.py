"""Shared pytest configuration, fixtures, and markers for the vbsdecode test suite."""

from __future__ import annotations

# pyright: reportMissingImports=false
import importlib
import inspect
import json
import os
import sys
from pathlib import Path

import _pytest.pathlib as pytest_pathlib
import _pytest.tmpdir as pytest_tmpdir
import pytest

# ---------------------------------------------------------------------------
# Path setup — add src/ to sys.path so "from vbsdecode.xxx import yyy" works
# without an editable install.
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
decode_text_bytes = importlib.import_module("vbsdecode.compressed_io").decode_text_bytes

PYTEST_TEMP_ROOT = Path(os.environ.get("TEMP", str(PROJECT_ROOT))) / "vbs-pytest"
PYTEST_TEMP_ROOT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("PYTEST_DEBUG_TEMPROOT", str(PYTEST_TEMP_ROOT))
if sys.platform.startswith("win"):

    def _windows_getbasetemp(self: pytest_tmpdir.TempPathFactory) -> Path:
        if self._basetemp is not None:
            return self._basetemp

        if self._given_basetemp is not None:
            basetemp = self._given_basetemp
            if basetemp.exists():
                pytest_pathlib.rm_rf(basetemp)
            basetemp.mkdir(mode=0o755)
            basetemp = basetemp.resolve()
        else:
            from_env = os.environ.get("PYTEST_DEBUG_TEMPROOT")
            temproot = Path(from_env or pytest_tmpdir.tempfile.gettempdir()).resolve()
            user = pytest_tmpdir.get_user() or "unknown"
            rootdir = temproot.joinpath(f"pytest-of-{user}")
            try:
                rootdir.mkdir(mode=0o755, exist_ok=True)
            except OSError:
                rootdir = temproot.joinpath("pytest-of-unknown")
                rootdir.mkdir(mode=0o755, exist_ok=True)
            cleanup_kwargs = {
                "prefix": "pytest-",
                "root": rootdir,
                "keep": self._retention_count if self._retention_policy != "none" else 0,
                "lock_timeout": pytest_tmpdir.LOCK_TIMEOUT,
                "mode": 0o755,
            }
            if "register" in inspect.signature(pytest_pathlib.make_numbered_dir_with_cleanup).parameters:
                cleanup_kwargs["register"] = self._exit_stack.callback
            basetemp = pytest_pathlib.make_numbered_dir_with_cleanup(**cleanup_kwargs)

        self._basetemp = basetemp
        self._trace("new basetemp", basetemp)
        return basetemp

    def _windows_mktemp(self: pytest_tmpdir.TempPathFactory, basename: str, numbered: bool = True) -> Path:
        basename = self._ensure_relative_to_basetemp(basename)
        if not numbered:
            path = self.getbasetemp().joinpath(basename)
            path.mkdir(mode=0o755)
            return path

        path = pytest_pathlib.make_numbered_dir(
            root=self.getbasetemp(),
            prefix=basename,
            mode=0o755,
        )
        self._trace("mktemp", path)
        return path

    pytest_tmpdir.TempPathFactory.getbasetemp = _windows_getbasetemp
    pytest_tmpdir.TempPathFactory.mktemp = _windows_mktemp
    pytest_tmpdir.cleanup_dead_symlinks = lambda root: None

UNIT_TEST_FIXTURES_DIR = PROJECT_ROOT / "unit-tests" / "fixtures"
INTEGRATION_FIXTURE_DIR = UNIT_TEST_FIXTURES_DIR / "integration"
INTEGRATION_FIXTURE_VBSS = INTEGRATION_FIXTURE_DIR / "noisy-rabbit.vbss"
# The e2e clip doubles as the integration video, so the repository stores it once.
INTEGRATION_FIXTURE_VIDEO = PROJECT_ROOT / "e2e-tests" / "fixtures" / "noisy-rabbit-winuae-A1200.avi"
PUBLIC_FIXTURE_MANIFEST = PROJECT_ROOT / "fixtures-public-manifest.json"


# ---------------------------------------------------------------------------
# Custom markers
# ---------------------------------------------------------------------------


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "integration: tests that require optional assets (unit-tests/fixtures/integration, e2e-tests/fixtures)",
    )


# ---------------------------------------------------------------------------
# Session-scoped fixtures for integration tests
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def integration_metadata() -> dict:
    if not INTEGRATION_FIXTURE_VBSS.exists():
        pytest.skip("integration fixture .vbss not found under unit-tests/fixtures/integration")

    with INTEGRATION_FIXTURE_VBSS.open("rb") as fh:
        loaded = json.loads(decode_text_bytes(fh.read()))

    geo = loaded.get("video_geometry")
    if not isinstance(geo, dict):
        pytest.skip("integration fixture .vbss has no video_geometry")

    return {
        "first_data_frame": loaded.get("first_data_frame"),
        "header_frame": geo.get("header_frame"),
        "sync_frames": geo.get("sync_frames", []),
        "data_decode": {
            "start_frame": geo.get("first_data_frame"),
            "anchor_xs": geo.get("anchor_xs"),
            "y0": geo.get("data_decode_y0"),
            "y1": geo.get("data_decode_y1"),
            "row_offset": geo.get("row_offset", 0),
        },
        "header": {
            "name": loaded.get("backup_label"),
            "type_code": geo.get("header_type_code"),
        },
    }


@pytest.fixture(scope="session")
def integration_fixture_dir(integration_metadata) -> Path:
    if not INTEGRATION_FIXTURE_DIR.exists():
        pytest.skip("integration fixture directory not found under unit-tests/fixtures/integration")
    return INTEGRATION_FIXTURE_DIR


@pytest.fixture(scope="session")
def integration_source(integration_metadata):
    if not INTEGRATION_FIXTURE_VIDEO.exists():
        pytest.skip("integration fixture video not found under unit-tests/fixtures/integration")

    try:
        from vbsdecode.png_input import VideoFileSource

        source = VideoFileSource(INTEGRATION_FIXTURE_VIDEO)
        anchor_xs = integration_metadata.get("data_decode", {}).get("anchor_xs")
        if isinstance(anchor_xs, list) and len(anchor_xs) == 4:
            source.set_sync_anchor_xs(tuple(int(value) for value in anchor_xs))
    except Exception as exc:
        pytest.skip(f"cannot open integration fixture video ({exc})")

    try:
        yield source
    finally:
        source.close()


@pytest.fixture(scope="session")
def integration_track_payload_sha256() -> dict[int, str]:
    manifest = json.loads(PUBLIC_FIXTURE_MANIFEST.read_text(encoding="utf-8"))
    track_hashes = manifest["expectations"]["unit_integration_track_payload_sha256"]
    return {int(track_nr): str(payload_hash) for track_nr, payload_hash in track_hashes.items()}


@pytest.fixture(scope="session")
def integration_bbox(integration_metadata) -> tuple[int, int, int, int]:
    dd = integration_metadata["data_decode"]
    anchor_xs = dd["anchor_xs"]
    y0 = int(dd["y0"])
    y1 = int(dd["y1"])
    repeat_width = (anchor_xs[3] - anchor_xs[0]) / 3.0
    return (int(anchor_xs[0]), y0, int(round(anchor_xs[3] + repeat_width)), y1)


@pytest.fixture(scope="session")
def integration_row_offset(integration_metadata) -> int:
    return integration_metadata["data_decode"]["row_offset"]


@pytest.fixture(scope="session")
def integration_first_data_frame(integration_metadata) -> int:
    if "first_data_frame" in integration_metadata:
        return int(integration_metadata["first_data_frame"])
    return int(integration_metadata["data_decode"]["start_frame"])


@pytest.fixture(scope="session")
def integration_sync_frame(integration_metadata) -> int:
    return integration_metadata["sync_frames"][-1]


@pytest.fixture(scope="session")
def integration_header_frame(integration_metadata) -> int:
    return integration_metadata["header_frame"]
