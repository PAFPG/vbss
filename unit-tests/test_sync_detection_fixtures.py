from __future__ import annotations

from pathlib import Path

import pytest

from vbsdecode.sync_scan import detect_fast_sync_frame

MAX_SYNC_DETECTION_SECONDS = 0.04


def _fixture_dir() -> Path:
    return Path(__file__).resolve().parent / "fixtures" / "sync"


def _load_fixture_pngs() -> list[Path]:
    return sorted(_fixture_dir().glob("*.png"))


@pytest.mark.parametrize(
    "fixture_name",
    [
        "errorsync_frame_0520.png",
        "VBS1-normal-errorsync.png",
    ],
)
def test_errorsync_fixture_is_classified_as_error(fixture_name: str):
    fixture_path = _fixture_dir() / fixture_name

    detection = detect_fast_sync_frame(fixture_path)

    assert detection is not None
    assert detection.kind == "error"


@pytest.mark.parametrize("fixture_path", _load_fixture_pngs(), ids=lambda path: path.name)
def test_sync_detection_is_fast(fixture_path: Path, capsys: pytest.CaptureFixture[str]):
    detection = detect_fast_sync_frame(fixture_path)
    elapsed = float("inf") if detection is None else detection.elapsed_ms / 1000.0

    with capsys.disabled():
        elapsed_ms = float("inf") if detection is None else detection.elapsed_ms
        print(f"sync {fixture_path.name}: {elapsed_ms:.3f} ms")

    assert detection is not None, f"sync detection failed for {fixture_path.name}"
    assert elapsed < MAX_SYNC_DETECTION_SECONDS, (
        f"sync detection took {elapsed:.3f}s for {fixture_path.name} (threshold < {MAX_SYNC_DETECTION_SECONDS:.3f}s)"
    )
