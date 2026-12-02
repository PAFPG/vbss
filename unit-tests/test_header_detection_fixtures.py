from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vbsdecode.header_decode import HeaderFrameDetection, find_best_header_frame_detection_for_still_from_source
from vbsdecode.png_input import _load_frame_from_gray


class _SingleFrameSource:
    def __init__(self, gray: np.ndarray, label: str) -> None:
        self._gray = gray
        self._label = label

    def load_gray(self, n: int) -> np.ndarray:
        return self._gray

    def label(self, n: int) -> str:
        return self._label

    def load_frame(self, n: int, bbox: tuple[int, int, int, int]):
        return _load_frame_from_gray(self._gray, Path(self._label), bbox, include_bitplane=False)


def _fixture_dir() -> Path:
    return Path(__file__).resolve().parent / "fixtures" / "header"


def _load_case_map() -> dict[str, dict[str, object]]:
    fixture_dir = _fixture_dir()
    manifest_path = fixture_dir / "header_cases.json"
    if not manifest_path.exists():
        return {}
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases = list(payload.get("cases", []))
    mapped: dict[str, dict[str, object]] = {}
    for case in cases:
        fixture = str(case.get("fixture", ""))
        mapped[Path(fixture).name] = case
    return mapped


def _load_fixture_pngs() -> list[Path]:
    fixture_dir = _fixture_dir()
    return sorted(path for path in fixture_dir.glob("*.png"))


def _detect_header(
    source: _SingleFrameSource,
    case: dict[str, object] | None,
) -> HeaderFrameDetection | None:
    detection = find_best_header_frame_detection_for_still_from_source(
        frame_nr=0,
        source=source,
        row_offsets=tuple(range(17)),
    )
    if detection is None:
        return None
    return detection


_CASE_MAP = _load_case_map()


@pytest.mark.parametrize("fixture_path", _load_fixture_pngs(), ids=lambda path: path.name)
def test_header_detection_and_read_matches_fixture_metadata(fixture_path: Path):
    gray = np.array(Image.open(fixture_path).convert("L"), dtype=np.uint8)
    source = _SingleFrameSource(gray=gray, label=fixture_path.name)
    case = _CASE_MAP.get(fixture_path.name)

    detection = _detect_header(source=source, case=case)
    assert detection is not None, f"header detection failed for {fixture_path.name}"

    if case is not None and "expected" in case:
        expected = case["expected"]
        assert detection.parsed.type_code == int(expected["type_code"])
        assert detection.parsed.type_name == str(expected["type_name"])
        assert detection.parsed.name == str(expected["name"])
