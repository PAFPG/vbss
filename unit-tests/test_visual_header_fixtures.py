from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vbsdecode.constants import CENTER_CROP_2X_HEIGHT, CENTER_CROP_2X_WIDTH
from vbsdecode.frame_classifier import (
    FrameKind,
    classify_grid_sample,
    make_classifier_grid,
    probe_sync_full_frame,
    sample_binary_frame,
)
from vbsdecode.png_input import FrameSource, _load_frame_from_gray
from vbsdecode.sequence_analysis import (
    _analysis_bbox_from_content_bbox,
    _classify_frame_type,
    _content_bbox_from_gray,
    _fast_header_frame_kind,
)
from vbsdecode.sync_scan import detect_fast_sync_frame

_NEAR_BINARY_UNIQUE_LEVELS = 8


def _fixture_dir() -> Path:
    return Path(__file__).resolve().parent / "fixtures" / "visual-headers"


def _load_fixture_pngs() -> list[Path]:
    return sorted(_fixture_dir().glob("*.png"))


def _load_binary(path: Path) -> np.ndarray:
    gray = np.array(Image.open(path).convert("L"), dtype=np.uint8)
    unique_count = int(np.count_nonzero(np.bincount(gray.ravel())))
    if unique_count <= _NEAR_BINARY_UNIQUE_LEVELS:
        lo = int(gray.min())
        hi = int(gray.max())
        threshold = lo if lo == hi else (lo + hi) // 2
        return np.where(gray > threshold, 255, 0).astype(np.uint8)
    return np.where(gray >= 128, 255, 0).astype(np.uint8)


def _content_bbox(binary: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(binary > 0)
    if len(xs) == 0 or len(ys) == 0:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def _analysis_bbox_from_content(binary: np.ndarray) -> tuple[int, int, int, int]:
    height, width = binary.shape
    content = _content_bbox(binary)
    if content is None:
        left = max(0, (width - CENTER_CROP_2X_WIDTH) // 2)
        top = max(0, (height - CENTER_CROP_2X_HEIGHT) // 2)
        return (left, top, min(left + CENTER_CROP_2X_WIDTH, width), min(top + CENTER_CROP_2X_HEIGHT, height))

    content_left, _content_top, content_right, content_bottom = content
    target_width = round(CENTER_CROP_2X_WIDTH * (720.0 / 768.0)) if width == 720 else CENTER_CROP_2X_WIDTH
    target_height = height if height < 400 else CENTER_CROP_2X_HEIGHT
    center_x = (content_left + content_right) // 2
    left = max(0, min(center_x - target_width // 2, width - target_width))
    top = max(0, min(content_bottom - target_height, height - target_height))
    right = min(left + target_width, width)
    bottom = min(top + target_height, height)
    return (left, top, right, bottom)


def _classify_visual_header(binary: np.ndarray):
    bbox = _analysis_bbox_from_content(binary)
    grid = make_classifier_grid(bbox)
    sample = sample_binary_frame(binary, grid)
    return classify_grid_sample(sample, grid)


class _StillFrameSource(FrameSource):
    def __init__(self, gray: np.ndarray, label: str) -> None:
        self._gray = gray
        self._label = label

    def load_gray(self, n: int) -> np.ndarray:
        return self._gray

    def load_frame(self, n: int, bbox: tuple[int, int, int, int]):
        return _load_frame_from_gray(self._gray, Path(self._label), bbox, include_bitplane=False)


@pytest.mark.parametrize("fixture_path", _load_fixture_pngs(), ids=lambda path: path.name)
def test_visual_header_fixtures_are_not_classified_as_sync_or_data(fixture_path: Path):
    binary = _load_binary(fixture_path)

    probe_result = probe_sync_full_frame(binary)
    fast_sync_result = detect_fast_sync_frame(fixture_path)
    classify_result = _classify_visual_header(binary)

    assert probe_result is None, (
        f"pre-bbox sync probe misclassified visual header: {fixture_path.name} -> {probe_result.kind}"
    )
    assert fast_sync_result is None, (
        f"fast sync detection misclassified visual header: {fixture_path.name} -> {fast_sync_result.kind}"
    )
    assert classify_result.kind not in (FrameKind.DATA_4COL, FrameKind.DATA_3COL), (
        f"grid classifier misclassified visual header as data: {fixture_path.name} -> {classify_result.kind}"
    )


@pytest.mark.parametrize("fixture_path", _load_fixture_pngs(), ids=lambda path: path.name)
def test_visual_header_fixtures_are_other_in_sequence_analysis_classification(fixture_path: Path):
    gray = np.array(Image.open(fixture_path).convert("L"), dtype=np.uint8)
    source = _StillFrameSource(gray=gray, label=fixture_path.name)
    content_bbox = _content_bbox_from_gray(gray)
    assert content_bbox is not None, f"visual header fixture has no content bbox: {fixture_path.name}"
    analysis_bbox = _analysis_bbox_from_content_bbox(content_bbox, gray.shape)

    classification = _classify_frame_type(source, 0, gray=gray, analysis_bbox=analysis_bbox)

    assert classification.kind == "other", (
        f"sequence analysis misclassified visual header: {fixture_path.name} -> {classification.kind} "
        "("
        f"present={classification.present_blocks}, checksum={classification.checksum_blocks}, "
        f"row_offset={classification.row_offset})"
    )


@pytest.mark.parametrize("fixture_path", _load_fixture_pngs(), ids=lambda path: path.name)
def test_visual_header_fixtures_are_not_fast_header_sync_or_data(fixture_path: Path):
    gray = np.array(Image.open(fixture_path).convert("L"), dtype=np.uint8)
    content_bbox = _content_bbox_from_gray(gray)
    assert content_bbox is not None, f"visual header fixture has no content bbox: {fixture_path.name}"
    analysis_bbox = _analysis_bbox_from_content_bbox(content_bbox, gray.shape)

    fast_kind = _fast_header_frame_kind(gray, analysis_bbox)

    assert fast_kind not in (
        FrameKind.TRACKSYNC,
        FrameKind.ERRORSYNC,
        FrameKind.FIRSTBLOCKSYNC,
        FrameKind.DATA_4COL,
        FrameKind.DATA_3COL,
    ), f"fast header classifier misclassified visual header: {fixture_path.name} -> {fast_kind}"
