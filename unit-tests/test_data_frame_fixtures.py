from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest
from PIL import Image

from vbsdecode.block_decode import decode_frame_blocks
from vbsdecode.constants import CENTER_CROP_2X_HEIGHT, CENTER_CROP_2X_WIDTH
from vbsdecode.file_restore import _decode_rs_frame_rows, _extract_fast_frame_blocks, _fast_alignment_score
from vbsdecode.png_input import FrameLayout, _gray_to_mask, _load_frame_from_gray, refine_bbox_top_to_first_white_row

# Full-suite runs on this Windows host can drift slightly above 60 ms once the
# process has already exercised a large number of PIL/NumPy-heavy fixture tests.
MAX_DATA_FRAME_DETECTION_SECONDS = 0.08
MAX_FAST_DATA_FRAME_DETECTION_SECONDS = 0.11


def _fixture_dir() -> Path:
    return Path(__file__).resolve().parent / "fixtures" / "data-frames"


def _load_case_map() -> dict[str, dict[str, object]]:
    manifest_path = _fixture_dir() / "data_frame_cases.json"
    if not manifest_path.exists():
        return {}
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    mapped: dict[str, dict[str, object]] = {}
    for case in payload.get("cases", []):
        if not isinstance(case, dict):
            continue
        fixture = str(case.get("fixture", ""))
        mapped[Path(fixture).name] = case
    return mapped


def _load_fixture_pngs() -> list[Path]:
    return sorted(_fixture_dir().glob("*.png"))


def _detect_layout(
    gray: np.ndarray,
) -> FrameLayout:
    """Detect frame layout from a binarized data-frame image.

    Finds the leftmost non-zero column in the binarized image, steps 8 pixels
    to the left to account for the VBS left-column margin, then calls
    refine_bbox_top_to_first_white_row to find the true y0.  HEIGHT is fixed at
    CENTER_CROP_2X_HEIGHT so the refinement can shift the top without clipping.
    """
    h, w = gray.shape
    mask = _gray_to_mask(gray)
    ys, xs = np.where(mask)
    content_left = int(xs.min()) if len(xs) > 0 else 0
    tgt_w = round(CENTER_CROP_2X_WIDTH * (720.0 / 768.0)) if w == 720 else CENTER_CROP_2X_WIDTH
    seed_left = max(0, content_left - 8)
    seed_bbox = (seed_left, 0, min(seed_left + tgt_w, w), CENTER_CROP_2X_HEIGHT)
    refined_window = refine_bbox_top_to_first_white_row(gray, seed_bbox)
    left, top = refined_window[0], refined_window[1]
    return FrameLayout(
        anchor_xs=(left, left + tgt_w // 4, left + tgt_w // 2, left + 3 * tgt_w // 4),
        y0=top,
        y1=top + CENTER_CROP_2X_HEIGHT,
    )


def _layout_from_case(case: dict[str, object]) -> FrameLayout:
    return FrameLayout(
        anchor_xs=tuple(int(v) for v in case["anchor_xs"]),
        y0=int(case["y0"]),
        y1=int(case["y1"]),
    )


def _decode_window_from_layout(layout: FrameLayout) -> tuple[int, int, int, int]:
    left = layout.anchor_xs[0]
    repeat_width = (layout.anchor_xs[3] - layout.anchor_xs[0]) / 3.0
    right = int(round(layout.anchor_xs[3] + repeat_width))
    return (left, layout.y0, right, layout.y1)


def _candidate_row_offsets(case: dict[str, object] | None) -> tuple[int, ...]:
    if case is not None and "row_offset" in case:
        return (int(case["row_offset"]),)
    return tuple(range(17))


class _SingleFrameSource:
    def __init__(self, gray: np.ndarray):
        self._gray = gray

    def load_gray(self, frame_number: int) -> np.ndarray:
        return self._gray


def _decode_fixture(
    fixture_path: Path, case: dict[str, object] | None
) -> tuple[list[int], int, float, FrameLayout, int]:
    gray = np.array(Image.open(fixture_path).convert("L"), dtype=np.uint8)
    best: tuple[list[int], int, float, FrameLayout, int] | None = None
    total_elapsed = 0.0

    layout = _layout_from_case(case) if case is not None else _detect_layout(gray)

    for row_offset in _candidate_row_offsets(case):
        started = perf_counter()
        loaded = _load_frame_from_gray(
            gray,
            fixture_path,
            layout.to_analysis_bbox(),
            anchor_xs=layout.anchor_xs,
        )
        blocks = decode_frame_blocks(loaded, row_offset=row_offset)
        elapsed = perf_counter() - started
        total_elapsed += elapsed

        valid_blocks = sorted(
            {
                int(block.normalized_block_number)
                for block in blocks
                if block.normalized_header_is_expected and block.normalized_block_number is not None
            }
        )
        checksum_count = sum(
            1
            for block in blocks
            if block.normalized_header_is_expected
            and block.normalized_block_number is not None
            and block.normalized_checksum_matches
        )
        candidate = (valid_blocks, checksum_count, total_elapsed, layout, row_offset)
        if best is None:
            best = candidate
            continue
        if (len(valid_blocks), checksum_count) > (len(best[0]), best[1]):
            best = candidate

    if best is None:
        raise AssertionError(f"no data-frame decode candidates succeeded for {fixture_path.name}")
    return best


def _decode_fast_fixture(
    fixture_path: Path,
    case: dict[str, object],
) -> tuple[list[int], FrameLayout, int, tuple[int, int, int, int]]:
    gray = np.array(Image.open(fixture_path).convert("L"), dtype=np.uint8)
    layout = _layout_from_case(case)
    decode_window = _decode_window_from_layout(layout)
    source = _SingleFrameSource(gray)
    best: tuple[tuple[int, int, int, int], int, list[int]] | None = None

    for top_shift in range(5):
        rows = _decode_rs_frame_rows(source, 0, decode_window, gray=gray, top_shift=top_shift)
        score = _fast_alignment_score(rows)
        if score is None:
            continue
        block_numbers = [int(block_number) for block_number, _payload in _extract_fast_frame_blocks(rows)]
        candidate = (score, top_shift, block_numbers)
        if best is None or score > best[0] or (score == best[0] and top_shift < best[1]):
            best = candidate

    if best is None:
        raise AssertionError(f"no FAST RS blocks detected for {fixture_path.name}")

    score, top_shift, block_numbers = best
    return block_numbers, layout, top_shift, score


_CASE_MAP = _load_case_map()


@pytest.mark.parametrize("fixture_path", _load_fixture_pngs(), ids=lambda path: path.name)
def test_data_frame_detection_is_fast(fixture_path: Path, capsys: pytest.CaptureFixture[str]):
    case = _CASE_MAP.get(fixture_path.name)
    if case is not None and case.get("skip"):
        pytest.skip(str(case.get("reason", "marked skip in data_frame_cases.json")))

    if case is not None and case.get("decoder") == "fast-rs":
        started = perf_counter()
        block_numbers, layout, top_shift, score = _decode_fast_fixture(fixture_path, case)
        elapsed = perf_counter() - started

        with capsys.disabled():
            print(
                f"fast {fixture_path.name}: {elapsed * 1000.0:.3f} ms "
                f"anchor_xs={layout.anchor_xs} y0={layout.y0} y1={layout.y1} top_shift={top_shift} "
                f"blocks={block_numbers} score={score}"
            )

        assert elapsed < MAX_FAST_DATA_FRAME_DETECTION_SECONDS, (
            f"FAST data-frame detection took {elapsed:.3f}s for {fixture_path.name} "
            f"(threshold < {MAX_FAST_DATA_FRAME_DETECTION_SECONDS:.3f}s)"
        )

        expected = case["expected"]
        assert block_numbers == [int(value) for value in expected["block_numbers"]]
        assert top_shift == int(expected["top_shift"])
        assert tuple(int(value) for value in score) == tuple(int(value) for value in expected["score"])
        return

    valid_blocks, checksum_count, elapsed, layout, row_offset = _decode_fixture(fixture_path, case)

    with capsys.disabled():
        print(
            f"data {fixture_path.name}: {elapsed * 1000.0:.3f} ms "
            f"anchor_xs={layout.anchor_xs} y0={layout.y0} y1={layout.y1} row_offset={row_offset} "
            f"valid={len(valid_blocks)} checksum={checksum_count}"
        )

    assert elapsed < MAX_DATA_FRAME_DETECTION_SECONDS, (
        f"data-frame detection took {elapsed:.3f}s for {fixture_path.name} "
        f"(threshold < {MAX_DATA_FRAME_DETECTION_SECONDS:.3f}s)"
    )

    if case is not None and "expected" in case:
        expected = case["expected"]
        assert valid_blocks == [int(value) for value in expected["valid_block_numbers"]]
        assert checksum_count == int(expected["checksum_count"])
    else:
        assert valid_blocks, f"no valid blocks detected for {fixture_path.name}"
        assert checksum_count > 0, f"no checksum-valid blocks detected for {fixture_path.name}"
