"""Integration tests for the optional workbench fixture under unit-tests/fixtures.

All tests in this module are marked `integration` and are automatically
skipped when the required fixture files are absent.

Covers:
- Sync frame: detect_fast_sync_from_array returns a sensible bounding box
- Header frame: cached header name and type are still detected
- Data frames: decode 18 frames for track 0 → 94/94 blocks, all 11 sectors OK
- Data frames: decoded payload SHA-256 matches the public fixture manifest
- Second track (index 1): also decodes cleanly
"""

from __future__ import annotations

import hashlib

import pytest

pytestmark = pytest.mark.integration


def _cached_decode_window(metadata: dict) -> tuple[int, int, int, int]:
    def _from_anchor_layout(entry: object, *, y0_key: str, y1_key: str) -> tuple[int, int, int, int] | None:
        if not isinstance(entry, dict):
            return None
        anchor_xs = entry.get("anchor_xs")
        y0 = entry.get(y0_key)
        y1 = entry.get(y1_key)
        if not isinstance(anchor_xs, list) or len(anchor_xs) != 4:
            return None
        if not isinstance(y0, int) or isinstance(y0, bool):
            return None
        if not isinstance(y1, int) or isinstance(y1, bool):
            return None
        repeat_width = (anchor_xs[3] - anchor_xs[0]) / 3.0
        return (int(anchor_xs[0]), y0, int(round(anchor_xs[3] + repeat_width)), y1)

    top_level_bbox = _from_anchor_layout(metadata, y0_key="approx_y0", y1_key="approx_y1")
    if top_level_bbox is not None:
        return top_level_bbox

    header = metadata.get("header")
    header_bbox = _from_anchor_layout(header, y0_key="y0", y1_key="y1")
    if header_bbox is not None:
        return header_bbox

    data_decode = metadata.get("data_decode")
    data_bbox = _from_anchor_layout(data_decode, y0_key="y0", y1_key="y1")
    if data_bbox is not None:
        return data_bbox

    raise AssertionError("cached metadata is missing a usable decode window")


# ---------------------------------------------------------------------------
# Sync-frame tests
# ---------------------------------------------------------------------------


class TestSyncFrame:
    def test_find_active_bbox_non_empty(self, integration_source, integration_sync_frame):
        from vbsdecode.sync_scan import detect_fast_sync_from_array

        result = detect_fast_sync_from_array(integration_source.load_gray(integration_sync_frame))
        assert result is not None
        bbox = result.bbox
        left, top, right, bottom = bbox
        assert right > left
        assert bottom > top

    def test_detect_fast_sync_returns_result(self, integration_source, integration_sync_frame):
        from vbsdecode.sync_scan import detect_fast_sync_from_array

        result = detect_fast_sync_from_array(integration_source.load_gray(integration_sync_frame))
        assert result is not None

    def test_sync_bbox_matches_cached(self, integration_source, integration_sync_frame, integration_metadata):
        from vbsdecode.sync_scan import detect_fast_sync_from_array

        result = detect_fast_sync_from_array(integration_source.load_gray(integration_sync_frame))
        assert result is not None
        cached = _cached_decode_window(integration_metadata)
        # Should be within ±20 pixels of the cached value
        for actual, expected in zip(result.bbox, cached, strict=True):
            assert abs(actual - expected) <= 20, f"bbox mismatch: {result.bbox} vs {cached}"


# ---------------------------------------------------------------------------
# Header-frame tests
# ---------------------------------------------------------------------------


class TestHeaderFrame:
    def test_header_name_matches_cached(
        self, integration_source, integration_header_frame, integration_sync_frame, integration_metadata
    ):
        from vbsdecode.sequence_analysis import _find_header_detection_from_source

        detection = _find_header_detection_from_source(
            source=integration_source,
            frame_nr=integration_header_frame,
            sync_frame_nr=integration_sync_frame,
            analysis_bbox=_cached_decode_window(integration_metadata),
        )
        expected_name = integration_metadata["header"]["name"]
        assert detection is not None, "no header detection found"
        assert detection.parsed.name == expected_name

    def test_header_type_is_amiga_floppy(
        self, integration_source, integration_header_frame, integration_sync_frame, integration_metadata
    ):
        from vbsdecode.sequence_analysis import _find_header_detection_from_source

        detection = _find_header_detection_from_source(
            source=integration_source,
            frame_nr=integration_header_frame,
            sync_frame_nr=integration_sync_frame,
            analysis_bbox=_cached_decode_window(integration_metadata),
        )
        assert detection is not None, "no header detection found"
        assert detection.parsed.type_code == integration_metadata["header"]["type_code"]


# ---------------------------------------------------------------------------
# Data-frame / ADF round-trip tests
# ---------------------------------------------------------------------------


def _decode_track(source, bbox, row_offset: int, start_frame: int, stride: int):
    """Decode one track from `stride` frame files and return (AssembledTrack, [DecodedSector])."""
    from vbsdecode.block_decode import decode_frame_blocks
    from vbsdecode.floppy_restore import assemble_track_from_blocks, decode_track_sectors

    all_blocks = []
    for fi in range(start_frame, start_frame + stride):
        loaded = source.load_frame(fi, bbox=bbox)
        all_blocks.extend(decode_frame_blocks(loaded.bitplane, row_offset=row_offset))

    assembled = assemble_track_from_blocks(tuple(all_blocks))
    sectors = decode_track_sectors(assembled.raw_track)
    return assembled, sectors


class TestDataFrames:
    @pytest.fixture(scope="class")
    @classmethod
    def track0_result(cls, integration_source, integration_bbox, integration_row_offset, integration_first_data_frame):
        from vbsdecode.constants import FRAMES_PER_TRACK, TRACK_REPEAT_COUNT

        stride = FRAMES_PER_TRACK * TRACK_REPEAT_COUNT
        assembled, sectors = _decode_track(
            integration_source, integration_bbox, integration_row_offset, integration_first_data_frame, stride
        )
        return assembled, sectors

    def test_all_94_blocks_present(self, track0_result):
        assembled, _ = track0_result
        assert assembled.missing_blocks == (), f"missing blocks: {assembled.missing_blocks}"

    def test_all_11_sectors_ok(self, track0_result):
        _, sectors = track0_result
        failed = [s.sector_nr for s in sectors if not s.checksum_ok]
        assert failed == [], f"sectors with bad checksum: {failed}"

    def test_payload_sha256_matches_manifest(self, track0_result, integration_track_payload_sha256):
        _, sectors = track0_result
        track_nr = sectors[0].track_nr
        payload = b"".join(s.payload for s in sectors)
        assert hashlib.sha256(payload).hexdigest() == integration_track_payload_sha256[track_nr]

    @pytest.fixture(scope="class")
    @classmethod
    def track1_result(cls, integration_source, integration_bbox, integration_row_offset, integration_first_data_frame):
        from vbsdecode.constants import FRAMES_PER_TRACK, TRACK_REPEAT_COUNT

        stride = FRAMES_PER_TRACK * TRACK_REPEAT_COUNT
        assembled, sectors = _decode_track(
            integration_source,
            integration_bbox,
            integration_row_offset,
            integration_first_data_frame + stride,  # track index 1
            stride,
        )
        return assembled, sectors

    def test_track1_sectors_ok(self, track1_result):
        _, sectors = track1_result
        failed = [s.sector_nr for s in sectors if not s.checksum_ok]
        assert failed == [], f"track1 sectors with bad checksum: {failed}"

    def test_track1_payload_sha256_matches_manifest(self, track1_result, integration_track_payload_sha256):
        _, sectors = track1_result
        track_nr = sectors[0].track_nr
        payload = b"".join(s.payload for s in sectors)
        assert hashlib.sha256(payload).hexdigest() == integration_track_payload_sha256[track_nr]
