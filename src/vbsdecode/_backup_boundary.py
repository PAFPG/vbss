from __future__ import annotations

import numpy as np

from .frame_classifier import probe_sync_full_frame
from .header_decode import header_marker_gate_from_source
from .png_input import FrameSource, _gray_to_mask
from .sequence_analysis import _find_header_detection_from_source
from .sync_scan import (
    FastSyncDetection,
    derive_analysis_bbox_from_array,
    detect_fast_sync_from_array,
    detect_fast_sync_from_mask,
    detect_sync_anchor_xs_from_array,
)


class NewBackupDetected(Exception):
    def __init__(self, frame_number: int) -> None:
        super().__init__(f"New backup starts at frame {frame_number}")
        self.frame_number = frame_number


class BackupBoundarySource:
    def __init__(self, source: FrameSource, first_data_frame: int) -> None:
        object.__setattr__(self, "_source", source)
        object.__setattr__(self, "_first_data_frame", first_data_frame)
        object.__setattr__(self, "_checked_frames", set())

    def __getattr__(self, name: str) -> object:
        return getattr(self._source, name)

    def __setattr__(self, name: str, value: object) -> None:
        setattr(self._source, name, value)

    def _sync(self, gray: np.ndarray) -> FastSyncDetection | None:
        is_video = bool(getattr(self._source, "supports_time_range", False))
        binary = gray if is_video else _gray_to_mask(gray)
        if probe_sync_full_frame(binary) is None:
            return None
        if is_video:
            return detect_fast_sync_from_mask(gray > 0)
        return detect_fast_sync_from_array(gray)

    def _has_new_header(self, frame_number: int, gray: np.ndarray, sync: FastSyncDetection) -> bool:
        source = self._source
        sync_frame = frame_number
        non_sync_frames = 0
        while source.has_frame(frame_number + 1):
            frame_number += 1
            next_gray = source.load_gray(frame_number)
            next_sync = self._sync(next_gray)
            if next_sync is not None:
                if next_sync.kind not in {"track", "firstblock", "backup"}:
                    return False
                sync_frame, gray, sync = frame_number, next_gray, next_sync
                continue
            non_sync_frames += 1
            bbox = derive_analysis_bbox_from_array(gray, sync_bbox=sync.bbox)
            anchors = detect_sync_anchor_xs_from_array(gray, bbox)
            previous_gray = getattr(source, "_header_search_gray", None)
            had_gray = hasattr(source, "_header_search_gray")
            try:
                source._header_search_gray = frame_number, next_gray
                if header_marker_gate_from_source(source, frame_number, bbox, anchor_xs=anchors):
                    header = _find_header_detection_from_source(source, frame_number, sync_frame, bbox)
                    if header is not None:
                        return True
            finally:
                if had_gray:
                    source._header_search_gray = previous_gray
                else:
                    delattr(source, "_header_search_gray")
            if non_sync_frames >= 8:
                return False
        return False

    def load_gray(self, frame_number: int) -> np.ndarray:
        gray = self._source.load_gray(frame_number)
        if frame_number < self._first_data_frame or frame_number in self._checked_frames:
            return gray
        self._checked_frames.add(frame_number)
        sync = self._sync(gray)
        if (
            sync is not None
            and sync.kind in {"track", "firstblock", "backup"}
            and self._has_new_header(frame_number, gray, sync)
        ):
            raise NewBackupDetected(frame_number)
        return gray
