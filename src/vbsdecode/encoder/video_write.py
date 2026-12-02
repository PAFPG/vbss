from __future__ import annotations

import os
from pathlib import Path
from uuid import uuid4

from ..constants import CENTER_CROP_2X_HEIGHT, CENTER_CROP_2X_WIDTH


def _temporary_output_path(output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    while True:
        candidate = output_path.with_name(f"{output_path.stem}.writing-{uuid4().hex}{output_path.suffix}")
        if not candidate.exists():
            return candidate


def _write_video_via_opencv(
    temp_output_path: Path, frames, *, fps: float, total_frames: int | None, progress_callback
) -> None:
    import cv2
    import numpy as np

    writer = cv2.VideoWriter(
        str(temp_output_path),
        cv2.VideoWriter_fourcc(*"FFV1"),
        fps,
        (CENTER_CROP_2X_WIDTH, CENTER_CROP_2X_HEIGHT),
        False,
    )
    if not writer.isOpened():
        raise RuntimeError(f"could not open FFV1 writer for {temp_output_path}")
    try:
        for written_frames, frame in enumerate(frames, start=1):
            if frame.shape != (CENTER_CROP_2X_HEIGHT, CENTER_CROP_2X_WIDTH):
                raise ValueError(
                    f"expected frame shape {(CENTER_CROP_2X_HEIGHT, CENTER_CROP_2X_WIDTH)}, got {frame.shape}"
                )
            frame_to_write = np.ascontiguousarray(frame, dtype=np.uint8)
            writer.write(frame_to_write)
            if progress_callback is not None:
                progress_callback(written_frames, total_frames if total_frames is not None else written_frames)
    finally:
        writer.release()


def write_video(
    path: str | Path, frames, *, fps: float = 50.0, total_frames: int | None = None, progress_callback=None
) -> None:
    output_path = Path(path)
    temp_output_path = _temporary_output_path(output_path)
    try:
        _write_video_via_opencv(
            temp_output_path,
            frames,
            fps=fps,
            total_frames=total_frames,
            progress_callback=progress_callback,
        )
        os.replace(temp_output_path, output_path)
        temp_output_path = None
    finally:
        if temp_output_path is not None and temp_output_path.exists():
            temp_output_path.unlink()
