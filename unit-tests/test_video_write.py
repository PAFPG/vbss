from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from vbsdecode.constants import CENTER_CROP_2X_HEIGHT, CENTER_CROP_2X_WIDTH
from vbsdecode.encoder.video_write import write_video


def _frame() -> np.ndarray:
    return np.zeros((CENTER_CROP_2X_HEIGHT, CENTER_CROP_2X_WIDTH), dtype=np.uint8)


def test_write_video_replaces_final_path_from_temp_file(tmp_path, monkeypatch):
    output_path = tmp_path / "out.mkv"
    output_path.write_bytes(b"old")
    opened_paths: list[Path] = []

    class FakeWriter:
        def __init__(self, path: str, _fourcc: int, _fps: float, _size: tuple[int, int], _is_color: bool) -> None:
            self.path = Path(path)
            self.path.write_bytes(b"")
            opened_paths.append(self.path)

        def isOpened(self) -> bool:
            return True

        def write(self, frame: np.ndarray) -> None:
            assert frame.shape == (CENTER_CROP_2X_HEIGHT, CENTER_CROP_2X_WIDTH)
            self.path.write_bytes(self.path.read_bytes() + b"frame")

        def release(self) -> None:
            pass

    fake_cv2 = SimpleNamespace(
        VideoWriter=FakeWriter,
        VideoWriter_fourcc=lambda *args: 0,
    )
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    write_video(output_path, [_frame(), _frame()], fps=50.0)

    assert output_path.exists()
    assert output_path.read_bytes() == b"frameframe"
    assert len(opened_paths) == 1
    assert opened_paths[0] != output_path
    assert not opened_paths[0].exists()


def test_write_video_cleans_temp_file_when_write_fails(tmp_path, monkeypatch):
    output_path = tmp_path / "out.mkv"
    output_path.write_bytes(b"original")
    opened_paths: list[Path] = []

    class FakeWriter:
        def __init__(self, path: str, _fourcc: int, _fps: float, _size: tuple[int, int], _is_color: bool) -> None:
            self.path = Path(path)
            self.path.write_bytes(b"")
            self.calls = 0
            opened_paths.append(self.path)

        def isOpened(self) -> bool:
            return True

        def write(self, frame: np.ndarray) -> None:
            assert frame.shape == (CENTER_CROP_2X_HEIGHT, CENTER_CROP_2X_WIDTH)
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("boom")
            self.path.write_bytes(self.path.read_bytes() + b"frame")

        def release(self) -> None:
            pass

    fake_cv2 = SimpleNamespace(
        VideoWriter=FakeWriter,
        VideoWriter_fourcc=lambda *args: 0,
    )
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    try:
        write_video(output_path, [_frame(), _frame()], fps=50.0)
    except RuntimeError as exc:
        assert str(exc) == "boom"
    else:
        raise AssertionError("expected write_video to propagate the writer failure")

    assert output_path.read_bytes() == b"original"
    assert len(opened_paths) == 1
    assert not opened_paths[0].exists()


def test_write_video_uses_ffv1_grayscale_writer(tmp_path, monkeypatch):
    output_path = tmp_path / "out.mkv"
    writer_args: dict[str, object] = {}

    class FakeWriter:
        def __init__(self, path: str, fourcc: int, fps: float, size: tuple[int, int], is_color: bool) -> None:
            writer_args["path"] = Path(path)
            writer_args["fourcc"] = fourcc
            writer_args["fps"] = fps
            writer_args["size"] = size
            writer_args["is_color"] = is_color
            Path(path).write_bytes(b"")

        def isOpened(self) -> bool:
            return True

        def write(self, frame: np.ndarray) -> None:
            assert frame.shape == (CENTER_CROP_2X_HEIGHT, CENTER_CROP_2X_WIDTH)

        def release(self) -> None:
            pass

    fake_cv2 = SimpleNamespace(
        VideoWriter=FakeWriter,
        VideoWriter_fourcc=lambda *args: args,
    )
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    write_video(output_path, [_frame()], fps=25.0)

    assert writer_args["path"] != output_path
    assert writer_args["fourcc"] == ("F", "F", "V", "1")
    assert writer_args["fps"] == 25.0
    assert writer_args["size"] == (CENTER_CROP_2X_WIDTH, CENTER_CROP_2X_HEIGHT)
    assert writer_args["is_color"] is False
