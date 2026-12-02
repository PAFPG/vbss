from __future__ import annotations

import signal
import threading
from contextlib import contextmanager
from dataclasses import dataclass

try:
    import msvcrt
except ImportError:  # pragma: no cover - non-Windows fallback
    msvcrt = None


@dataclass(frozen=True)
class CancelRequest:
    source: str
    key_label: str


class DecodeCancelled(Exception):
    def __init__(self, request: CancelRequest, *, stage: str, frame_number: int | None = None) -> None:
        self.request = request
        self.stage = stage
        self.frame_number = frame_number
        super().__init__(self.message)

    @property
    def message(self) -> str:
        location = f" at frame {self.frame_number}" if self.frame_number is not None else ""
        return f"Cancelled by user ({self.request.key_label}) during {self.stage}{location}"


class _CancellationController:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._depth = 0
        self._pending: CancelRequest | None = None
        self._previous_sigint_handler = None

    def _set_pending(self, request: CancelRequest) -> None:
        with self._lock:
            if self._pending is None:
                self._pending = request

    def _handle_sigint(self, _signum, _frame) -> None:
        self._set_pending(CancelRequest(source="sigint", key_label="Ctrl+C"))

    def activate(self) -> None:
        with self._lock:
            self._depth += 1
            if self._depth != 1:
                return
            self._pending = None
            self._previous_sigint_handler = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, self._handle_sigint)

    def deactivate(self) -> None:
        with self._lock:
            if self._depth == 0:
                return
            self._depth -= 1
            if self._depth != 0:
                return
            previous = self._previous_sigint_handler
            self._previous_sigint_handler = None
            self._pending = None
        if previous is not None:
            signal.signal(signal.SIGINT, previous)

    def poll(self) -> None:
        if msvcrt is None:
            return
        while msvcrt.kbhit():
            key = msvcrt.getwch()
            if key in ("\x00", "\xe0"):
                if msvcrt.kbhit():
                    msvcrt.getwch()
                continue
            if key == "\x1b":
                self._set_pending(CancelRequest(source="keyboard", key_label="Esc"))
                return
            if key == "\x04":
                self._set_pending(CancelRequest(source="keyboard", key_label="Ctrl+D"))
                return

    def raise_if_cancelled(self, *, stage: str, frame_number: int | None = None) -> None:
        self.poll()
        with self._lock:
            pending = self._pending
        if pending is not None:
            raise DecodeCancelled(pending, stage=stage, frame_number=frame_number)


_CONTROLLER = _CancellationController()


@contextmanager
def cancellation_scope():
    _CONTROLLER.activate()
    try:
        yield
    finally:
        _CONTROLLER.deactivate()


def raise_if_cancelled(*, stage: str, frame_number: int | None = None) -> None:
    _CONTROLLER.raise_if_cancelled(stage=stage, frame_number=frame_number)
