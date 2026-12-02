"""Prefetching video frame loader with parallel classification.

Overlaps video I/O with frame processing by reading ahead in a background
thread.  Binary frames are cached so re-access is free.  A thread pool
enables parallel classification of prefetched frames.

Threading model
---------------
OpenCV video decode (``cv2.VideoCapture.read``) and NumPy array ops both
release the GIL, so ``threading`` gives real CPU parallelism here.

Pipeline for ``classify_batch``::

    Reader thread              ThreadPool (N workers)
    ─────────────              ─────────────────────
    load_gray(0) ──┐
                   ├→ cache ──→ classify(0)
    load_gray(1) ──┤
                   ├→ cache ──→ classify(1)
    load_gray(2) ──┤
                   └→ cache ──→ classify(2)

The reader is the **only** thread touching ``cv2.VideoCapture``, serialized
by a lock.  Workers receive NumPy arrays directly — zero-copy, no pickle.

Why threads and not processes?
  - cv2 and NumPy release the GIL ⇒ threads give real CPU parallelism.
  - No serialization cost for large arrays (shared memory by default).
  - Single ``VideoCapture`` handle stays in one process.

Cache
-----
Every loaded binary frame is stored in a bounded LRU cache keyed by frame
number.  The cache is thread-safe and shared between the reader thread,
classification workers, and the main consumer.  When ``scan_sequence_start``
re-reads a previously scanned frame (e.g. ``sync_gray``), the lookup is
free.

Early stop
----------
``classify_batch`` eagerly harvests completed results from the front of the
submission queue.  As soon as the caller's ``stop_when`` predicate returns
``True``, no further frames are submitted and the prefetch reader is
cancelled.  Already in-flight workers finish, but the total overshoot is
bounded by ``n_workers`` frames.
"""

from __future__ import annotations

import threading
from collections import OrderedDict, deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from queue import Full, Queue
from typing import TypeVar

import numpy as np

T = TypeVar("T")

# Sentinel object pushed into the prefetch buffer to signal end-of-stream.
# Using a unique object avoids any chance of confusion with frame data.
_END = object()


# ---------------------------------------------------------------------------
# Binary frame cache  (thread-safe, bounded LRU)
# ---------------------------------------------------------------------------


class BinaryFrameCache:
    """Thread-safe LRU cache for binarized video frames.

    Stores ``np.ndarray`` frames keyed by integer frame number.  When the
    cache exceeds *max_size* entries, the least-recently-used frame is
    evicted automatically.

    All public methods acquire an internal lock — safe to call from the
    reader thread, worker threads, and the main consumer simultaneously.
    """

    def __init__(self, max_size: int = 128) -> None:
        self._max_size = max_size
        # OrderedDict preserves insertion order; move_to_end() makes
        # it an efficient LRU structure.
        self._store: OrderedDict[int, np.ndarray] = OrderedDict()
        self._lock = threading.Lock()

    # -- lookup --

    def get(self, frame_nr: int) -> np.ndarray | None:
        """Return the cached frame or ``None``.  Promotes to most-recent."""
        with self._lock:
            if frame_nr not in self._store:
                return None
            # Touch: move to end so LRU eviction skips this frame.
            self._store.move_to_end(frame_nr)
            return self._store[frame_nr]

    def __contains__(self, frame_nr: int) -> bool:
        """Check if *frame_nr* is in cache (no LRU promotion)."""
        with self._lock:
            return frame_nr in self._store

    # -- mutation --

    def put(self, frame_nr: int, binary: np.ndarray) -> None:
        """Insert or update *frame_nr*.  Evicts oldest entries if over capacity."""
        with self._lock:
            if frame_nr in self._store:
                # Already present — just refresh its LRU position.
                self._store.move_to_end(frame_nr)
            self._store[frame_nr] = binary
            # Evict oldest entries until back within budget.
            while len(self._store) > self._max_size:
                self._store.popitem(last=False)

    def discard(self, frame_nr: int) -> None:
        """Remove *frame_nr* from cache if present (no error if missing)."""
        with self._lock:
            self._store.pop(frame_nr, None)

    def clear(self) -> None:
        """Drop all cached frames."""
        with self._lock:
            self._store.clear()

    # -- inspection --

    @property
    def size(self) -> int:
        """Number of frames currently cached."""
        with self._lock:
            return len(self._store)


# ---------------------------------------------------------------------------
# Frame loader  — prefetch + cache + parallel classify
# ---------------------------------------------------------------------------


class FrameLoader:
    """Prefetching frame loader with binary frame cache.

    Wraps any object that implements the ``FrameSource`` protocol
    (specifically ``load_gray(frame_nr: int) -> np.ndarray``).

    Features
    --------
    * **Background prefetch** — ``iter_frames()`` reads ahead in a daemon
      thread so that video I/O overlaps with frame processing.
    * **Binary frame cache** — every loaded frame is stored so that
    re-access (e.g. the sync-frame re-read in ``scan_sequence_start``)
      costs zero I/O.
    * **Parallel classification** — ``classify_batch()`` dispatches frames
      to a ``ThreadPoolExecutor`` and collects results in frame order, with
      optional early-stop predicate.

    Parameters
    ----------
    source
        Any object with ``load_gray(int) -> np.ndarray``.  Typically a
        ``VideoFileSource`` or ``PngDirectorySource``.
    prefetch_ahead
        How many frames the background reader may buffer before blocking.
        Higher = more overlap, but also more memory.  8–16 is a good
        default for 768×576 VBS frames (~440 KB each = ~7 MB at 16).
    cache_size
        Maximum number of binary frames to keep in the LRU cache.
        128 ≈ 56 MB for PAL frames — covers a full VBS track repeat.
    """

    def __init__(
        self,
        source,
        *,
        prefetch_ahead: int = 8,
        cache_size: int = 128,
    ) -> None:
        self._source = source
        self._prefetch_ahead = max(1, prefetch_ahead)
        self._cache = BinaryFrameCache(max_size=cache_size)

        # Serializes all source.load_gray() calls.  cv2.VideoCapture
        # is NOT thread-safe — only one thread may read at a time.
        self._read_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Single-frame access  (cached, on-demand)
    # ------------------------------------------------------------------

    def get_binary(self, frame_nr: int) -> np.ndarray:
        """Return binarized frame *frame_nr* from cache, or load on demand.

        If the frame was previously loaded (by prefetch or an earlier call),
        it is returned from cache with no I/O.  Otherwise a synchronous
        ``source.load_gray`` is performed under the read lock.
        """
        cached = self._cache.get(frame_nr)
        if cached is not None:
            return cached
        return self._load_and_cache(frame_nr)

    def load_gray(self, frame_nr: int) -> np.ndarray:
        """Alias for :meth:`get_binary` — drop-in for ``FrameSource.load_gray``.

        Allows code that currently calls ``source.load_gray(n)`` to switch
        to ``loader.load_gray(n)`` with zero other changes.
        """
        return self.get_binary(frame_nr)

    # ------------------------------------------------------------------
    # Prefetched iteration
    # ------------------------------------------------------------------

    def iter_frames(
        self,
        frame_numbers: Sequence[int],
    ) -> Iterator[tuple[int, np.ndarray]]:
        """Yield ``(frame_nr, binary)`` with background prefetching.

        A daemon thread reads up to *prefetch_ahead* frames ahead of the
        consumer.  When processing is faster than video decode the consumer
        never waits; when the consumer is slower, the reader blocks on the
        bounded buffer.

        **Early stop** — break out of the loop at any time.  The background
        reader is cancelled via ``threading.Event`` and joined within 2 s.

        **Error propagation** — if ``source.load_gray`` raises inside the
        reader thread, the exception is re-raised in the consumer thread.

        Example::

            for nr, binary in loader.iter_frames(range(1000)):
                result = classify(binary)
                if found_header:
                    break  # reader stops automatically
        """
        if not frame_numbers:
            return

        # Bounded buffer: reader blocks when prefetch_ahead items are queued.
        buffer: Queue = Queue(maxsize=self._prefetch_ahead)
        cancel = threading.Event()

        # Box for capturing a reader-thread exception (at most one).
        reader_error: list[BaseException] = []

        def _reader_loop() -> None:
            """Read frames sequentially, push (frame_nr, binary) into buffer."""
            try:
                for nr in frame_numbers:
                    if cancel.is_set():
                        return
                    binary = self._load_and_cache(nr)
                    # Push into buffer.  If buffer is full, retry with timeout
                    # so that we notice a cancel signal promptly.
                    _put_or_cancel(buffer, (nr, binary), cancel)
            except BaseException as exc:
                reader_error.append(exc)
            finally:
                # Always push the end sentinel so the consumer doesn't hang.
                _put_sentinel(buffer, cancel)

        thread = threading.Thread(
            target=_reader_loop,
            name="frame-prefetch",
            daemon=True,
        )
        thread.start()

        try:
            while True:
                item = buffer.get()
                if item is _END:
                    # Reader finished.  Propagate any error that killed it.
                    if reader_error:
                        raise reader_error[0]
                    return
                yield item
        finally:
            # Signal the reader to stop (if the consumer broke out early).
            cancel.set()
            thread.join(timeout=2.0)

    # ------------------------------------------------------------------
    # Parallel batch classification
    # ------------------------------------------------------------------

    def classify_batch(
        self,
        frame_numbers: Sequence[int],
        classify_fn: Callable[[int, np.ndarray], T],
        *,
        stop_when: Callable[[T], bool] | None = None,
        n_workers: int = 4,
    ) -> list[tuple[int, np.ndarray, T]]:
        """Load + classify frames with prefetch and parallel workers.

        Frames are read sequentially in a background thread (video decode
        constraint) and dispatched to a ``ThreadPoolExecutor`` for
        classification.  Results are collected **in frame order**.

        When *stop_when* returns ``True`` for a result, no further frames
        are submitted and the prefetch reader is cancelled.  Already
        in-flight workers run to completion so their results are included.

        Parameters
        ----------
        frame_numbers
            Frame numbers to process, in order.
        classify_fn
            ``(frame_nr, binary_array) -> result``.
            Called from worker threads — must be reentrant and thread-safe.
        stop_when
            Optional early-stop predicate applied to each classification
            result as it becomes available (in frame order).
        n_workers
            Thread pool size for classification.  2–4 usually suffices:
            classification (~2 ms) is much faster than video decode (~6 ms).

        Returns
        -------
        List of ``(frame_nr, binary, result)`` in frame order.
        Includes everything up to and including the stop-triggering frame,
        plus any frames already in-flight when the stop was signalled.
        """
        if not frame_numbers:
            return []

        results: list[tuple[int, np.ndarray, T]] = []

        # FIFO of submitted-but-not-yet-collected classification futures.
        # We drain from the front to preserve frame order.
        pending: deque[tuple[int, np.ndarray, Future[T]]] = deque()
        stopped = False

        with ThreadPoolExecutor(
            max_workers=n_workers,
            thread_name_prefix="classify",
        ) as pool:
            prefetch_gen = self.iter_frames(frame_numbers)
            max_pending = max(1, n_workers * 2)
            try:
                for nr, binary in prefetch_gen:
                    if stopped:
                        break

                    # Submit classification to the worker pool.
                    future = pool.submit(classify_fn, nr, binary)
                    pending.append((nr, binary, future))

                    # Eagerly harvest completed front-of-queue results
                    # so that stop_when fires as early as possible.
                    stopped = _harvest_completed(pending, results, stop_when)
                    while not stopped and len(pending) >= max_pending:
                        pending[0][2].result()
                        stopped = _harvest_completed(pending, results, stop_when)
            finally:
                # Close the prefetch generator — signals reader thread to stop.
                prefetch_gen.close()

            # Drain any remaining in-flight futures (in frame order).
            _drain_remaining(pending, results)

        return results

    # ------------------------------------------------------------------
    # Cache access
    # ------------------------------------------------------------------

    @property
    def cache(self) -> BinaryFrameCache:
        """Direct access to the binary frame cache."""
        return self._cache

    @property
    def source(self):
        """The underlying ``FrameSource`` object."""
        return self._source

    def close(self) -> None:
        """Release all cached frames."""
        self._cache.clear()

    # ------------------------------------------------------------------
    # Private: load + binarize under lock
    # ------------------------------------------------------------------

    def _load_and_cache(self, frame_nr: int) -> np.ndarray:
        """Load a single frame with double-checked cache lookup.

        The read lock serializes ``source.load_gray()`` calls — only one
        thread may touch the video file at a time.  The cache check is
        repeated inside the lock to avoid redundant loads when multiple
        threads request the same frame simultaneously.
        """
        # Fast path: already in cache (no lock needed for a read).
        cached = self._cache.get(frame_nr)
        if cached is not None:
            return cached

        # Slow path: acquire read lock, load from source.
        with self._read_lock:
            # Double-check after acquiring lock — another thread may have
            # loaded this frame while we were waiting.
            cached = self._cache.get(frame_nr)
            if cached is not None:
                return cached
            binary = self._source.load_gray(frame_nr)

        # Store outside the lock — put() has its own lock.
        self._cache.put(frame_nr, binary)
        return binary


# ---------------------------------------------------------------------------
# Private helpers  (module-level, stateless)
# ---------------------------------------------------------------------------


def _put_or_cancel(
    queue: Queue,
    item: object,
    cancel: threading.Event,
    timeout: float = 0.2,
) -> None:
    """Put *item* into *queue*, retrying until success or *cancel* is set.

    Uses a short timeout on each attempt so that the reader thread notices
    a cancellation signal promptly even when the buffer is full.
    """
    while not cancel.is_set():
        try:
            queue.put(item, timeout=timeout)
            return
        except Full:
            continue


def _put_sentinel(
    queue: Queue,
    cancel: threading.Event,
    timeout: float = 2.0,
) -> None:
    """Push the end-of-stream sentinel into *queue*.

    Best-effort: if the queue is full for *timeout* seconds (consumer
    abandoned us), we give up — the consumer either already exited or
    will notice the cancel event.
    """
    with suppress(Full):
        queue.put(_END, timeout=timeout)


def _harvest_completed(
    pending: deque[tuple[int, np.ndarray, Future[T]]],
    results: list[tuple[int, np.ndarray, T]],
    stop_when: Callable[[T], bool] | None,
) -> bool:
    """Move finished futures from the front of *pending* into *results*.

    Preserves frame order: only pops from the front (oldest submitted
    first).  Stops and returns ``True`` when *stop_when* fires.
    """
    while pending and pending[0][2].done():
        nr, binary, future = pending.popleft()
        result = future.result()
        results.append((nr, binary, result))
        if stop_when is not None and stop_when(result):
            return True
    return False


def _drain_remaining(
    pending: deque[tuple[int, np.ndarray, Future[T]]],
    results: list[tuple[int, np.ndarray, T]],
) -> None:
    """Wait for and collect all remaining in-flight futures (in order).

    Called after the submission loop ends (either all frames submitted
    or early-stop triggered).  We must wait for every submitted future
    to prevent dangling threads in the pool.
    """
    while pending:
        nr, binary, future = pending.popleft()
        result = future.result()
        results.append((nr, binary, result))
