"""Tests for the prefetching frame loader (frame_loader.py).

Tests cover:
  - BinaryFrameCache: LRU eviction, thread safety, basic operations.
  - FrameLoader.get_binary / load_gray: caching, no duplicate loads.
  - FrameLoader.iter_frames: prefetch correctness, early break, errors.
  - FrameLoader.classify_batch: parallel classification, early stop,
    frame ordering, caching side-effects.
"""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from vbsdecode.frame_loader import BinaryFrameCache, FrameLoader

# ---------------------------------------------------------------------------
# Mock source
# ---------------------------------------------------------------------------


class _MockSource:
    """Simulates a FrameSource with deterministic frames and optional delay.

    Each frame is a ``(height, width)`` uint8 array with a recognizable
    fingerprint: ``frame[0, 0] = frame_nr % 256``.

    ``load_calls`` records every frame number passed to ``load_gray`` —
    useful for verifying that caching prevents redundant loads.
    """

    def __init__(
        self,
        n_frames: int = 100,
        width: int = 768,
        height: int = 576,
        load_delay: float = 0.0,
    ) -> None:
        self._n = n_frames
        self._w = width
        self._h = height
        self._delay = load_delay
        # Thread-safe recording of every load_gray invocation.
        self._lock = threading.Lock()
        self.load_calls: list[int] = []

    def load_gray(self, n: int) -> np.ndarray:
        """Return a deterministic binary frame for frame *n*."""
        if n < 0 or n >= self._n:
            raise ValueError(f"frame {n} out of range [0, {self._n})")
        if self._delay > 0:
            time.sleep(self._delay)
        with self._lock:
            self.load_calls.append(n)
        # Deterministic frame content: fingerprint in the first pixel.
        frame = np.zeros((self._h, self._w), dtype=np.uint8)
        frame[0, 0] = n % 256
        return frame

    def frame_numbers(self) -> list[int]:
        return list(range(self._n))


class _FailingSource:
    """Source that raises on a specific frame number (for error-propagation tests)."""

    def __init__(self, fail_at: int) -> None:
        self._fail_at = fail_at

    def load_gray(self, n: int) -> np.ndarray:
        if n == self._fail_at:
            raise RuntimeError(f"simulated read error on frame {n}")
        return np.zeros((100, 100), dtype=np.uint8)


# ===========================================================================
# BinaryFrameCache tests
# ===========================================================================


class TestBinaryFrameCache:
    """Unit tests for the thread-safe LRU cache."""

    def test_get_missing_returns_none(self) -> None:
        cache = BinaryFrameCache(max_size=4)
        assert cache.get(42) is None

    def test_put_and_get_returns_same_array(self) -> None:
        cache = BinaryFrameCache(max_size=4)
        arr = np.zeros((10, 10), dtype=np.uint8)
        cache.put(5, arr)
        assert cache.get(5) is arr

    def test_contains(self) -> None:
        cache = BinaryFrameCache(max_size=4)
        cache.put(7, np.zeros((2, 2), dtype=np.uint8))
        assert 7 in cache
        assert 99 not in cache

    def test_lru_eviction_drops_oldest(self) -> None:
        """When capacity is exceeded, the least-recently-used entries go first."""
        cache = BinaryFrameCache(max_size=3)
        for i in range(5):
            cache.put(i, np.zeros((2, 2), dtype=np.uint8))
        # Frames 0 and 1 should have been evicted.
        assert 0 not in cache
        assert 1 not in cache
        # Frames 2, 3, 4 survive.
        assert 2 in cache
        assert 3 in cache
        assert 4 in cache

    def test_access_promotes_to_most_recent(self) -> None:
        """Accessing a frame should prevent it from being evicted next."""
        cache = BinaryFrameCache(max_size=3)
        for i in range(3):
            cache.put(i, np.zeros((2, 2), dtype=np.uint8))
        # Access frame 0 → promotes it; frame 1 is now oldest.
        cache.get(0)
        # Insert frame 3 → evicts frame 1 (oldest after promotion).
        cache.put(3, np.zeros((2, 2), dtype=np.uint8))
        assert 0 in cache
        assert 1 not in cache
        assert 2 in cache
        assert 3 in cache

    def test_put_existing_updates_value(self) -> None:
        cache = BinaryFrameCache(max_size=4)
        old = np.zeros((2, 2), dtype=np.uint8)
        new = np.ones((2, 2), dtype=np.uint8)
        cache.put(1, old)
        cache.put(1, new)
        assert cache.get(1) is new
        assert cache.size == 1

    def test_discard(self) -> None:
        cache = BinaryFrameCache(max_size=4)
        cache.put(5, np.zeros((2, 2), dtype=np.uint8))
        cache.discard(5)
        assert 5 not in cache
        # Discarding a missing key is a no-op.
        cache.discard(999)

    def test_clear(self) -> None:
        cache = BinaryFrameCache(max_size=10)
        for i in range(5):
            cache.put(i, np.zeros((2, 2), dtype=np.uint8))
        cache.clear()
        assert cache.size == 0

    def test_size(self) -> None:
        cache = BinaryFrameCache(max_size=10)
        assert cache.size == 0
        for i in range(5):
            cache.put(i, np.zeros((2, 2), dtype=np.uint8))
        assert cache.size == 5

    def test_concurrent_put_and_get(self) -> None:
        """Hammer the cache from multiple threads to verify lock safety."""
        cache = BinaryFrameCache(max_size=50)
        errors: list[Exception] = []

        def worker(start: int) -> None:
            try:
                for i in range(start, start + 100):
                    cache.put(i, np.zeros((4, 4), dtype=np.uint8))
                    cache.get(i)
                    cache.get(i - 1)
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(t * 100,)) for t in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors, f"cache errors: {errors}"


# ===========================================================================
# FrameLoader.get_binary / load_gray tests
# ===========================================================================


class TestGetBinary:
    """Tests for single-frame cached access."""

    def test_loads_from_source(self) -> None:
        source = _MockSource(n_frames=10)
        loader = FrameLoader(source, cache_size=16)
        binary = loader.get_binary(3)
        # Fingerprint check.
        assert binary[0, 0] == 3
        assert source.load_calls == [3]

    def test_second_call_returns_cached(self) -> None:
        """Cache hit → same object, no extra load_gray call."""
        source = _MockSource(n_frames=10)
        loader = FrameLoader(source, cache_size=16)
        b1 = loader.get_binary(3)
        b2 = loader.get_binary(3)
        assert b1 is b2
        assert source.load_calls == [3]

    def test_load_gray_alias(self) -> None:
        """``load_gray`` is an alias for ``get_binary``."""
        source = _MockSource(n_frames=10)
        loader = FrameLoader(source, cache_size=16)
        b1 = loader.load_gray(5)
        b2 = loader.get_binary(5)
        assert b1 is b2

    def test_source_error_propagates(self) -> None:
        source = _FailingSource(fail_at=3)
        loader = FrameLoader(source, cache_size=16)
        with pytest.raises(RuntimeError, match="simulated read error"):
            loader.get_binary(3)


# ===========================================================================
# FrameLoader.iter_frames tests
# ===========================================================================


class TestIterFrames:
    """Tests for prefetched sequential iteration."""

    def test_yields_all_frames_in_order(self) -> None:
        source = _MockSource(n_frames=20)
        loader = FrameLoader(source, prefetch_ahead=4, cache_size=32)
        result = list(loader.iter_frames(range(20)))
        assert [nr for nr, _ in result] == list(range(20))
        # Fingerprint check for a few frames.
        assert result[7][1][0, 0] == 7
        assert result[15][1][0, 0] == 15

    def test_frames_cached_after_iteration(self) -> None:
        """Iterated frames should be in the cache for free re-access."""
        source = _MockSource(n_frames=10)
        loader = FrameLoader(source, prefetch_ahead=4, cache_size=32)
        for _nr, _binary in loader.iter_frames(range(10)):
            pass
        # All 10 frames should be cached.
        assert loader.cache.size == 10
        # Re-access must not trigger additional loads.
        _ = loader.get_binary(5)
        assert source.load_calls.count(5) == 1

    def test_no_duplicate_loads(self) -> None:
        """Each frame should be loaded from the source exactly once."""
        source = _MockSource(n_frames=10)
        loader = FrameLoader(source, prefetch_ahead=4, cache_size=32)
        list(loader.iter_frames(range(10)))
        for i in range(10):
            assert source.load_calls.count(i) == 1

    def test_early_break_stops_reader(self) -> None:
        """Breaking out of the loop should cancel the background reader."""
        source = _MockSource(n_frames=1000, load_delay=0.001)
        loader = FrameLoader(source, prefetch_ahead=4, cache_size=128)
        for count, (_nr, _binary) in enumerate(loader.iter_frames(range(1000)), start=1):
            if count >= 5:
                break
        # Give the reader a moment to notice the cancel signal.
        time.sleep(0.1)
        # At most consumed (5) + prefetch buffer (4) + 1 in-flight.
        assert len(source.load_calls) <= 12

    def test_empty_frame_numbers(self) -> None:
        source = _MockSource(n_frames=10)
        loader = FrameLoader(source, cache_size=16)
        result = list(loader.iter_frames([]))
        assert result == []

    def test_non_sequential_frame_numbers(self) -> None:
        """iter_frames should handle arbitrary frame number sequences."""
        source = _MockSource(n_frames=100)
        loader = FrameLoader(source, prefetch_ahead=4, cache_size=32)
        selected = [10, 20, 30, 40, 50]
        result = list(loader.iter_frames(selected))
        assert [nr for nr, _ in result] == selected
        assert result[2][1][0, 0] == 30

    def test_reader_error_propagated(self) -> None:
        """An exception in the reader thread surfaces in the consumer."""
        source = _FailingSource(fail_at=3)
        loader = FrameLoader(source, prefetch_ahead=4, cache_size=16)
        with pytest.raises(RuntimeError, match="simulated read error"):
            for _nr, _binary in loader.iter_frames(range(10)):
                pass

    def test_prefetch_overlaps_with_processing(self) -> None:
        """With prefetch, total wall time < sum of individual load times.

        Each frame takes 10 ms to load.  10 frames × 10 ms = 100 ms
        sequential.  With prefetch, load(N+1) overlaps with the consumer
        processing frame N, so wall time should be noticeably less.
        """
        source = _MockSource(n_frames=10, load_delay=0.01)
        loader = FrameLoader(source, prefetch_ahead=4, cache_size=16)

        t0 = time.perf_counter()
        for _nr, _binary in loader.iter_frames(range(10)):
            time.sleep(0.005)  # simulate 5 ms processing
        elapsed = time.perf_counter() - t0

        # Sequential: 10 × (10ms load + 5ms process) = 150 ms.
        # Pipelined:  10 × max(10ms, 5ms) ≈ 100 ms + startup.
        # Allow generous margin for CI variability.
        assert elapsed < 0.14, f"elapsed {elapsed:.3f}s — prefetch not helping?"


# ===========================================================================
# FrameLoader.classify_batch tests
# ===========================================================================


class TestClassifyBatch:
    """Tests for parallel classification with optional early stop."""

    def test_classifies_all_frames(self) -> None:
        source = _MockSource(n_frames=20)
        loader = FrameLoader(source, prefetch_ahead=4, cache_size=32)

        def classify(nr: int, binary: np.ndarray) -> str:
            return f"frame-{nr}"

        results = loader.classify_batch(range(10), classify, n_workers=2)
        assert len(results) == 10
        # Results must be in frame order.
        assert [nr for nr, _, _ in results] == list(range(10))
        assert [r for _, _, r in results] == [f"frame-{i}" for i in range(10)]

    def test_early_stop(self) -> None:
        """stop_when predicate halts further frame submission."""
        source = _MockSource(n_frames=100)
        loader = FrameLoader(source, prefetch_ahead=4, cache_size=128)

        def classify(nr: int, binary: np.ndarray) -> str:
            return "sync" if nr < 5 else "header"

        results = loader.classify_batch(
            range(100),
            classify,
            stop_when=lambda r: r == "header",
            n_workers=2,
        )
        frame_nrs = [nr for nr, _, _ in results]
        # Frame 5 is the first "header" — must be present.
        assert 5 in frame_nrs
        # Should not have processed anywhere near all 100 frames.
        assert max(frame_nrs) < 20

    def test_stop_when_none_processes_all(self) -> None:
        """Without stop_when, all frames are processed."""
        source = _MockSource(n_frames=15)
        loader = FrameLoader(source, prefetch_ahead=4, cache_size=32)
        results = loader.classify_batch(
            range(15),
            lambda nr, b: nr * 2,
            n_workers=2,
        )
        assert len(results) == 15
        assert [r for _, _, r in results] == [i * 2 for i in range(15)]

    def test_results_in_frame_order(self) -> None:
        """Even with multiple workers, results arrive in submission order."""
        source = _MockSource(n_frames=30)
        loader = FrameLoader(source, prefetch_ahead=8, cache_size=64)

        def classify(nr: int, binary: np.ndarray) -> int:
            # Variable-time classification to stress ordering.
            time.sleep(0.001 * (nr % 3))
            return nr

        results = loader.classify_batch(range(30), classify, n_workers=4)
        assert [nr for nr, _, _ in results] == list(range(30))

    def test_classify_caches_frames(self) -> None:
        """Frames processed by classify_batch should be cached."""
        source = _MockSource(n_frames=20)
        loader = FrameLoader(source, prefetch_ahead=4, cache_size=32)
        loader.classify_batch(range(10), lambda nr, b: None, n_workers=2)
        for i in range(10):
            assert i in loader.cache

    def test_no_duplicate_loads_with_classify(self) -> None:
        source = _MockSource(n_frames=20)
        loader = FrameLoader(source, prefetch_ahead=4, cache_size=32)
        loader.classify_batch(range(10), lambda nr, b: None, n_workers=2)
        for i in range(10):
            assert source.load_calls.count(i) == 1

    def test_classify_fn_receives_correct_data(self) -> None:
        """The classify function should see the correct frame data."""
        source = _MockSource(n_frames=10)
        loader = FrameLoader(source, prefetch_ahead=4, cache_size=16)

        def classify(nr: int, binary: np.ndarray) -> int:
            # The mock encodes frame_nr in pixel [0,0].
            return int(binary[0, 0])

        results = loader.classify_batch(range(10), classify, n_workers=2)
        for nr, _binary, result in results:
            assert result == nr % 256

    def test_empty_frame_numbers(self) -> None:
        source = _MockSource(n_frames=10)
        loader = FrameLoader(source, cache_size=16)
        results = loader.classify_batch([], lambda nr, b: None, n_workers=2)
        assert results == []

    def test_classify_error_propagates(self) -> None:
        """An exception inside classify_fn should propagate to the caller."""
        source = _MockSource(n_frames=10)
        loader = FrameLoader(source, cache_size=16)

        def classify(nr: int, binary: np.ndarray) -> None:
            if nr == 3:
                raise ValueError("bad frame")

        with pytest.raises(ValueError, match="bad frame"):
            loader.classify_batch(range(10), classify, n_workers=2)

    def test_source_error_propagates(self) -> None:
        """A source read error should propagate through classify_batch."""
        source = _FailingSource(fail_at=5)
        loader = FrameLoader(source, prefetch_ahead=2, cache_size=16)
        with pytest.raises(RuntimeError, match="simulated read error"):
            loader.classify_batch(range(10), lambda nr, b: None, n_workers=2)


# ===========================================================================
# FrameLoader lifecycle tests
# ===========================================================================


class TestFrameLoaderLifecycle:
    """Tests for close() and cache property."""

    def test_close_clears_cache(self) -> None:
        source = _MockSource(n_frames=10)
        loader = FrameLoader(source, cache_size=16)
        loader.get_binary(0)
        loader.get_binary(1)
        assert loader.cache.size == 2
        loader.close()
        assert loader.cache.size == 0

    def test_source_property(self) -> None:
        source = _MockSource(n_frames=10)
        loader = FrameLoader(source, cache_size=16)
        assert loader.source is source
