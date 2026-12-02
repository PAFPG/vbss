"""Fast VBS frame classifier using a fixed subsampling grid.

Architecture
------------
Each video frame goes through three phases:

  Phase 1 – Frame load + binarize (VideoFileSource.load_gray already delivers
             a uint8 image where pixel > 0 means white; Otsu is done there).

  Phase 2 – Grid sample (this module, hot path):
             ``sample = sample_binary_frame(binary, grid)``
             Result: small bool array  (H_grid × W_grid, typically ~55 × ~71
             for a 544 × 704 bbox at 10 px step).  ONE fancy-index call.

  Phase 3 – Classify (this module):
             ``kind, timing = classify_grid_sample(sample, grid)``
             No per-pixel loops; all operations are small NumPy reductions on
             the grid array.

Pre-bbox sync probe
-------------------
Before analysis_bbox is known (i.e. before the first TRACKSYNC frame has
been fully analysed) a lighter ``probe_sync_full_frame()`` function samples
the entire binarized frame on a coarse 10 × 10 px grid and detects
whole-frame repetitive patterns without requiring any coordinate knowledge.

Frame kinds (in evaluation priority order)
------------------------------------------
EMPTY       < EMPTY_MAX_WHITE_FRACTION of grid cells are white → skip.
TRACKSYNC   Whole-frame repeating TRACKSYNC_LINE  (track sync marker).
ERRORSYNC   Whole-frame repeating ERRORSYNC_LINE  (backup interrupted).
FIRSTBLOCKSYNC  Whole-frame FIRSTBLOCKSYNC pattern.
HEADER      Non-repetitive; slot 1 matches BACKUPSYNC, slot −4 TRACKSYNC.
DATA_4COL   Non-repetitive data frame with 4 sync-carrier groups.
DATA_3COL   Non-repetitive data frame with 3 sync-carrier groups (FAST FS).
UNKNOWN     Could not classify.

Grid constants
--------------
X_STEP = 10   horizontal sampling step (px)
Y_STEP = 10   vertical   sampling step (px)

Grid coordinates are ABSOLUTE pixel positions in the source frame so that::

    binary_frame[grid.ys[:, None], grid.xs[None, :]]

yields the (H_grid × W_grid) bool sample without any offset arithmetic.

Expected pattern arrays
-----------------------
The sync patterns (TRACKSYNC_LINE, ERRORSYNC_LINE, BACKUPSYNC_LINE,
FIRSTBLOCK_LINE) are 44-byte logical VBS row templates.  At 2× scale each
byte occupies  (bbox_width / 44)  pixels.  ``ClassifierGrid`` precomputes
the expected bool value for every grid X coordinate so that pattern
comparison is a single ``np.mean(sample_row == pattern_at_grid_xs)`` call.

Column-count detection (DATA_4COL vs DATA_3COL)
------------------------------------------------
Both layouts embed a "wide carrier" column that is always white in data
frames:

  Standard (4-col): carrier = bytes 8–9 of each 11-byte group → 2 bytes
                    wide = 2 × (bbox_width / 44) ≈ 32 px at 704 px bbox.
  FAST (3-col):     carrier = columns 8–10 of each 11-column group → 3
                    logical columns → ≈ 3 × (bbox_width / 33) ≈ 64 px.

Column-wise mean white fraction across the middle rows of the grid creates
a 1-D profile.  After light smoothing we count "carrier peaks" (regions
above a white-fraction threshold).  Expecting 4 peaks → DATA_4COL; 3 peaks
→ DATA_3COL.

Timing
------
Every public function returns or accepts an optional ``timings`` dict.
Keys written (in µs unless noted):

  ``grid_sample_us``       – time to sample the binary frame onto the grid
  ``classify_us``          – time for classify_grid_sample
  ``probe_sync_us``        – time for probe_sync_full_frame
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from time import perf_counter

import numpy as np

from . import constants as _constants
from .constants import (
    BACKUPSYNC_LINE,
    BLOCK_HEIGHT,
    BYTES_PER_LINE,
    ERRORSYNC_LINE,
    FIRSTBLOCK_LINE,
    SYNC_PATTERNS,
    TRACKSYNC_LINE,
)

# ---------------------------------------------------------------------------
# Grid step (fixed, regardless of video resolution)
# ---------------------------------------------------------------------------
X_STEP: int = 16  # horizontal sampling pitch (px) – matches narrowest VBS byte stripe at 2×
Y_STEP: int = 10  # vertical   sampling pitch (px)

# ---------------------------------------------------------------------------
# Classification thresholds
# ---------------------------------------------------------------------------

# Empty frame: fewer than this fraction of grid cells are white.
EMPTY_MAX_WHITE_FRACTION: float = 0.02

# Sync detection: fraction of grid rows that closely match the template row.
# At 10 px subsampling a true TRACKSYNC frame still has near-perfect row
# repetition; noisy VHS material may drop to ~0.90.
SYNC_ROW_REPEAT_THRESHOLD: float = 0.88

# Minimum fraction of a single row that must match the template row for that
# row to count as "matching" the template (used to build the repeat ratio).
SYNC_ROW_MATCH_FRACTION: float = 0.80

# Minimum match fraction between a candidate grid row and a reference
# pattern to count as a pattern match.
PATTERN_MATCH_THRESHOLD: float = 0.70


# Header detection: minimum pattern match fraction for each probe slot.
HEADER_BACKUPSYNC_MIN_MATCH: float = 0.68
HEADER_TRACKSYNC_MIN_MATCH: float = 0.68

# Column-carrier detection: grid column clusters whose mean white fraction
# exceeds this threshold across middle rows are considered "carrier" bands.
CARRIER_COLUMN_WHITE_THRESHOLD: float = 0.60

# Smoothing window (in grid cells) for the column-white-fraction profile.
# Wider window merges nearby carrier cells into one peak.
CARRIER_SMOOTH_WINDOW: int = 3

# Minimum number of distinct carrier peaks expected in a data frame.
_MIN_CARRIER_PEAKS_4COL: int = 3  # accept ≥3 out of expected 4
_MIN_CARRIER_PEAKS_3COL: int = 2  # accept ≥2 out of expected 3

# Header slot block indices (from header_decode.py constants).
# Slot 1  → BACKUPSYNC marker  (block index 1).
# Slot -4 → TRACKSYNC  marker  (block index BLOCKS_PER_FRAME − 4 = 12).
_HEADER_BACKUPSYNC_BLOCK = 1


def _header_tracksync_block() -> int:
    return _constants.BLOCKS_PER_FRAME - 4


# ---------------------------------------------------------------------------
# Frame kind enum
# ---------------------------------------------------------------------------


class FrameKind(str, Enum):
    """Classification result for a single video frame."""

    EMPTY = "empty"
    """Almost no white pixels – skip immediately, no further processing."""

    TRACKSYNC = "tracksync"
    """Whole-frame TRACKSYNC pattern – track-sync marker frame."""

    ERRORSYNC = "errorsync"
    """Whole-frame ERRORSYNC pattern – backup was interrupted."""

    FIRSTBLOCKSYNC = "firstblocksync"
    """Whole-frame FIRSTBLOCKSYNC pattern."""

    HEADER = "header"
    """Header frame: BACKUPSYNC in slot 1, TRACKSYNC in slot −4."""

    DATA_4COL = "data_4col"
    """Data frame with 4 sync-carrier column groups (floppy / std FS)."""

    DATA_3COL = "data_3col"
    """Data frame with 3 sync-carrier column groups (FAST filesystem)."""

    UNKNOWN = "unknown"
    """Could not classify – requires full-resolution analysis."""


# ---------------------------------------------------------------------------
# Precomputed grid descriptor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClassifierGrid:
    """Immutable grid geometry and precomputed pattern arrays for one bbox.

    Build with :func:`make_classifier_grid`.  Reuse for every frame that
    shares the same analysis_bbox.

    Attributes
    ----------
    xs : np.ndarray, shape (W_grid,), dtype int32
        Absolute X pixel coordinates sampled in the source frame.
    ys : np.ndarray, shape (H_grid,), dtype int32
        Absolute Y pixel coordinates sampled in the source frame.
    bbox : tuple[int, int, int, int]
        The ``(left, top, right, bottom)`` analysis window in source coords.
    byte_width_px : float
        Width of one logical VBS byte column in source pixels.
        = ``(bbox_right − bbox_left) / BYTES_PER_LINE``
    carrier_width_4col_px : float
        Width of the 2-byte wide carrier in the standard 4-column layout.
    carrier_width_3col_px : float
        Width of the ~3-column wide carrier in the FAST 3-column layout.

    Pattern arrays (all shape (W_grid,), dtype bool)
    -------------------------------------------------
    pat_tracksync   Expected bool value at each grid X for TRACKSYNC_LINE.
    pat_errorsync   Expected bool value at each grid X for ERRORSYNC_LINE.
    pat_backupsync  Expected bool value at each grid X for BACKUPSYNC_LINE.
    pat_firstblock  Expected bool value at each grid X for FIRSTBLOCK_LINE.

    Header-slot grid row indices (into ``ys``)
    ------------------------------------------
    header_bs_rows  Grid row indices that fall in the BACKUPSYNC block (slot 1).
    header_ts_rows  Grid row indices that fall in the TRACKSYNC  block (slot −4).
    """

    xs: np.ndarray
    ys: np.ndarray
    bbox: tuple[int, int, int, int]

    # Geometry derived from bbox
    byte_width_px: float
    carrier_width_4col_px: float  # 2 bytes × byte_width_px
    carrier_width_3col_px: float  # 3 logical cols out of 11 per 3-col group
    y_scale: float  # bbox_height / FRAME_HEIGHT (actual pixel:logical row ratio)

    # Precomputed reference patterns at grid X positions
    pat_tracksync: np.ndarray  # bool (W_grid,)
    pat_errorsync: np.ndarray  # bool (W_grid,)
    pat_backupsync: np.ndarray  # bool (W_grid,)
    pat_firstblock: np.ndarray  # bool (W_grid,)

    # Grid row indices (indices into ``ys``) for header slot inspection
    header_bs_rows: np.ndarray  # rows covering BACKUPSYNC block (slot 1)
    header_ts_rows: np.ndarray  # rows covering TRACKSYNC  block (slot −4)


def make_classifier_grid(
    bbox: tuple[int, int, int, int],
) -> ClassifierGrid:
    """Build a :class:`ClassifierGrid` for *bbox*.

    Parameters
    ----------
    bbox:
        ``(left, top, right, bottom)`` in source-frame pixel coordinates.
        Typically the ``analysis_bbox`` derived from the first sync frame.

    Returns
    -------
    ClassifierGrid
        Immutable descriptor.  Reuse for all frames sharing this bbox.
    """
    left, top, right, bottom = bbox
    bbox_width = right - left
    bbox_height = bottom - top

    # ------------------------------------------------------------------
    # Grid coordinate arrays – absolute pixel positions in the source
    # ------------------------------------------------------------------
    xs = np.arange(left, right, X_STEP, dtype=np.int32)
    ys = np.arange(top, bottom, Y_STEP, dtype=np.int32)

    # ------------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------------
    byte_width_px = bbox_width / BYTES_PER_LINE  # ≈ 16 px per byte at 704 px

    # Standard 4-col: carrier = 2 bytes (bytes 8–9 of each 11-byte group)
    carrier_width_4col_px = 2.0 * byte_width_px  # ≈ 32 px

    # FAST 3-col: carrier = 3 logical columns out of 11 per group.
    # 3 groups × 11 columns = 33 logical columns → col width = bbox/33.
    # Carrier at columns 8–10: width = 3 × (bbox/33).
    fast_col_width_px = bbox_width / 33.0
    carrier_width_3col_px = 3.0 * fast_col_width_px  # ≈ 64 px

    # Proportional y-scale: how many physical pixels per one logical row.
    # 2.0 for a 544 px tall bbox (2× emulator output), 1.5 for 408 px, etc.
    # Derived from the actual bbox height rather than hardcoded 2.
    y_scale = bbox_height / _constants.FRAME_HEIGHT

    # ------------------------------------------------------------------
    # Precomputed pattern arrays at grid X positions
    # ------------------------------------------------------------------
    # For each grid X coordinate x, determine which logical byte column it
    # falls into: byte_index = (x - left) * BYTES_PER_LINE // bbox_width.
    # The expected bool value is pattern[byte_index] > 0.
    x_offsets = (xs - left).astype(np.int32)
    byte_indices = np.clip(
        (x_offsets * BYTES_PER_LINE // max(1, bbox_width)).astype(np.int32),
        0,
        BYTES_PER_LINE - 1,
    )

    pat_tracksync = np.frombuffer(TRACKSYNC_LINE, dtype=np.uint8)[byte_indices] > 0
    pat_errorsync = np.frombuffer(ERRORSYNC_LINE, dtype=np.uint8)[byte_indices] > 0
    pat_backupsync = np.frombuffer(BACKUPSYNC_LINE, dtype=np.uint8)[byte_indices] > 0
    pat_firstblock = np.frombuffer(FIRSTBLOCK_LINE, dtype=np.uint8)[byte_indices] > 0

    # ------------------------------------------------------------------
    # Header-slot grid row ranges
    # ------------------------------------------------------------------
    # VBS header frame has:
    #   Block 1 (BACKUPSYNC marker) at logical rows  17..33
    #   Block 12 (TRACKSYNC marker) at logical rows 204..220
    # Physical pixel positions depend on y_scale (not hardcoded to 2×):
    #   At y_scale=2.0 (544 px bbox): bs=[34,68), ts=[408,442)
    #   At y_scale=1.5 (408 px bbox): bs=[26,51), ts=[306,332)
    # We find which ``ys`` entries fall inside these bands.
    phys_y_rel = (ys - top).astype(np.int32)

    bs_block_top = int(round(_HEADER_BACKUPSYNC_BLOCK * BLOCK_HEIGHT * y_scale))
    bs_block_bot = int(round((_HEADER_BACKUPSYNC_BLOCK + 1) * BLOCK_HEIGHT * y_scale))
    header_tracksync_block = _header_tracksync_block()
    ts_block_top = int(round(header_tracksync_block * BLOCK_HEIGHT * y_scale))
    ts_block_bot = int(round((header_tracksync_block + 1) * BLOCK_HEIGHT * y_scale))

    header_bs_rows = np.where((phys_y_rel >= bs_block_top) & (phys_y_rel < bs_block_bot))[0]
    header_ts_rows = np.where((phys_y_rel >= ts_block_top) & (phys_y_rel < ts_block_bot))[0]

    return ClassifierGrid(
        xs=xs,
        ys=ys,
        bbox=bbox,
        byte_width_px=byte_width_px,
        carrier_width_4col_px=carrier_width_4col_px,
        carrier_width_3col_px=carrier_width_3col_px,
        y_scale=y_scale,
        pat_tracksync=pat_tracksync,
        pat_errorsync=pat_errorsync,
        pat_backupsync=pat_backupsync,
        pat_firstblock=pat_firstblock,
        header_bs_rows=header_bs_rows,
        header_ts_rows=header_ts_rows,
    )


# ---------------------------------------------------------------------------
# Hot-path: grid sample
# ---------------------------------------------------------------------------


def sample_binary_frame(
    binary: np.ndarray,
    grid: ClassifierGrid,
    timings: dict | None = None,
) -> np.ndarray:
    """Sample *binary* at the fixed grid positions.

    Parameters
    ----------
    binary:
        Full-frame binarized uint8 array (output of ``source.load_gray``).
        Non-zero = white.  Shape: (frame_height, frame_width).
    grid:
        Pre-built :class:`ClassifierGrid` for the current analysis_bbox.
    timings:
        Optional dict; writes ``grid_sample_us`` (int µs) when provided.

    Returns
    -------
    np.ndarray, shape (H_grid, W_grid), dtype bool
        ``True``  = white pixel at that grid location.
    """
    t0 = perf_counter()

    # Single fancy-index: outer ys selects rows, inner xs selects columns.
    # NumPy broadcasts (H,1) × (1,W) → (H,W) without a Python loop.
    sample: np.ndarray = binary[grid.ys[:, None], grid.xs[None, :]] != 0

    if timings is not None:
        timings["grid_sample_us"] = int((perf_counter() - t0) * 1_000_000)

    return sample


# ---------------------------------------------------------------------------
# Pre-bbox sync probe  (used before analysis_bbox is known)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SyncProbeResult:
    """Result of :func:`probe_sync_full_frame`."""

    kind: str
    """One of ``"track"``, ``"error"``, ``"firstblock"``, ``"backup"``."""

    row_repeat_ratio: float
    """Fraction of grid rows that closely match the central template row."""

    white_ratio: float
    """Overall fraction of white grid cells inside the content bounding box."""

    transition_count: int
    """Number of bit-transitions in the central grid row (≈ pattern density)."""


def probe_sync_full_frame(
    binary: np.ndarray,
    timings: dict | None = None,
) -> SyncProbeResult | None:
    """Detect a whole-frame sync pattern without any prior bbox knowledge.

    This function is the *pre-bbox* substitute for
    ``sync_scan.detect_fast_sync_from_array``.  It subsamples the entire
    binarized frame at ``X_STEP × Y_STEP`` px and checks for the
    characteristic row-repetitive structure of TRACKSYNC / ERRORSYNC.

    Parameters
    ----------
    binary:
        Full-frame uint8 array (non-zero = white), shape (H, W).
    timings:
        Optional dict; writes ``probe_sync_us`` (int µs) when provided.

    Returns
    -------
    SyncProbeResult or None
        None if the frame does not look like a sync frame.
    """
    t0 = perf_counter()

    frame_h, frame_w = binary.shape

    # Full-frame grid
    xs = np.arange(0, frame_w, X_STEP, dtype=np.int32)
    ys = np.arange(0, frame_h, Y_STEP, dtype=np.int32)
    grid_sample = binary[ys[:, None], xs[None, :]] != 0  # (H_grid, W_grid) bool

    # ------------------------------------------------------------------
    # Restrict to the content bounding box to exclude black borders.
    # "Content" = grid cells where at least one row is white.
    # ------------------------------------------------------------------
    col_any_white = grid_sample.any(axis=0)
    row_any_white = grid_sample.any(axis=1)

    if not col_any_white.any() or not row_any_white.any():
        if timings is not None:
            timings["probe_sync_us"] = int((perf_counter() - t0) * 1_000_000)
        return None

    col0, col1 = int(col_any_white.argmax()), int(len(col_any_white) - col_any_white[::-1].argmax())
    row0, row1 = int(row_any_white.argmax()), int(len(row_any_white) - row_any_white[::-1].argmax())

    content = grid_sample[row0:row1, col0:col1]
    content_h, content_w = content.shape

    # Minimum content size: a sync frame must cover most of the active
    # analysis window. Use dynamic PAL/NTSC dimensions instead of a PAL-only
    # hardcoded height so shorter NTSC sync frames are not rejected upfront.
    min_content_height = max(1, round(_constants.CENTER_CROP_2X_HEIGHT * 0.90))
    min_content_width = max(1, round(_constants.CENTER_CROP_2X_WIDTH * 0.85))
    if content_h < (min_content_height // Y_STEP) or content_w < (min_content_width // X_STEP):
        if timings is not None:
            timings["probe_sync_us"] = int((perf_counter() - t0) * 1_000_000)
        return None

    # ------------------------------------------------------------------
    # Row-repetitiveness check.
    # Template = middle row of content.  Sync frames have >88 % of rows
    # matching the template at ≥80 % of grid columns.
    # ------------------------------------------------------------------
    template_row = content[content_h // 2]  # (W_content,) bool
    row_matches = (content == template_row[np.newaxis, :]).mean(axis=1)  # (H_content,)
    row_repeat_ratio = float((row_matches >= SYNC_ROW_MATCH_FRACTION).mean())

    if row_repeat_ratio < SYNC_ROW_REPEAT_THRESHOLD:
        if timings is not None:
            timings["probe_sync_us"] = int((perf_counter() - t0) * 1_000_000)
        return None

    # ------------------------------------------------------------------
    # Reject almost-empty frames that pass the trivial repetitiveness test.
    # ------------------------------------------------------------------
    white_ratio = float(content.mean())
    if white_ratio < 0.20 or white_ratio > 0.80:
        if timings is not None:
            timings["probe_sync_us"] = int((perf_counter() - t0) * 1_000_000)
        return None

    # ------------------------------------------------------------------
    # At least 20 transitions in the template row (pattern density guard).
    # At 10 px grid TRACKSYNC has ~30–50 transitions per row.
    # ------------------------------------------------------------------
    transition_count = int(np.count_nonzero(template_row[:-1] != template_row[1:]))
    if transition_count < 10:
        if timings is not None:
            timings["probe_sync_us"] = int((perf_counter() - t0) * 1_000_000)
        return None

    # ------------------------------------------------------------------
    # Classify pattern type.
    # Search the binary row at the template's Y position for known
    # sync patterns.  Resolution-independent — no bbox needed.
    # Pass the raw binary row so the search can try multiple phase offsets.
    # ------------------------------------------------------------------
    template_y = ys[row0 + content_h // 2]
    kind = _search_sync_pattern(binary[template_y])

    if timings is not None:
        timings["probe_sync_us"] = int((perf_counter() - t0) * 1_000_000)

    return SyncProbeResult(
        kind=kind,
        row_repeat_ratio=row_repeat_ratio,
        white_ratio=white_ratio,
        transition_count=transition_count,
    )


def _search_sync_pattern(binary_row: np.ndarray) -> str:
    """Search a raw binary pixel row for known VBS sync patterns.

    Resolution-independent: subsamples the row at X_STEP with multiple
    phase offsets (0, X_STEP//2) to avoid landing on byte boundaries.
    For each phase, finds content extent and matches all known patterns
    with alignment tolerance.

    Parameters
    ----------
    binary_row:
        uint8 array of shape ``(W,)`` – one row of the binarized frame.

    Returns
    -------
    str
        One of ``"track"``, ``"error"``, ``"firstblock"``, ``"backup"``.
    """
    row_w = len(binary_row)
    half_step = X_STEP // 2

    # Per-pattern best score across all phases and alignment trials.
    row_w = len(binary_row)
    half_step = X_STEP // 2

    pattern_best: dict[str, float] = {name: 0.0 for name in SYNC_PATTERNS}

    for phase in (0, half_step):
        xs = np.arange(phase, row_w, X_STEP, dtype=np.int32)
        sampled = binary_row[xs] != 0  # bool (W_grid,)

        white_cells = np.nonzero(sampled)[0]
        if len(white_cells) < 6:
            continue

        first_white = int(white_cells[0])
        last_white = int(white_cells[-1])
        grid_len = len(sampled)

        # Try a range of start / end positions around the content extent.
        for start_delta in range(3):
            start = max(0, first_white - start_delta)
            for end_delta in range(5):
                end = min(grid_len, last_white + 1 + end_delta)
                w = end - start
                if w < 12:
                    continue

                byte_indices = np.clip(
                    (np.arange(w, dtype=np.int32) * BYTES_PER_LINE) // w,
                    0,
                    BYTES_PER_LINE - 1,
                )
                chunk = sampled[start:end]

                for name, pat_bytes in SYNC_PATTERNS.items():
                    expected = np.frombuffer(pat_bytes, dtype=np.uint8)[byte_indices] > 0
                    score = float((chunk == expected).mean())
                    if score > pattern_best[name]:
                        pattern_best[name] = score

    best_name = max(pattern_best, key=pattern_best.__getitem__)
    best_score = pattern_best[best_name]

    # ERRORSYNC needs a larger margin because misclassification would
    # prematurely stop decoding.
    if best_name == "error":
        runner_up = max(s for n, s in pattern_best.items() if n != "error")
        if best_score < PATTERN_MATCH_THRESHOLD or (best_score - runner_up) < 0.06:
            scores_no_error = {n: s for n, s in pattern_best.items() if n != "error"}
            best_name = max(scores_no_error, key=scores_no_error.__getitem__)

    return best_name


# ---------------------------------------------------------------------------
# Main classify function (post-bbox, uses fixed ClassifierGrid)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClassifyResult:
    """Detailed result of :func:`classify_grid_sample`."""

    kind: FrameKind
    """Classified frame kind."""

    # Sync-specific metrics (set when kind is a sync kind, else 0.0/0)
    row_repeat_ratio: float = 0.0
    white_ratio: float = 0.0
    transition_count: int = 0
    sync_pattern_match: float = 0.0

    # Header-specific metrics
    backupsync_slot_match: float = 0.0
    tracksync_slot_match: float = 0.0

    # Data-frame metrics
    carrier_peak_count: int = 0
    carrier_peak_width_avg: float = 0.0


def classify_grid_sample(
    sample: np.ndarray,
    grid: ClassifierGrid,
    timings: dict | None = None,
) -> ClassifyResult:
    """Classify a grid sample produced by :func:`sample_binary_frame`.

    Evaluation order (first match wins):
    1. EMPTY      – almost no white cells.
    2. SYNC       – whole-frame row-repetitive pattern.
    3. HEADER     – BACKUPSYNC in slot 1 + TRACKSYNC in slot −4.
    4. DATA_4COL  – 4 carrier peaks detected.
    5. DATA_3COL  – 3 carrier peaks detected.
    6. UNKNOWN    – fallthrough.

    Parameters
    ----------
    sample:
        Bool (H_grid × W_grid) array from :func:`sample_binary_frame`.
    grid:
        The :class:`ClassifierGrid` used to produce *sample*.
    timings:
        Optional dict; writes ``classify_us`` (int µs) when provided.

    Returns
    -------
    ClassifyResult
    """
    t0 = perf_counter()
    result = _do_classify(sample, grid)
    if timings is not None:
        timings["classify_us"] = int((perf_counter() - t0) * 1_000_000)
    return result


def _do_classify(sample: np.ndarray, grid: ClassifierGrid) -> ClassifyResult:
    """Core classification logic (no timing overhead)."""
    h_grid, w_grid = sample.shape

    # ------------------------------------------------------------------
    # Step 1: EMPTY check
    # Total white fraction across the entire grid sample.
    # ------------------------------------------------------------------
    total_white = float(sample.mean())
    if total_white < EMPTY_MAX_WHITE_FRACTION:
        return ClassifyResult(kind=FrameKind.EMPTY, white_ratio=total_white)

    # ------------------------------------------------------------------
    # Step 2: SYNC check (whole-frame row-repetitiveness)
    # ------------------------------------------------------------------
    sync_result = _check_sync(sample, grid)
    if sync_result is not None:
        return sync_result

    # ------------------------------------------------------------------
    # Step 3: HEADER check
    # Slot 1  (BACKUPSYNC block) and slot −4 (TRACKSYNC block) must both
    # match their respective reference patterns.
    # ------------------------------------------------------------------
    header_result = _check_header(sample, grid)
    if header_result is not None:
        return header_result

    # ------------------------------------------------------------------
    # Step 4 & 5: DATA frame – detect column count from carrier peaks
    # ------------------------------------------------------------------
    data_result = _check_data_columns(sample, grid)
    if data_result is not None:
        return data_result

    # ------------------------------------------------------------------
    # Step 6: UNKNOWN
    # ------------------------------------------------------------------
    return ClassifyResult(kind=FrameKind.UNKNOWN)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _check_sync(sample: np.ndarray, grid: ClassifierGrid) -> ClassifyResult | None:
    """Return a sync ClassifyResult if *sample* is row-repetitive, else None."""
    h_grid, w_grid = sample.shape

    if h_grid < 10:
        # Too few grid rows to judge row repetitiveness reliably.
        return None

    # Use the central grid row as template.
    template_row = sample[h_grid // 2]  # (W_grid,) bool

    # Fraction of each row that matches the template.
    # Broadcasting: (H,W) == (1,W) → (H,W) bool → mean over axis=1.
    per_row_match = (sample == template_row[np.newaxis, :]).mean(axis=1)  # (H_grid,)
    row_repeat_ratio = float((per_row_match >= SYNC_ROW_MATCH_FRACTION).mean())

    if row_repeat_ratio < SYNC_ROW_REPEAT_THRESHOLD:
        return None

    # Sanity: overall white ratio must be in [0.20, 0.80].
    white_ratio = float(sample.mean())
    if white_ratio < 0.20 or white_ratio > 0.80:
        return None

    # Transition count in template row (pattern density guard).
    transition_count = int(np.count_nonzero(template_row[:-1] != template_row[1:]))
    if transition_count < 8:
        return None

    # ------------------------------------------------------------------
    # Pattern classification: compare template_row to each reference.
    # ------------------------------------------------------------------
    scores = {
        "track": float((template_row == grid.pat_tracksync).mean()),
        "error": float((template_row == grid.pat_errorsync).mean()),
        "backup": float((template_row == grid.pat_backupsync).mean()),
        "firstblock": float((template_row == grid.pat_firstblock).mean()),
    }

    best_name = max(scores, key=scores.__getitem__)
    best_score = scores[best_name]

    # ERRORSYNC: require higher confidence to avoid false positives.
    if best_name == "error":
        runner_up = max(s for n, s in scores.items() if n != "error")
        if best_score < PATTERN_MATCH_THRESHOLD or (best_score - runner_up) < 0.06:
            scores_no_error = {n: s for n, s in scores.items() if n != "error"}
            best_name = max(scores_no_error, key=scores_no_error.__getitem__)
            best_score = scores[best_name]

    if best_name == "backup":
        return ClassifyResult(
            kind=FrameKind.UNKNOWN,
            row_repeat_ratio=row_repeat_ratio,
            white_ratio=white_ratio,
            transition_count=transition_count,
            sync_pattern_match=best_score,
        )

    kind_map = {
        "track": FrameKind.TRACKSYNC,
        "error": FrameKind.ERRORSYNC,
        "firstblock": FrameKind.FIRSTBLOCKSYNC,
    }
    return ClassifyResult(
        kind=kind_map[best_name],
        row_repeat_ratio=row_repeat_ratio,
        white_ratio=white_ratio,
        transition_count=transition_count,
        sync_pattern_match=best_score,
    )


def _match_grid_row_against_pattern(grid_row: np.ndarray, pat_bytes: bytes) -> float:
    """Best alignment-tolerant match score for a bool grid row vs a 44-byte pattern.

    Same approach as ``_search_sync_pattern``: find the white extent,
    try start/end offsets, map to byte indices, compare.
    """
    white_cells = np.nonzero(grid_row)[0]
    if len(white_cells) < 4:
        return 0.0

    first_white = int(white_cells[0])
    last_white = int(white_cells[-1])
    row_len = len(grid_row)
    pat_arr = np.frombuffer(pat_bytes, dtype=np.uint8)
    best = 0.0

    for sd in range(3):
        start = max(0, first_white - sd)
        for ed in range(5):
            end = min(row_len, last_white + 1 + ed)
            w = end - start
            if w < 8:
                continue
            bi = np.clip(
                (np.arange(w, dtype=np.int32) * BYTES_PER_LINE) // w,
                0,
                BYTES_PER_LINE - 1,
            )
            expected = pat_arr[bi] > 0
            score = float((grid_row[start:end] == expected).mean())
            if score > best:
                best = score

    return best


def _check_header(sample: np.ndarray, grid: ClassifierGrid) -> ClassifyResult | None:
    """Return a HEADER ClassifyResult if both header marker slots match, else None.

    Uses the grid's precomputed header slot rows (derived from bbox geometry)
    for Y positioning.  X matching is alignment-tolerant via
    ``_match_grid_row_against_pattern``, so the bbox need not be pixel-perfect.

    Slot 1  (BACKUPSYNC): block 1  → rows  17..34  of 272 logical rows.
    Slot −4 (TRACKSYNC):  block 12 → rows 204..221 of 272 logical rows.
    """
    h_grid, w_grid = sample.shape
    if h_grid < 10:
        return None

    bs_rows = grid.header_bs_rows
    ts_rows = grid.header_ts_rows

    if len(bs_rows) == 0 or len(ts_rows) == 0:
        return None

    # Match each candidate row with alignment tolerance; collect passing scores.
    bs_passing = [
        score
        for r in bs_rows
        if 0 <= r < h_grid
        for score in [_match_grid_row_against_pattern(sample[r], BACKUPSYNC_LINE)]
        if score >= HEADER_BACKUPSYNC_MIN_MATCH
    ]
    ts_passing = [
        score
        for r in ts_rows
        if 0 <= r < h_grid
        for score in [_match_grid_row_against_pattern(sample[r], TRACKSYNC_LINE)]
        if score >= HEADER_TRACKSYNC_MIN_MATCH
    ]

    if len(bs_passing) >= 1 and len(ts_passing) >= 1:
        return ClassifyResult(
            kind=FrameKind.HEADER,
            backupsync_slot_match=float(np.mean(bs_passing)),
            tracksync_slot_match=float(np.mean(ts_passing)),
        )

    return None


def _check_data_columns(sample: np.ndarray, grid: ClassifierGrid) -> ClassifyResult | None:
    """Detect carrier column count and return DATA_4COL / DATA_3COL, or None.

    Strategy
    --------
    The carrier columns (bytes 8–9 of each 11-byte group in standard, or
    columns 8–10 of each 11-column FAST group) are *always* white in data
    frames.  They appear as vertical white bands in the grid sample.

    1. Compute column-wise mean white fraction across middle rows (20–80 %
       of grid height) – these rows contain actual data (not header markers).
    2. Apply a box-smoothing filter of width CARRIER_SMOOTH_WINDOW grid
       cells to merge adjacent white cells into wider bands.
    3. Threshold at CARRIER_COLUMN_WHITE_THRESHOLD.
    4. Count contiguous above-threshold regions ("carrier peaks").
    5. Map peak count → DATA_4COL (count ≥ 3) or DATA_3COL (count ≥ 2).
       Wider peaks (≥ carrier_width_3col / X_STEP) → 3-col layout.
    """
    h_grid, w_grid = sample.shape

    if h_grid < 6 or w_grid < 10:
        return None

    # Middle rows: 20 % – 80 % of grid height
    row_start = max(0, h_grid // 5)
    row_stop = min(h_grid, h_grid * 4 // 5)
    middle_rows = sample[row_start:row_stop, :]  # (M, W_grid) bool

    if middle_rows.shape[0] < 3:
        return None

    # Column-wise mean white fraction across middle rows.
    col_white = middle_rows.mean(axis=0).astype(np.float32)  # (W_grid,)

    # Box smoothing: convolve with uniform kernel.
    if CARRIER_SMOOTH_WINDOW > 1:
        kernel = np.ones(CARRIER_SMOOTH_WINDOW, dtype=np.float32) / CARRIER_SMOOTH_WINDOW
        col_white_smooth = np.convolve(col_white, kernel, mode="same")
    else:
        col_white_smooth = col_white

    # Binarize: True = potential carrier column
    above = col_white_smooth >= CARRIER_COLUMN_WHITE_THRESHOLD  # (W_grid,)

    # Count contiguous True regions (carrier peaks).
    peaks = _count_and_measure_runs(above, min_length=1)

    if not peaks:
        return None

    peak_count = len(peaks)
    avg_peak_width = float(np.mean([w for _, w in peaks]))  # in grid cells

    # Expected carrier width in grid cells:
    #   4-col carrier: ~32 px → ~3 grid cells
    #   3-col carrier: ~64 px → ~6 grid cells
    carrier_threshold_cells_3col = (grid.carrier_width_3col_px / X_STEP) * 0.60

    if peak_count >= _MIN_CARRIER_PEAKS_4COL and avg_peak_width < carrier_threshold_cells_3col:
        return ClassifyResult(
            kind=FrameKind.DATA_4COL,
            carrier_peak_count=peak_count,
            carrier_peak_width_avg=avg_peak_width,
        )

    if peak_count >= _MIN_CARRIER_PEAKS_3COL:
        # Wider peaks or fewer peaks → likely FAST 3-col layout
        return ClassifyResult(
            kind=FrameKind.DATA_3COL,
            carrier_peak_count=peak_count,
            carrier_peak_width_avg=avg_peak_width,
        )

    return None


def _count_and_measure_runs(
    above: np.ndarray,
    min_length: int = 1,
) -> list[tuple[int, int]]:
    """Return (start_index, length) for each contiguous True run in *above*.

    Only runs with ``length >= min_length`` are included.
    """
    runs: list[tuple[int, int]] = []
    in_run = False
    run_start = 0
    for i in range(len(above)):
        val = bool(above[i])
        if val and not in_run:
            run_start = i
            in_run = True
        elif not val and in_run:
            length = i - run_start
            if length >= min_length:
                runs.append((run_start, length))
            in_run = False
    if in_run:
        length = len(above) - run_start
        if length >= min_length:
            runs.append((run_start, length))
    return runs


# ---------------------------------------------------------------------------
# Convenience: format classify result for log output
# ---------------------------------------------------------------------------


def format_classify_result(result: ClassifyResult) -> str:
    """Return a compact human-readable string for logging."""
    kind = result.kind.value
    if result.kind in (
        FrameKind.TRACKSYNC,
        FrameKind.ERRORSYNC,
        FrameKind.FIRSTBLOCKSYNC,
    ):
        return (
            f"{kind} repeat={result.row_repeat_ratio:.2f} "
            f"white={result.white_ratio:.2f} "
            f"transitions={result.transition_count} "
            f"pat_match={result.sync_pattern_match:.2f}"
        )
    if result.kind == FrameKind.HEADER:
        return f"{kind} bs_match={result.backupsync_slot_match:.2f} ts_match={result.tracksync_slot_match:.2f}"
    if result.kind in (FrameKind.DATA_4COL, FrameKind.DATA_3COL):
        return f"{kind} peaks={result.carrier_peak_count} peak_w={result.carrier_peak_width_avg:.1f} grid-cells"
    return kind


# ---------------------------------------------------------------------------
# Timing accumulator helper
# ---------------------------------------------------------------------------


class FrameTimingAccumulator:
    """Collects per-frame timing samples and emits aggregated statistics.

    Usage::

        acc = FrameTimingAccumulator()
        for frame_nr, binary in source:
            t = {}
            sample = sample_binary_frame(binary, grid, t)
            result = classify_grid_sample(sample, grid, t)
            acc.record(t)
        print(acc.summary())
    """

    def __init__(self) -> None:
        self._counts: dict[str, int] = {}
        self._totals: dict[str, float] = {}

    def record(self, timings: dict) -> None:
        """Add one frame's timings to the accumulator."""
        for key, value_us in timings.items():
            self._counts[key] = self._counts.get(key, 0) + 1
            self._totals[key] = self._totals.get(key, 0.0) + float(value_us)

    def summary(self) -> str:
        """Return a multi-line summary of accumulated timing data."""
        if not self._counts:
            return "(no timing data)"
        lines: list[str] = []
        for key in sorted(self._counts):
            n = self._counts[key]
            total_ms = self._totals[key] / 1000.0
            avg_us = self._totals[key] / n
            lines.append(f"  {key:<25s}: n={n:6d}  total={total_ms:8.1f} ms  avg={avg_us:6.1f} µs")
        return "\n".join(lines)
