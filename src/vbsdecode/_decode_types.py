from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .block_decode import DecodedBlock
from .floppy_restore import DecodedSector, SelectionRepairReport
from .vbs_dump import VbsFrameSlotError


@dataclass
class _DiskPhaseTimings:
    load_frame: float = 0.0
    decode_frame_blocks: float = 0.0
    assemble_track: float = 0.0
    decode_track_sectors: float = 0.0
    merge_track_results: float = 0.0
    write_output: float = 0.0
    track_count: int = 0

    @property
    def tracked_total(self) -> float:
        return (
            self.load_frame
            + self.decode_frame_blocks
            + self.assemble_track
            + self.decode_track_sectors
            + self.merge_track_results
            + self.write_output
        )


@dataclass
class _RunTimings:
    sequence_scan: float = 0.0
    disk_decode: float = 0.0
    file_restore: float = 0.0
    output_write: float = 0.0
    sequences: int = 0
    disk_decodes: int = 0
    file_restores: int = 0
    disk_phase: _DiskPhaseTimings = field(default_factory=_DiskPhaseTimings)

    def print_summary(self, total_wall: float, *, stream=None) -> None:
        return


@dataclass(frozen=True)
class _FrameDecodeBlocks:
    frame_number: int
    start_index: int
    blocks: tuple[DecodedBlock, ...]
    empty_slot_indices: tuple[int, ...] = ()
    frame_top: int | None = None
    slot_errors: tuple[VbsFrameSlotError, ...] = ()
    tail_probe: str | None = None


@dataclass(frozen=True)
class _FrameErrorSummary:
    frame_number: int
    unknown_slots: int
    missing_slots: int
    bad_checksum_slots: int
    out_of_range_slots: int
    non_data_slots: int
    empty_slots: int = 0
    tracksync_slots: int = 0
    slot_errors: tuple[VbsFrameSlotError, ...] = ()

    @property
    def total_errors(self) -> int:
        return (
            self.unknown_slots
            + self.missing_slots
            + self.bad_checksum_slots
            + self.out_of_range_slots
            + self.non_data_slots
            + self.empty_slots
            + self.tracksync_slots
        )

    def has_errors(self) -> bool:
        return self.total_errors > 0


@dataclass(frozen=True)
class _MfmSectorDebugInfo:
    sector_nr: int
    track_nr: int | None
    slot_index: int
    header_checksum_ok: bool | None
    data_checksum_ok: bool
    repaired: bool = False


@dataclass(frozen=True)
class _DosSectorDebugInfo:
    sector_nr: int
    block_index: int
    checksum_ok: bool | None
    repaired: bool = False


@dataclass(frozen=True)
class _HybridWindowReport:
    track_index: int
    requested_start: int
    candidate_start: int
    selected_start: int
    detected_track_nr: int | None
    mix_counts: tuple[tuple[int, int], ...]


@dataclass
class _TrackDecodeResult:
    track_index: int
    start_frame: int
    sectors: tuple[DecodedSector, ...]
    raw_track: bytes
    blocks: tuple[DecodedBlock, ...]
    present_block_count: int
    missing_block_count: int
    selected_bad_checksum: int
    raw_bad_checksum: int
    selected_sum_checksum: int
    selected_crc8_checksum: int
    repair_report: SelectionRepairReport | None
    dos_crc_repair_report: SelectionRepairReport | None = None
    detected_track_nr: int | None = None
    frame_reports: tuple[_FrameDecodeBlocks, ...] = ()
    t_load: float = 0.0
    t_decode: float = 0.0
    t_assemble: float = 0.0
    t_sectors: float = 0.0
    frame_error_summaries: tuple[_FrameErrorSummary, ...] = ()
    hybrid_windows: tuple[_HybridWindowReport, ...] = ()
    extra_candidate_blocks_by_track_nr: dict[int, tuple[DecodedBlock, ...]] = field(default_factory=dict)
    extra_track_candidates: tuple[_TrackDecodeResult, ...] = ()


@dataclass
class _MergeResult:
    """Result of Phase 2: assembly / repair / ADF output from ``_merge_vbs_to_adf``."""

    output_path: Path
    label: str = ""
    correct_tracks: int = 0
    bad_tracks: int = 0
    correct_sectors: int = 0
    bad_sectors: int = 0
    # Sectors of tracks absent from the recording (interrupted backups); not included in bad_sectors.
    missing_sectors: int = 0
    adf_crc32: int = 0
    adf_md5: str = ""
    disk_identification: dict[str, object] | None = None
    bad_sector_list: tuple[tuple[int, int], ...] = ()
    mfm_bad_sector_list: tuple[tuple[int, int], ...] = ()
    dos_bad_sector_list: tuple[tuple[int, int], ...] = ()
    missing_sector_list: tuple[tuple[int, int], ...] = ()
    selected_blocks_by_track: dict[int, dict[int, DecodedBlock]] = field(default_factory=dict)
    bad_unused_sector_list: tuple[tuple[int, int], ...] = ()
    missing_unused_sectors: int = 0
    sector_status_tooltip: str | None = None
    report_metadata: dict[str, object] | None = None
    # Checksum-valid sectors that depend on a synthetic repair block and were not confirmed by TOSEC or ADF-W.
    unconfirmed_sector_list: tuple[tuple[int, int], ...] = ()
    repair_disabled: bool = False
    desperate_repair_used: bool = False
    repair_budget_hit: bool = False
    verify_amiga_dos_used: bool = False
    quality_score_bp: int = 10000
    recovery_score_bp: int | None = None
    total_vbs_blocks_detected: int = 0
    total_vbs_blocks_missed: int = 0
    sum_checksum_matches: int = 0
    crc8_checksum_matches: int = 0
    detected_vbs_version: str = "unknown"
    rc: int = 0


@dataclass
class _DiskDecodeSummary:
    output_path: Path
    label: str
    first_data_frame: int
    last_frame: int
    correct_tracks: int
    bad_tracks: int
    correct_sectors: int
    bad_sectors: int
    total_time: float
    phase_timings: _DiskPhaseTimings
    missing_sectors: int = 0
    total_vbs_blocks_detected: int = 0
    total_vbs_blocks_missed: int = 0
    sum_checksum_matches: int = 0
    crc8_checksum_matches: int = 0
    detected_vbs_version: str = "unknown"
    frame_error_summaries: tuple[_FrameErrorSummary, ...] = ()
    vbs_dump_path: Path | None = None
    interrupted: bool = False
    interrupted_frame: int | None = None
    cancelled_by_user: bool = False
    resume_frame: int | None = None
    quality_score_bp: int = 10000
    recovery_score_bp: int | None = None
    adf_crc32: int = 0
    adf_md5: str = ""
    disk_identification: dict[str, object] | None = None
    bad_sector_list: tuple[tuple[int, int], ...] = ()  # (track_nr, sector_nr) pairs
    bad_unused_sector_list: tuple[tuple[int, int], ...] = ()
    missing_unused_sectors: int = 0
    sector_status_tooltip: str | None = None
    report_metadata: dict[str, object] | None = None
    unconfirmed_sectors: int = 0
    repair_disabled: bool = False
    desperate_repair_used: bool = False
    repair_budget_hit: bool = False
    verify_amiga_dos_used: bool = False
    hybrid_windows: tuple[_HybridWindowReport, ...] = ()
