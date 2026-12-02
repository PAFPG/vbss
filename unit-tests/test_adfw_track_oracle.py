from __future__ import annotations

import random
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from vbsdecode import _phase2_pipeline as phase2_pipeline
from vbsdecode._adfw_bit_solver import _normalized_uncertain_bits, broken_blocks_for_slots, solve_broken_blocks
from vbsdecode._adfw_track_oracle import (
    ADFW_ORACLE_MIN_DISTINCT_MATCHED_TRACKS,
    _track_crc16,
    resolve_bad_tracks_with_adfw,
)
from vbsdecode._vbs_merge import MergedVbsTrack
from vbsdecode.adfw_identification import AdfwMatch
from vbsdecode.block_decode import (
    _CRCTAB8,
    DecodedBlock,
    MatchResult,
    get_active_checksum_mode,
    set_active_checksum_mode,
)
from vbsdecode.constants import BLOCKS_PER_TRACK, HEADERSYNC0, SECTOR_SIZE, SECTORS_PER_TRACK
from vbsdecode.floppy_restore import (
    FLOPPYENCODE_WORDS,
    REPAIR_KIND_ADFW,
    REPAIR_KIND_ADFW_BIT,
    _assemble_selected_track_blocks,
    decode_track_sectors,
)

_DATA_BITS_TO_ENCODED = {FLOPPYENCODE_WORDS[value] & 0x5555: value for value in range(256)}
_TRACK_COUNT = ADFW_ORACLE_MIN_DISTINCT_MATCHED_TRACKS + 2
_BAD_TRACK_NR = 5


@pytest.fixture(autouse=True)
def _crc8_checksum_mode():
    previous = get_active_checksum_mode()
    set_active_checksum_mode("crc8")
    yield
    set_active_checksum_mode(previous)


def _odd_even(value: int) -> bytes:
    return ((value >> 1) & 0x55555555).to_bytes(4, "big") + (value & 0x55555555).to_bytes(4, "big")


def _raw_sector(track_nr: int, sector_nr: int, payload: bytes) -> bytes:
    odd = bytearray()
    even = bytearray()
    checksum = 0
    for offset in range(0, 512, 4):
        value = int.from_bytes(payload[offset : offset + 4], "big")
        odd += ((value >> 1) & 0x55555555).to_bytes(4, "big")
        even += (value & 0x55555555).to_bytes(4, "big")
        checksum ^= ((value >> 1) & 0x55555555) ^ (value & 0x55555555)
    info = (0xFF << 24) | (track_nr << 16) | (sector_nr << 8) | (SECTORS_PER_TRACK - 1 - sector_nr)
    sector = b"\x44\x89\x44\x89" + _odd_even(info) + bytes(32) + bytes(8) + _odd_even(checksum) + odd + even
    return sector + bytes(SECTOR_SIZE - len(sector))


def _vbs_block(block_number: int, data: bytes, *, checksum: int | None = None) -> DecodedBlock:
    crc = _CRCTAB8[block_number >> 8]
    crc = _CRCTAB8[crc ^ (block_number & 0xFF)]
    for value in data:
        crc = _CRCTAB8[crc ^ value]
    return DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(crc if checksum is None else checksum, 0),
        block_high=MatchResult(block_number >> 8, 0),
        block_low=MatchResult(block_number & 0xFF, 0),
        data=data,
    )


def _payloads(track_nr: int) -> list[bytes]:
    rng = random.Random(track_nr)
    return [bytes(rng.randrange(256) for _ in range(512)) for _ in range(SECTORS_PER_TRACK)]


def _track_blocks(track_nr: int) -> dict[int, DecodedBlock]:
    payloads = _payloads(track_nr)
    raw = b"".join(_raw_sector(track_nr, sector_nr, payloads[sector_nr]) for sector_nr in range(SECTORS_PER_TRACK))
    raw += bytes(BLOCKS_PER_TRACK * 128 - len(raw))
    blocks: dict[int, DecodedBlock] = {}
    for block_number in range(BLOCKS_PER_TRACK):
        chunk = raw[block_number * 128 : (block_number + 1) * 128]
        data = bytes(
            _DATA_BITS_TO_ENCODED[int.from_bytes(chunk[index : index + 2], "big") & 0x5555]
            for index in range(0, 128, 2)
        )
        blocks[block_number] = _vbs_block(block_number, data)
    return blocks


def _flip_bits(block: DecodedBlock, bits: tuple[int, ...]) -> DecodedBlock:
    data = bytearray(block.normalized_data)
    for bit in bits:
        data[bit // 8] ^= 1 << (bit % 8)
    return _vbs_block(block.normalized_block_number, bytes(data), checksum=block.normalized_checksum)


def _merged_track(track_nr: int, selected: dict[int, DecodedBlock], candidates=None) -> MergedVbsTrack:
    assembled = _assemble_selected_track_blocks(selected)
    return MergedVbsTrack(
        group_key=track_nr,
        track_nr=track_nr,
        raw_track=assembled.raw_track,
        present_block_count=len(assembled.present_blocks),
        missing_block_count=len(assembled.missing_blocks),
        selected_bad_checksum=sum(1 for block in selected.values() if not block.normalized_checksum_matches),
        selected_sum_checksum=0,
        selected_crc8_checksum=0,
        candidate_count=len(selected),
        sectors=decode_track_sectors(assembled.raw_track),
        candidate_blocks={number: (block,) for number, block in selected.items()} if candidates is None else candidates,
        selected_blocks=dict(selected),
    )


def _true_track_bytes(track_nr: int) -> bytes:
    return b"".join(_payloads(track_nr))


def _fake_index(signatures: dict[int, int]) -> SimpleNamespace:
    row = np.zeros(160, dtype=np.uint16)
    for track_nr, crc16 in signatures.items():
        row[track_nr] = crc16
    return SimpleNamespace(disk_signatures_np=row[np.newaxis, :])


def _fake_identify(*_args, **_kwargs):
    return (AdfwMatch(disk_id=0, name="Test Disk", matched_tracks=1, total_tracks=1, similarity_ratio=1.0),)


def _disk(bad_track: MergedVbsTrack) -> tuple[MergedVbsTrack, ...]:
    tracks = [_merged_track(track_nr, _track_blocks(track_nr)) for track_nr in range(_TRACK_COUNT)]
    tracks[_BAD_TRACK_NR] = bad_track
    return tuple(tracks)


def _index_for_true_disk() -> SimpleNamespace:
    return _fake_index({track_nr: _track_crc16(_true_track_bytes(track_nr)) for track_nr in range(_TRACK_COUNT)})


def _solve_track_bits(selected, candidates, *, target_crc16: int):
    track = _merged_track(_BAD_TRACK_NR, selected, candidates)
    bad_slots = tuple(sorted({sector.sector_nr for sector in track.sectors if not sector.checksum_ok}))
    broken = broken_blocks_for_slots(bad_slots, selected_blocks=selected, candidate_blocks=track.candidate_blocks)
    return solve_broken_blocks(
        track.raw_track,
        track_nr=_BAD_TRACK_NR,
        bad_slots=bad_slots,
        broken=broken,
        target_crc16=target_crc16,
        track_crc16=_track_crc16,
    )


def test_bit_solver_rejects_single_read_flip_the_checks_cannot_isolate() -> None:
    # Sector checksum and VBS CRC-8 give the same response for the same bit every 16 bits,
    # so a single-read error leaves 32 equivalent candidates; CRC16 alone must not decide.
    selected = _track_blocks(_BAD_TRACK_NR)
    selected[40] = _flip_bits(selected[40], (5,))

    solution = _solve_track_bits(selected, None, target_crc16=_track_crc16(_true_track_bytes(_BAD_TRACK_NR)))

    assert solution == "no CRC16 match up to 0 flips; not isolated at 1 flips"


def test_bit_solver_rejects_disputed_bits_without_crc16_match() -> None:
    selected = _track_blocks(_BAD_TRACK_NR)
    first_read = _flip_bits(selected[40], (5, 9))
    second_read = _flip_bits(selected[40], (77,))
    selected[40] = first_read
    candidates = {number: (block,) for number, block in selected.items()}
    candidates[40] = (first_read, second_read)

    solution = _solve_track_bits(
        selected,
        candidates,
        target_crc16=_track_crc16(_true_track_bytes(_BAD_TRACK_NR)) ^ 0x0001,
    )

    assert solution == "no CRC16 match up to 0 flips; not isolated at 1 flips"


def test_oracle_solves_disputed_bits_of_block_without_valid_read() -> None:
    selected = _track_blocks(_BAD_TRACK_NR)
    good = selected[40]
    first_read = _flip_bits(good, (5, 9))
    second_read = _flip_bits(good, (77,))
    selected[40] = first_read
    candidates = {number: (block,) for number, block in selected.items()}
    candidates[40] = (first_read, second_read)
    disk = _disk(_merged_track(_BAD_TRACK_NR, selected, candidates))

    outcome = resolve_bad_tracks_with_adfw(disk, index=_index_for_true_disk(), check_dos=False, identify=_fake_identify)

    assert [(repair.track_nr, repair.method) for repair in outcome.repairs] == [(_BAD_TRACK_NR, "bits")]
    repaired = outcome.merged_tracks[_BAD_TRACK_NR]
    assert all(sector.checksum_ok for sector in repaired.sectors)
    assert b"".join(sector.payload for sector in repaired.sectors) == _true_track_bytes(_BAD_TRACK_NR)
    assert {repair_pass.kind for repair_pass in repaired.repair_report.applied_passes} == {REPAIR_KIND_ADFW_BIT}
    assert outcome.payload()["confirmed"][0]["method"] == "bits"


def test_oracle_prefers_observed_block_reads() -> None:
    selected = _track_blocks(_BAD_TRACK_NR)
    good = selected[40]
    wrong_read = _flip_bits(good, (5,))
    correct_read_bad_vbs = _vbs_block(40, good.normalized_data, checksum=good.normalized_checksum ^ 0x01)
    selected[40] = wrong_read
    candidates = {number: (block,) for number, block in selected.items()}
    candidates[40] = (wrong_read, correct_read_bad_vbs)
    disk = _disk(_merged_track(_BAD_TRACK_NR, selected, candidates))

    outcome = resolve_bad_tracks_with_adfw(disk, index=_index_for_true_disk(), check_dos=False, identify=_fake_identify)

    assert [(repair.track_nr, repair.method) for repair in outcome.repairs] == [(_BAD_TRACK_NR, "blocks")]
    repaired = outcome.merged_tracks[_BAD_TRACK_NR]
    assert b"".join(sector.payload for sector in repaired.sectors) == _true_track_bytes(_BAD_TRACK_NR)
    assert {repair_pass.kind for repair_pass in repaired.repair_report.applied_passes} == {REPAIR_KIND_ADFW}


def _silent_vbs_read(selected: dict[int, DecodedBlock], block_number: int) -> DecodedBlock:
    """A wrong read that passes the VBS checksum but breaks the sector checksum."""
    block = selected[block_number]
    for first in range(8, 512):
        for second in range(first + 8, 512, 8):
            flipped = _flip_bits(block, (first, second))
            if _vbs_block(block_number, flipped.normalized_data).normalized_checksum != block.normalized_checksum:
                continue
            trial = _merged_track(_BAD_TRACK_NR, {**selected, block_number: flipped})
            if any(not sector.checksum_ok for sector in trial.sectors):
                return flipped
    raise AssertionError("no VBS-undetected bit pair")


def test_oracle_keeps_silent_vbs_error_the_checks_cannot_isolate() -> None:
    # A neighbouring block has a 2-bit change that passes every check including CRC16 but gives
    # other data; the internal checks leave too many candidates, so the track stays unchanged.
    selected = _track_blocks(_BAD_TRACK_NR)
    silent_read = _silent_vbs_read(selected, 40)
    assert silent_read.normalized_checksum_matches
    selected[40] = silent_read
    bad_track = _merged_track(_BAD_TRACK_NR, selected)
    disk = _disk(bad_track)

    outcome = resolve_bad_tracks_with_adfw(disk, index=_index_for_true_disk(), check_dos=False, identify=_fake_identify)

    assert outcome.repairs == ()
    assert outcome.merged_tracks[_BAD_TRACK_NR] is bad_track
    [(track_nr, reason)] = outcome.unresolved
    assert track_nr == _BAD_TRACK_NR
    assert reason.endswith("bits: silent VBS: no CRC16 match up to 1 flips; not isolated at 2 flips")


def test_oracle_ignores_entry_that_mismatches_a_clean_track() -> None:
    selected = _track_blocks(_BAD_TRACK_NR)
    selected[40] = _flip_bits(selected[40], (5,))
    disk = _disk(_merged_track(_BAD_TRACK_NR, selected))
    signatures = {track_nr: _track_crc16(_true_track_bytes(track_nr)) for track_nr in range(_TRACK_COUNT)}
    signatures[0] ^= 0x0001

    outcome = resolve_bad_tracks_with_adfw(
        disk, index=_fake_index(signatures), check_dos=False, identify=_fake_identify
    )

    assert outcome.matches == ()
    assert outcome.merged_tracks == disk
    assert outcome.payload() is None


@pytest.mark.parametrize(
    ("repair_blocks", "identify_disk", "repair"),
    ((("known",), True, True), (("adf-w",), False, True), (("adf-w",), True, False)),
)
def test_adfw_track_oracle_requires_category_id_and_repair(repair_blocks, identify_disk, repair) -> None:
    options = SimpleNamespace(
        _preloaded_adfw_index=None,
        identify_disk=identify_disk,
        repair=repair,
        repair_blocks=repair_blocks,
        brief=True,
    )

    def fail_load():
        raise AssertionError("ADF-W index must not be loaded")

    merged_tracks, adfw_index, payload = phase2_pipeline._run_adfw_track_oracle(
        ("track",),
        options=options,
        check_dos=False,
        load_adfw_index=fail_load,
        show_progress=lambda *_args: None,
        clear_progress=lambda: None,
    )

    assert (merged_tracks, adfw_index, payload) == (("track",), None, None)


def test_bit_solver_isolates_single_read_flip_among_uncertain_bits() -> None:
    # The same single-read error as above becomes solvable once raw probing marks a few bits as uncertain.
    selected = _track_blocks(_BAD_TRACK_NR)
    selected[40] = replace(_flip_bits(selected[40], (5,)), uncertain_bits=(300, 5, 100))

    solution = _solve_track_bits(selected, None, target_crc16=_track_crc16(_true_track_bytes(_BAD_TRACK_NR)))

    assert not isinstance(solution, str)
    assert solution.changed_bits == 1
    assert b"".join(sector.payload for sector in solution.sectors) == _true_track_bytes(_BAD_TRACK_NR)


def test_normalized_uncertain_bits_drop_raw_bit_zero_of_shifted_blocks() -> None:
    shifted = SimpleNamespace(needs_bit_shift_fix=True, uncertain_bits=(0, 9, 16, 23))
    plain = SimpleNamespace(needs_bit_shift_fix=False, uncertain_bits=(0, 9))

    assert _normalized_uncertain_bits(shifted) == (8, 22)
    assert _normalized_uncertain_bits(plain) == (0, 9)
