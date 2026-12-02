from __future__ import annotations

import hashlib
import random
from pathlib import Path

import pytest

from vbsdecode.known_sector_repair import match_known_sector_payload, repair_known_sector_payload

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "known-sector"


def _incrementing_payload(prefix: bytes, base: int) -> bytes:
    return b"".join(prefix + bytes(((base + index) & 0xFF,)) for index in range(128))


def _grouped_four_payload(prefix: bytes, base: int) -> bytes:
    return b"".join(prefix + bytes(((base + (index // 4) * 4) & 0xFF,)) for index in range(128))


def _general_dos_payload() -> bytes:
    return b"".join(
        bytes(
            (
                ord("D"),
                0x20 + index // 32,
                0x40 + index // 32,
                0x81 if index == 0 else 0x80 + min(index - 1, 0x7E),
            )
        )
        for index in range(128)
    )


def _damage(payload: bytes, offsets: tuple[int, ...]) -> bytes:
    damaged = bytearray(payload)
    for offset in offsets:
        damaged[offset] ^= 0x5A
    return bytes(damaged)


@pytest.mark.parametrize("changed_offsets", [(3,), (0, 257), (4, 129, 258, 511)])
def test_repairs_incrementing_pattern_with_up_to_four_bad_bytes(changed_offsets: tuple[int, ...]) -> None:
    payload = _incrementing_payload(b"DOS", 0x4C)

    repair = repair_known_sector_payload(_damage(payload, changed_offsets))

    assert repair is not None
    assert repair.payload == payload
    assert repair.pattern == "incrementing"
    assert repair.changed_byte_count == len(changed_offsets)


def test_repairs_pattern_repeated_four_times_before_increment() -> None:
    payload = _grouped_four_payload(b"DOS", 0x83)

    repair = repair_known_sector_payload(_damage(payload, (7, 64, 300, 509)))

    assert repair is not None
    assert repair.payload == payload
    assert repair.pattern == "grouped-four"
    assert repair.changed_byte_count == 4


def test_repairs_constant_four_byte_pattern() -> None:
    payload = b"DOS\x83" * 128

    repair = repair_known_sector_payload(_damage(payload, (0, 255, 511)))

    assert repair is not None
    assert repair.payload == payload
    assert repair.pattern == "constant"
    assert repair.changed_byte_count == 3


def test_repairs_constant_pattern_with_up_to_fifteen_bad_bytes() -> None:
    payload = b"\x00" * 512

    repair = repair_known_sector_payload(_damage(payload, tuple(range(15))))

    assert repair is not None
    assert repair.payload == payload
    assert repair.pattern == "constant"
    assert repair.changed_byte_count == 15


def test_rejects_constant_pattern_with_more_than_fifteen_bad_bytes() -> None:
    payload = b"\x00" * 512

    assert repair_known_sector_payload(_damage(payload, tuple(range(16)))) is None


def test_repairs_xcopy_payload() -> None:
    payload = b"(W)XCOPY" * 64

    repair = repair_known_sector_payload(_damage(payload, (0, 127, 255, 511)))

    assert repair is not None
    assert repair.payload == payload
    assert repair.pattern == "xcopy"
    assert repair.changed_byte_count == 4


def test_repairs_xcopy_payload_with_up_to_384_bad_bytes() -> None:
    payload = b"(W)XCOPY" * 64

    repair = repair_known_sector_payload(_damage(payload, tuple(range(384))))

    assert repair is not None
    assert repair.payload == payload
    assert repair.pattern == "xcopy"
    assert repair.changed_byte_count == 384


def test_rejects_xcopy_payload_with_more_than_384_bad_bytes() -> None:
    payload = b"(W)XCOPY" * 64

    assert repair_known_sector_payload(_damage(payload, tuple(range(385)))) is None


@pytest.mark.parametrize(
    ("payload", "expected_pattern"),
    [
        (_incrementing_payload(b"DOS", 0x4C), "incrementing"),
        (_grouped_four_payload(b"DOS", 0x83), "grouped-four"),
        (b"DOS\x83" * 128, "constant"),
        (b"(W)XCOPY" * 64, "xcopy"),
    ],
)
def test_matches_exact_known_pattern_payloads(payload: bytes, expected_pattern: str) -> None:
    match = match_known_sector_payload(payload)

    assert match is not None
    assert match.pattern == expected_pattern
    assert match.changed_byte_count == 0
    assert match.payload == payload


def test_matches_general_dos_format_with_odd_to_even_rollover() -> None:
    payload = _general_dos_payload()

    match = match_known_sector_payload(payload)

    assert match is not None
    assert match.pattern == "dos-general"
    assert match.changed_byte_count == 0
    assert repair_known_sector_payload(payload) is None


@pytest.mark.parametrize(
    "mutate",
    [
        lambda payload: payload.__setitem__(0, ord("E")),
        lambda payload: payload.__setitem__(5, payload[5] - 1),
        lambda payload: payload.__setitem__(6, payload[6] - 1),
        lambda payload: payload.__setitem__(7, payload[7] - 2),
        lambda payload: (payload.__setitem__(3, 0x80), payload.__setitem__(7, 0x7F)),
    ],
)
def test_rejects_invalid_general_dos_ordering(mutate) -> None:
    payload = bytearray(_general_dos_payload())
    mutate(payload)

    assert match_known_sector_payload(bytes(payload)) is None


def test_does_not_change_exact_or_non_pattern_payload() -> None:
    exact = _incrementing_payload(b"DOS", 0x4C)
    exact_xcopy = b"(W)XCOPY" * 64
    random_payload = random.Random(0).randbytes(512)

    assert repair_known_sector_payload(exact) is None
    assert repair_known_sector_payload(exact_xcopy) is None
    assert repair_known_sector_payload(random_payload) is None


def test_repairs_up_to_64_bad_bytes_and_rejects_more() -> None:
    payload = _incrementing_payload(b"ABC", 0x10)

    repair = repair_known_sector_payload(_damage(payload, tuple(range(64))))

    assert repair is not None
    assert repair.payload == payload
    assert repair.changed_byte_count == 64
    assert repair_known_sector_payload(_damage(payload, tuple(range(65)))) is None


@pytest.mark.parametrize(
    ("fixture_name", "expected_pattern", "expected_changed_bytes", "expected_sha256"),
    [
        (
            "alien-breed-ii-sector-0725-d34.bin",
            "incrementing",
            34,
            "eeaee17abaec640c661dee417e00a22312fbb6ccf38a8c34abb835e88657c4b7",
        ),
        (
            "workbench30-sector-0719-grouped-d2.bin",
            "grouped-four",
            2,
            "3d748b6e0f668fec405fd55a2683f7be857d52d8ce9df282744d4b4abc0ba67d",
        ),
    ],
)
def test_repairs_real_corrupted_sector(
    fixture_name: str,
    expected_pattern: str,
    expected_changed_bytes: int,
    expected_sha256: str,
) -> None:
    fixture_path = FIXTURE_DIR / fixture_name
    payload = fixture_path.read_bytes()

    repair = repair_known_sector_payload(payload)

    assert repair is not None
    assert repair.pattern == expected_pattern
    assert repair.changed_byte_count == expected_changed_bytes
    assert hashlib.sha256(repair.payload).hexdigest() == expected_sha256
