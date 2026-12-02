from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

_SECTOR_BYTES = 512
_WORD_BYTES = 4
_WORD_COUNT = _SECTOR_BYTES // _WORD_BYTES
_MAX_CHANGED_BYTES = 64
_MAX_CONSTANT_CHANGED_BYTES = 15
_MAX_XCOPY_CHANGED_BYTES = (_SECTOR_BYTES * 3) // 4
_XCOPY_PATTERN = b"(W)XCOPY"


@dataclass(frozen=True)
class KnownSectorRepair:
    payload: bytes
    pattern: str
    changed_byte_count: int


def _is_dos_formatted_general(payload: bytes) -> bool:
    for offset in range(0, _SECTOR_BYTES, _WORD_BYTES):
        if payload[offset] != ord("D"):
            return False
        if offset < _WORD_BYTES:
            continue
        if (
            payload[offset + 1] < payload[offset - 3]
            or payload[offset + 2] < payload[offset - 2]
            or (
                payload[offset + 3] < payload[offset - 1]
                and (not (payload[offset - 1] & 1) or payload[offset + 3] + 1 != payload[offset - 1])
            )
        ):
            return False
    return True


def _expected_payload(words: tuple[bytes, ...], pattern: str) -> bytes | None:
    if pattern == "xcopy":
        return _XCOPY_PATTERN * (_SECTOR_BYTES // len(_XCOPY_PATTERN))

    if pattern == "constant":
        word, support = Counter(words).most_common(1)[0]
        if support < _WORD_COUNT - _MAX_CONSTANT_CHANGED_BYTES:
            return None
        return word * _WORD_COUNT

    step_divisor = 1 if pattern == "incrementing" else 4
    candidates = Counter(
        (word[:3], (word[3] - (word_index // step_divisor) * step_divisor) & 0xFF)
        for word_index, word in enumerate(words)
    )
    (prefix, base), support = candidates.most_common(1)[0]
    if support < _WORD_COUNT - _MAX_CHANGED_BYTES:
        return None
    return b"".join(
        prefix + bytes(((base + (word_index // step_divisor) * step_divisor) & 0xFF,))
        for word_index in range(_WORD_COUNT)
    )


def match_known_sector_payload(payload: bytes) -> KnownSectorRepair | None:
    if len(payload) != _SECTOR_BYTES:
        return None

    words = tuple(payload[offset : offset + _WORD_BYTES] for offset in range(0, len(payload), _WORD_BYTES))
    repairs: dict[bytes, tuple[str, int]] = {}
    for pattern in ("incrementing", "grouped-four", "constant", "xcopy"):
        expected = _expected_payload(words, pattern)
        if expected is None:
            continue
        changed_byte_count = sum(actual != wanted for actual, wanted in zip(payload, expected, strict=True))
        max_changed_bytes = {
            "constant": _MAX_CONSTANT_CHANGED_BYTES,
            "xcopy": _MAX_XCOPY_CHANGED_BYTES,
        }.get(pattern, _MAX_CHANGED_BYTES)
        if 0 <= changed_byte_count <= max_changed_bytes:
            repairs.setdefault(expected, (pattern, changed_byte_count))
    if _is_dos_formatted_general(payload) and not repairs:
        repairs.setdefault(payload, ("dos-general", 0))

    if not repairs:
        return None
    best_changed_byte_count = min(changed_byte_count for _, changed_byte_count in repairs.values())
    best_repairs = [
        (expected, pattern)
        for expected, (pattern, changed_byte_count) in repairs.items()
        if changed_byte_count == best_changed_byte_count
    ]
    if len(best_repairs) != 1:
        return None
    expected, pattern = best_repairs[0]
    return KnownSectorRepair(
        payload=expected,
        pattern=pattern,
        changed_byte_count=best_changed_byte_count,
    )


def repair_known_sector_payload(payload: bytes) -> KnownSectorRepair | None:
    match = match_known_sector_payload(payload)
    if match is None or match.changed_byte_count == 0:
        return None
    return match
