from __future__ import annotations

import hashlib

import pytest

from vbsdecode.block_decode import EVEN8_PATTERNS, ODD8_PATTERNS
from vbsdecode.tables import load_tables

_INLINE_TABLES = (
    ("lsb4table", 1024, "fe4ccc5165e11cd3b53f75c969622a84d0a7daec0bdfd024f632aa38861f193d"),
    ("msb4table", 1024, "9c6e867fc49f32feec43d4db3b819d6444a53ad6d0040ca555c7f6a729a06564"),
    ("crctab8", 256, "bdeb6e311f6503a1470e59edf40d09d08aa3bc1e8d55e7baf013653ea1295e69"),
)

_INLINE_PATTERNS = (
    ("evenbytes", EVEN8_PATTERNS, "1dd0eb5bb081a9533bc5aac416c187d6fecc36acd3ccfdb7477febf08f17245d"),
    ("oddbytes", ODD8_PATTERNS, "70f5207a055bc7540023756bd07518a204d8a4b3acb95495b1423d4d06bdeb28"),
)


@pytest.mark.parametrize(
    ("table_name", "expected_length", "expected_sha256"),
    _INLINE_TABLES,
)
def test_inline_tables_match_ported_values(table_name: str, expected_length: int, expected_sha256: str) -> None:
    value = load_tables()[table_name]
    assert len(value) == expected_length
    assert hashlib.sha256(value).hexdigest() == expected_sha256


@pytest.mark.parametrize(("pattern_name", "patterns", "expected_sha256"), _INLINE_PATTERNS)
def test_inline_mfm_patterns_match_ported_values(
    pattern_name: str, patterns: list[bytes], expected_sha256: str
) -> None:
    del pattern_name
    padded_patterns = b"".join(pattern + bytes(16 - len(pattern)) for pattern in patterns)
    assert len(padded_patterns) == 4096
    assert hashlib.sha256(padded_patterns).hexdigest() == expected_sha256
