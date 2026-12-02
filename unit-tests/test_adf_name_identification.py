from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

from vbsdecode._disk_identification_helpers import (
    _clean_adfw_candidate_name,
    _disk_identification_output_label,
)
from vbsdecode.adf_name_identification import identify_adf_name_from_metadata
from vbsdecode.adfw_identification import AdfIdentificationMetadata, AdfTrackMetadata, load_or_build_adfw_index
from vbsdecode.disk_identification import load_or_build_tosec_index

_FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "identification" / "adf_name_cases.jsonl"


@dataclass(frozen=True, slots=True)
class _AdfNameCase:
    case_id: str
    expected_source: str
    expected_label: str
    expected_output_label: str | None
    expected_similarity_ratio: float | None
    adf_size: int
    bootblock_dword0_hex: str | None
    rootblock_disk_name: str | None
    md5_hex: str
    adf_crc32_hex: str
    doscopy_crc32_hex: str | None
    bamcopy_crc32_hex: str | None
    track_crc16_hex: str


def _parse_hex_sequence(sequence: str) -> tuple[int, ...]:
    if not sequence:
        return ()
    return tuple(int(value, 16) for value in sequence.split())


def _load_cases() -> tuple[_AdfNameCase, ...]:
    if not _FIXTURE_PATH.is_file():
        return ()

    cases: list[_AdfNameCase] = []
    for raw_line in _FIXTURE_PATH.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        cases.append(_AdfNameCase(**json.loads(line)))
    return tuple(cases)


def _metadata_from_case(case: _AdfNameCase) -> AdfIdentificationMetadata:
    track_crc16_values = _parse_hex_sequence(case.track_crc16_hex)
    return AdfIdentificationMetadata(
        adf_size=case.adf_size,
        bootblock_dword0=None if case.bootblock_dword0_hex is None else int(case.bootblock_dword0_hex, 16),
        rootblock_disk_name=case.rootblock_disk_name,
        md5_hex=case.md5_hex,
        adf_crc32=int(case.adf_crc32_hex, 16),
        doscopy_crc32=None if case.doscopy_crc32_hex is None else int(case.doscopy_crc32_hex, 16),
        bamcopy_crc32=None if case.bamcopy_crc32_hex is None else int(case.bamcopy_crc32_hex, 16),
        tracks=tuple(
            AdfTrackMetadata(track_nr=index, crc16=crc16, sum16=0) for index, crc16 in enumerate(track_crc16_values)
        ),
    )


_CASES = _load_cases()


@pytest.mark.parametrize("source,ratio", [("tosec", None), ("adfw", 0.99375)])
def test_add_adf_name_case_helper(tmp_path: Path, source: str, ratio: float | None) -> None:
    from vbsdecode.adfw_identification import build_adf_identification_metadata

    adf = tmp_path / "sample.adf"
    adf_bytes = bytes(901120)
    adf.write_bytes(adf_bytes)
    output = tmp_path / "cases.jsonl"
    existing = json.dumps({"case_id": "existing"})
    output.write_text(existing, encoding="utf-8")
    command = [
        sys.executable,
        str(_FIXTURE_PATH.with_name("add_adf_name_case.py")),
        str(adf),
        "--expected-source",
        source,
        "--expected-label",
        "Full title",
        "--expected-output-label",
        "Full title[ADF-W 99.4%]" if ratio is not None else "Full title[TOSEC]",
        "--output",
        str(output),
    ]
    if ratio is not None:
        command.extend(("--expected-similarity-ratio", str(ratio)))

    result = subprocess.run(command, capture_output=True, text=True, cwd=tmp_path)

    assert result.returncode == 0, result.stderr
    lines = output.read_text(encoding="utf-8").splitlines()
    assert lines[0] == existing
    case = _AdfNameCase(**json.loads(lines[1]))
    assert case.case_id == "sample"
    assert case.expected_source == source
    assert case.expected_label == "Full title"
    assert case.expected_output_label == command[command.index("--expected-output-label") + 1]
    assert case.expected_similarity_ratio == ratio
    assert _metadata_from_case(case) == build_adf_identification_metadata(adf_bytes)
    before = output.read_bytes()

    duplicate = subprocess.run(command, capture_output=True, text=True, cwd=tmp_path)

    assert duplicate.returncode == 2
    assert "Case already exists" in duplicate.stderr
    assert output.read_bytes() == before
    assert adf.read_bytes() == adf_bytes


@pytest.mark.parametrize("source,ratio", [("adfw", None), ("adfw", "99.4"), ("adfw", "nan"), ("tosec", "1")])
def test_add_adf_name_case_helper_rejects_invalid_expectations(tmp_path: Path, source: str, ratio: str | None) -> None:
    output = tmp_path / "cases.jsonl"
    command = [
        sys.executable,
        str(_FIXTURE_PATH.with_name("add_adf_name_case.py")),
        str(tmp_path / "missing.adf"),
        "--expected-source",
        source,
        "--expected-label",
        "Full title",
        "--expected-output-label",
        "Full title",
        "--output",
        str(output),
    ]
    if ratio is not None:
        command.extend(("--expected-similarity-ratio", ratio))

    result = subprocess.run(command, capture_output=True, text=True, cwd=tmp_path)

    assert result.returncode == 2
    assert "--expected-similarity-ratio" in result.stderr
    assert not output.exists()


@pytest.fixture(scope="session")
def _tosec_index():
    return load_or_build_tosec_index()


@pytest.fixture(scope="session")
def _adfw_index():
    return load_or_build_adfw_index()


@pytest.mark.parametrize("case", _CASES, ids=lambda case: case.case_id)
def test_identify_adf_name_from_metadata(case: _AdfNameCase, _tosec_index, _adfw_index) -> None:
    payload = identify_adf_name_from_metadata(
        _metadata_from_case(case),
        tosec_index=_tosec_index,
        adfw_index=_adfw_index,
    )

    assert payload is not None
    assert payload["selected_source"] == case.expected_source
    assert payload["selected_label"] == case.expected_label
    assert _disk_identification_output_label(payload) == case.expected_output_label
    if case.expected_similarity_ratio is None:
        assert "selected_similarity_ratio" not in payload
    else:
        assert payload["selected_similarity_ratio"] == pytest.approx(case.expected_similarity_ratio)


def test_clean_adfw_candidate_name_strips_common_prefixes_only() -> None:
    removable_prefixes = (
        "Warez scene - Bird CD 05",
        "Yori's Unrenamed part 096",
    )

    assert (
        _clean_adfw_candidate_name(
            "Warez scene - Bird CD 05 - 533_v-lab 4.0 - 1dysk",
            removable_prefixes=removable_prefixes,
        )
        == "V-Lab 4.0 (Disk 1)"
    )
    assert (
        _clean_adfw_candidate_name(
            "264_SUPER - 1DYSK",
            removable_prefixes=removable_prefixes,
        )
        == "Super (Disk 1)"
    )
    assert (
        _clean_adfw_candidate_name(
            "Yori's Unrenamed part 096 - SILENTB",
            removable_prefixes=removable_prefixes,
        )
        == "SILENTB"
    )
    assert (
        _clean_adfw_candidate_name(
            "Push-Over v1.23 (1992-06-08)(Ocean)(M4)(Disk 1 of 2)[cr FSN][h KTS]",
            removable_prefixes=removable_prefixes,
        )
        == "Push-Over v1.23 (1992-06-08)(Ocean)(M4)(Disk 1 of 2)[cr FSN][h KTS]"
    )


def test_clean_adfw_candidate_name_keeps_numeric_tosec_title() -> None:
    assert (
        _clean_adfw_candidate_name("1869 (1993)(Max Design)(AGA)(DE)(Disk 1 of 4)(A)[cr TRSI]")
        == "1869 (1993)(Max Design)(AGA)(DE)(Disk 1 of 4)(A)[cr TRSI]"
    )
    assert (
        _clean_adfw_candidate_name(
            "Yori's Unrenamed part 011 - 1869 (1992)(Flair)(AGA)(DE)(Disk 4 of 4)(D)[cr][a]",
            removable_prefixes=("Yori's Unrenamed part 011",),
        )
        == "1869 (1992)(Flair)(AGA)(DE)(Disk 4 of 4)(D)[cr][a]"
    )


@pytest.mark.parametrize("pack,month", [("08", "08"), ("11", "11"), ("05", "05")])
@pytest.mark.parametrize("prefix", ["", "Yori's Unrenamed part 011 - "])
def test_clean_adfw_candidate_name_preserves_descriptive_title(pack: str, month: str, prefix: str) -> None:
    label = f"64 Plus 4 i Amiga Public Domain Pack #{pack} (1991-{month})(ABUK)(PL)"

    assert _clean_adfw_candidate_name(prefix + label, removable_prefixes=("Yori's Unrenamed part 011",)) == label


def test_clean_adfw_candidate_name_strips_space_separated_catalog_number() -> None:
    assert (
        _clean_adfw_candidate_name(
            "Warez scene - Bird CD 02 - 379 yogi-greatescape - 1dysk",
            removable_prefixes=("Warez scene - Bird CD 02",),
        )
        == "Yogi-Greatescape (Disk 1)"
    )
