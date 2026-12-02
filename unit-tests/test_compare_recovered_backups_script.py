from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def _load_compare_script_module():
    module_name = "compare_recovered_backups_script"
    if module_name in sys.modules:
        return sys.modules[module_name]
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "compare-recovered-backups.py"
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


compare_script = _load_compare_script_module()


def _entry(
    path: Path,
    *,
    sector_crcs: tuple[int, ...],
    track_crc16s: tuple[int, ...],
    label: str | None = None,
    identification_source: str | None = None,
    identification_score_bp: int = 0,
    recovery_score_bp: int = 0,
    underdumped: bool = False,
    bad_sector_count: int = 0,
):
    return compare_script._EntryAnalysis(
        path=path,
        size_bytes=len(sector_crcs) * 512,
        md5_hex=path.stem,
        sector_crcs=sector_crcs,
        track_crc16s=track_crc16s,
        label=label,
        identification_source=identification_source,
        identification_score_bp=identification_score_bp,
        recovery_score_bp=recovery_score_bp,
        bad_sector_list=tuple((0, sector_nr) for sector_nr in range(bad_sector_count)),
        underdumped=underdumped,
        index_prefix=compare_script._extract_index_prefix(path),
    )


def test_pair_entries_matches_by_content_not_filename() -> None:
    left_entries = (
        _entry(
            Path("left-one.adf"),
            sector_crcs=(1, 2, 3, 4),
            track_crc16s=(10, 11),
            label="Disk A",
        ),
        _entry(
            Path("left-two.adf"),
            sector_crcs=(9, 9, 9, 9),
            track_crc16s=(30, 31),
            label="Disk B",
        ),
    )
    right_entries = (
        _entry(
            Path("totally-different-name.adf"),
            sector_crcs=(9, 9, 9, 0),
            track_crc16s=(30, 31),
            label="Disk B",
        ),
        _entry(
            Path("another-name.adf"),
            sector_crcs=(1, 2, 3, 0),
            track_crc16s=(10, 11),
            label="Disk A",
        ),
    )

    matches = compare_script._pair_entries(left_entries, right_entries)

    assert {(match.left.path.name, match.right.path.name) for match in matches} == {
        ("left-two.adf", "totally-different-name.adf"),
        ("left-one.adf", "another-name.adf"),
    }


def test_better_side_prefers_higher_identification_score_then_recovery() -> None:
    left = _entry(
        Path("left.adf"),
        sector_crcs=(1, 2, 3),
        track_crc16s=(10, 11),
        label="Disk",
        identification_source="adfw",
        identification_score_bp=9800,
        recovery_score_bp=9800,
    )
    right = _entry(
        Path("right.adf"),
        sector_crcs=(1, 2, 3),
        track_crc16s=(10, 11),
        label="Disk",
        identification_source="tosec",
        identification_score_bp=10000,
        recovery_score_bp=9700,
    )
    tied_id_left = _entry(
        Path("tied-left.adf"),
        sector_crcs=(1, 2, 3),
        track_crc16s=(10, 11),
        label="Disk",
        identification_source="adfw",
        identification_score_bp=9900,
        recovery_score_bp=9800,
    )
    tied_id_right = _entry(
        Path("tied-right.adf"),
        sector_crcs=(1, 2, 3),
        track_crc16s=(10, 11),
        label="Disk",
        identification_source="adfw",
        identification_score_bp=9900,
        recovery_score_bp=9600,
    )

    assert compare_script._better_side(left, right) == "right"
    assert compare_script._better_side(tied_id_left, tied_id_right) == "left"


def test_better_side_prefers_full_dump_over_underdump_with_higher_raw_match() -> None:
    full_dump = _entry(
        Path("full.adf"),
        sector_crcs=(1, 2, 3, 4),
        track_crc16s=(10, 11),
        label="Disk",
        identification_source="adfw",
        identification_score_bp=9875,
        recovery_score_bp=9800,
        underdumped=False,
    )
    underdumped = _entry(
        Path("underdump.adf"),
        sector_crcs=(1, 2),
        track_crc16s=(10,),
        label="Disk",
        identification_source="adfw",
        identification_score_bp=10000,
        recovery_score_bp=5000,
        underdumped=True,
    )

    assert compare_script._better_side(full_dump, underdumped) == "left"


def test_pair_entries_rejects_low_coverage_partial_match_even_with_same_label() -> None:
    left_entries = (
        _entry(
            Path("full.adf"),
            sector_crcs=tuple(range(100)),
            track_crc16s=tuple(range(10)),
            label="Disk A",
        ),
    )
    right_entries = (
        _entry(
            Path("partial.adf"),
            sector_crcs=tuple(range(20)),
            track_crc16s=tuple(range(2)),
            label="Disk A",
            underdumped=True,
        ),
    )

    matches = compare_script._pair_entries(left_entries, right_entries)

    assert matches == ()


def test_better_directory_text_prefers_quality_over_raw_identification() -> None:
    left_summary = compare_script._summarize_directory(
        Path("left"),
        (
            _entry(
                Path("left-1.adf"),
                sector_crcs=(1, 2, 3, 4),
                track_crc16s=(10, 11),
                identification_source="adfw",
                identification_score_bp=9800,
                recovery_score_bp=9800,
            ),
        ),
    )
    right_summary = compare_script._summarize_directory(
        Path("right"),
        (
            _entry(
                Path("right-1.adf"),
                sector_crcs=(1, 2),
                track_crc16s=(10,),
                identification_source="adfw",
                identification_score_bp=10000,
                recovery_score_bp=5000,
                underdumped=True,
            ),
        ),
    )

    assert compare_script._better_directory_text(left_summary, right_summary) == "left"


def test_plan_and_apply_index_sync_renames_unindexed_side(tmp_path: Path) -> None:
    left_path = tmp_path / "left"
    right_path = tmp_path / "right"
    left_path.mkdir()
    right_path.mkdir()
    indexed = left_path / "001 - Indexed Dump.adf"
    plain = right_path / "Recovered Dump.adf"
    indexed.write_bytes(b"\x00")
    plain.write_bytes(b"\x00")

    left_entry = _entry(
        indexed,
        sector_crcs=(1, 2, 3),
        track_crc16s=(10, 11),
        label="Disk",
        identification_source="adfw",
        identification_score_bp=9900,
        recovery_score_bp=9900,
    )
    right_entry = _entry(
        plain,
        sector_crcs=(1, 2, 3),
        track_crc16s=(10, 11),
        label="Disk",
        identification_source="adfw",
        identification_score_bp=9800,
        recovery_score_bp=9800,
    )
    candidate = compare_script._build_pair_candidate(0, left_entry, 0, right_entry)
    match = compare_script._PairedDumpMatch(
        left=left_entry,
        right=right_entry,
        candidate=candidate,
        better_side="left",
    )

    rename_plans = compare_script._plan_index_sync((match,), left_entries=(left_entry,), right_entries=(right_entry,))

    assert len(rename_plans) == 1
    assert rename_plans[0].target_path.name == "001 - Recovered Dump.adf"

    compare_script._apply_index_sync(rename_plans)

    assert not plain.exists()
    assert rename_plans[0].target_path.exists()
