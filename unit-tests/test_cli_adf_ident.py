from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from vbsdecode import cli_adf_ident
from vbsdecode.disk_identification import TosecMatch


def test_detect_bad_sectors_marks_only_sectors_with_marker() -> None:
    marker_sector = bytearray(b"\x00" * 512)
    marker_sector[: len(cli_adf_ident._BAD_SECTOR_MARKER)] = cli_adf_ident._BAD_SECTOR_MARKER
    adf_bytes = b"\x00" * 512 + bytes(marker_sector) + b"\x00" * (9 * 512)

    bad_sectors = cli_adf_ident._detect_bad_sectors(adf_bytes)

    assert bad_sectors == ((0, 1),)


def test_main_uses_existing_identification_resolver_and_builds_new_filename(
    monkeypatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    adf_path = tmp_path / "Custom Disk.adf"
    marker_sector = bytearray(b"\x00" * 512)
    marker_sector[10 : 10 + len(cli_adf_ident._BAD_SECTOR_MARKER)] = cli_adf_ident._BAD_SECTOR_MARKER
    adf_path.write_bytes(bytes(marker_sector) + b"\x00" * (159 * 11 * 512))

    captured_request: dict[str, object] = {}

    def fake_identify_merged_disk(*, request):
        captured_request["label"] = request.label
        captured_request["correct_tracks"] = request.correct_tracks
        captured_request["bad_tracks"] = request.bad_tracks
        print("  TOSEC ID: no match")
        print("  ADF-W ID: Test Disk (1993) [100.0%]")
        return SimpleNamespace(
            label="Test Disk (1993)",
            output_label="Test Disk (1993)[ADF-W]",
            disk_identification={"selected_source": "adfw", "selected_label": "Test Disk (1993)"},
            adfw_index=request.adfw_index,
        )

    monkeypatch.setattr(cli_adf_ident, "_identify_merged_disk", fake_identify_merged_disk)

    rc = cli_adf_ident.main([str(adf_path)])

    output = capsys.readouterr().out
    assert rc == 0
    assert captured_request["label"] == "Custom Disk"
    assert captured_request["correct_tracks"] == 159
    assert captured_request["bad_tracks"] == 1
    assert "New filename: Test Disk (1993)[u][b 0].adf" in output


def test_main_expands_wildcards_and_preloads_indexes_once(
    monkeypatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    first = tmp_path / "one.adf"
    second = tmp_path / "two.adf"
    first.write_bytes(b"\x00" * 512)
    second.write_bytes(b"\x00" * 512)

    preload_calls: list[tuple[bool, bool, bool]] = []
    seen_paths: list[Path] = []

    monkeypatch.setattr(
        cli_adf_ident,
        "_preload_identification_indexes",
        lambda **kwargs: (
            preload_calls.append((kwargs["identify_disk"], kwargs["brief"], kwargs["preload_adfw"]))
            or ("tosec", "adfw")
        ),
    )

    def fake_identify_adf_path(input_path: Path, **kwargs):
        seen_paths.append(input_path)
        assert kwargs["preloaded_tosec_index"] == "tosec"
        assert kwargs["preloaded_adfw_index"] == "adfw"
        return cli_adf_ident._AdfIdentifyResult(
            input_path=input_path,
            label=input_path.stem,
            output_label=input_path.stem,
            disk_identification=None,
            bad_sector_list=(),
            underdumped=False,
        )

    monkeypatch.setattr(cli_adf_ident, "_identify_adf_path", fake_identify_adf_path)

    rc = cli_adf_ident.main([str(tmp_path / "*.adf"), "--time"])

    output = capsys.readouterr().out
    assert rc == 0
    assert preload_calls == [(True, False, True)]
    assert seen_paths == [first.resolve(), second.resolve()]
    assert "[1/2] Identifying" in output
    assert "[2/2] Identifying" in output


def test_main_prints_preload_and_query_timings(
    monkeypatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    first = tmp_path / "one.adf"
    second = tmp_path / "two.adf"
    first.write_bytes(b"\x00" * 512)
    second.write_bytes(b"\x00" * 512)

    def fake_preload(**kwargs):
        kwargs["tosec_timings"].load_seconds = 0.125
        kwargs["tosec_timings"].load_measured = True
        kwargs["adfw_timings"].load_seconds = 1.5
        kwargs["adfw_timings"].load_measured = True
        return "tosec", "adfw"

    monkeypatch.setattr(cli_adf_ident, "_preload_identification_indexes", fake_preload)

    def fake_identify_adf_path(input_path: Path, **kwargs):
        tosec_timings = cli_adf_ident.TosecQueryTimings(query_seconds=0.002, query_measured=True)
        adfw_timings = cli_adf_ident.AdfwQueryTimings(
            prepare_seconds=0.25,
            prepare_measured=True,
            prepare_adf_crc32_seconds=0.01,
            prepare_adf_crc32_measured=True,
            prepare_doscopy_crc32_seconds=0.09,
            prepare_doscopy_crc32_measured=True,
            prepare_bamcopy_crc32_seconds=0.12,
            prepare_bamcopy_crc32_measured=True,
            prepare_track_signatures_seconds=0.03,
            prepare_track_signatures_measured=True,
            adf_crc32_query_seconds=0.001,
            adf_crc32_query_measured=True,
            doscopy_crc32_query_seconds=0.002,
            doscopy_crc32_query_measured=True,
            bamcopy_crc32_query_seconds=0.003,
            bamcopy_crc32_query_measured=True,
            similarity_query_seconds=0.05,
            similarity_query_measured=True,
            postprocess_seconds=0.7,
            postprocess_measured=True,
            filter_threshold_seconds=0.004,
            filter_threshold_measured=True,
            candidate_extension_seconds=0.6,
            candidate_extension_measured=True,
            payload_seconds=0.08,
            payload_measured=True,
            summary_seconds=0.016,
            summary_measured=True,
            total_seconds=1.0,
            total_measured=True,
        )
        return cli_adf_ident._AdfIdentifyResult(
            input_path=input_path,
            label=input_path.stem,
            output_label=input_path.stem,
            disk_identification=None,
            bad_sector_list=(),
            underdumped=False,
            tosec_timings=tosec_timings,
            adfw_timings=adfw_timings,
        )

    monkeypatch.setattr(cli_adf_ident, "_identify_adf_path", fake_identify_adf_path)

    rc = cli_adf_ident.main([str(tmp_path / "*.adf"), "--time"])

    output = capsys.readouterr().out
    assert rc == 0
    assert "Identification DB preload:" in output
    assert "TOSEC ready: 0.125s" in output
    assert "ADF-W ready: 1.500s" in output
    assert "TOSEC: load db skipped, query 0.002s" in output
    assert "ADF-W: load db skipped, total 1.000s" in output
    assert "ADF-W prep: total=0.250s" in output
    assert "ADF-W query: adf_crc32=0.001s, doscopy=0.002s, bamcopy=0.003s, track_similarity=0.050s" in output
    assert "ADF-W post: total=0.700s (filter=0.004s, extend=0.600s, payload=0.080s, summary=0.016s)" in output


def test_main_skips_adfw_metadata_for_tosec_exact_match(
    monkeypatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    adf_path = tmp_path / "Jaguar.adf"
    adf_path.write_bytes(b"\x00" * 512)

    def fake_identify_adf_by_md5(md5_hex: str, **kwargs):
        timings = kwargs.get("timings")
        if timings is not None:
            timings.query_measured = True
        return (
            TosecMatch(
                game_name="Jaguar XJ220 (1992)(Core)(Disk 2 of 2)[cr SR]",
                rom_name="Jaguar XJ220.adf",
                md5_hex=md5_hex,
                source_dat="TOSEC.dat",
            ),
        )

    monkeypatch.setattr(cli_adf_ident, "identify_adf_by_md5", fake_identify_adf_by_md5)
    monkeypatch.setattr(
        cli_adf_ident,
        "build_adf_identification_metadata",
        lambda *args, **kwargs: pytest.fail("unexpected ADF-W metadata build"),
    )
    monkeypatch.setattr(
        cli_adf_ident,
        "load_or_build_adfw_index",
        lambda **kwargs: pytest.fail("unexpected ADF-W index load"),
    )
    monkeypatch.setattr(
        cli_adf_ident,
        "identify_adf_with_adfw",
        lambda *args, **kwargs: pytest.fail("unexpected ADF-W query"),
    )

    rc = cli_adf_ident.main([str(adf_path), "--time"])

    output = capsys.readouterr().out
    assert rc == 0
    assert "TOSEC ID: Jaguar XJ220 (1992)(Core)(Disk 2 of 2)[cr SR]" in output
    assert "ADF-W ID:" not in output
    assert "ADF-W: skipped (TOSEC exact match)" in output


def test_main_hides_query_timings_without_time(
    monkeypatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    adf_path = tmp_path / "Custom Disk.adf"
    adf_path.write_bytes(b"\x00" * 512)

    monkeypatch.setattr(
        cli_adf_ident,
        "_identify_adf_path",
        lambda input_path, **kwargs: cli_adf_ident._AdfIdentifyResult(
            input_path=input_path,
            label=input_path.stem,
            output_label=input_path.stem,
            disk_identification=None,
            bad_sector_list=(),
            underdumped=False,
            tosec_timings=cli_adf_ident.TosecQueryTimings(query_seconds=0.002, query_measured=True),
            adfw_timings=cli_adf_ident.AdfwQueryTimings(total_seconds=1.0, total_measured=True),
        ),
    )

    rc = cli_adf_ident.main([str(adf_path)])

    output = capsys.readouterr().out
    assert rc == 0
    assert "New filename: Custom Disk.adf" in output
    assert "TOSEC:" not in output
    assert "ADF-W:" not in output


def test_main_prints_adfw_candidate_filename_below_threshold(
    monkeypatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    adf_path = tmp_path / "file.adf"
    adf_path.write_bytes(b"\x00" * (160 * 11 * 512))

    monkeypatch.setattr(
        cli_adf_ident,
        "_identify_adf_path",
        lambda input_path, **kwargs: cli_adf_ident._AdfIdentifyResult(
            input_path=input_path,
            label="file",
            output_label="file",
            disk_identification={
                "selected_source": "adfw",
                "selected_label": "Pinball Fantasies (1992)(21st Century)(Disk 1 of 3)[cr SP]",
                "selected_similarity_ratio": 0.594,
                "adfw": {"best_match": {"similarity_ratio": 0.594}},
            },
            bad_sector_list=(),
            underdumped=False,
        ),
    )

    rc = cli_adf_ident.main([str(adf_path)])

    output = capsys.readouterr().out
    assert rc == 0
    assert "New filename: Pinball Fantasies (1992)(21st Century)(Disk 1 of 3)[cr SP][ADF-W 59.4%].adf" in output
    assert "Not renamed, 59.4% is below the 85.0% apply threshold (rerun with --threshold 59)" in output


@pytest.mark.parametrize("ratio", [0.85, 0.994, 1.0])
@pytest.mark.parametrize("rename", [False, True])
def test_main_does_not_report_threshold_rejection_for_accepted_name(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str], ratio: float, rename: bool
) -> None:
    adf_path = tmp_path / "003 - Old name.adf"
    adf_path.write_bytes(bytes(512))
    label = "Battletoads (1994)(Mindscape)(Disk 2 of 2)"
    monkeypatch.setattr(
        cli_adf_ident,
        "_identify_adf_path",
        lambda input_path, **kwargs: cli_adf_ident._AdfIdentifyResult(
            input_path=input_path,
            label="003 - " + label,
            output_label=label + "[ADF-W]",
            disk_identification={
                "selected_source": "adfw",
                "selected_label": label,
                "selected_similarity_ratio": ratio,
                "adfw": {"best_match": {"similarity_ratio": ratio}},
            },
            bad_sector_list=(),
            underdumped=False,
        ),
    )

    assert cli_adf_ident.main([str(adf_path), *(["--rename"] if rename else [])]) == 0

    output = capsys.readouterr().out
    assert "below the" not in output
    assert "--threshold" not in output
    if rename:
        assert "rerun with --rename" not in output
        assert "Renamed to:" in output
        assert not adf_path.exists()
    else:
        assert "Not renamed (rerun with --rename to apply)" in output
        assert adf_path.read_bytes() == bytes(512)


def test_main_rename_changes_file_to_identified_output_label(
    monkeypatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    adf_path = tmp_path / "Custom Disk.adf"
    adf_path.write_bytes(b"\x00" * 512)

    monkeypatch.setattr(
        cli_adf_ident,
        "_identify_adf_path",
        lambda input_path, **kwargs: cli_adf_ident._AdfIdentifyResult(
            input_path=input_path,
            label="Test Disk (1993)",
            output_label="Test Disk (1993)[ADF-W]",
            disk_identification={"selected_source": "adfw"},
            bad_sector_list=(),
            underdumped=False,
        ),
    )

    rc = cli_adf_ident.main([str(adf_path), "--rename"])

    output = capsys.readouterr().out
    renamed_path = tmp_path / "Test Disk (1993)[ADF-W].adf"
    assert rc == 0
    assert renamed_path.exists()
    assert not adf_path.exists()
    assert f"Renamed to: {renamed_path}" in output


def test_main_rename_uses_unique_target_when_identified_name_exists(
    monkeypatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    adf_path = tmp_path / "Custom Disk.adf"
    adf_path.write_bytes(b"\x00" * 512)
    occupied_path = tmp_path / "Test Disk (1993)[ADF-W].adf"
    occupied_path.write_bytes(b"\x01" * 512)

    monkeypatch.setattr(
        cli_adf_ident,
        "_identify_adf_path",
        lambda input_path, **kwargs: cli_adf_ident._AdfIdentifyResult(
            input_path=input_path,
            label="Test Disk (1993)",
            output_label="Test Disk (1993)[ADF-W]",
            disk_identification={"selected_source": "adfw"},
            bad_sector_list=(),
            underdumped=False,
        ),
    )

    rc = cli_adf_ident.main([str(adf_path), "--rename"])

    output = capsys.readouterr().out
    renamed_path = tmp_path / "Test Disk (1993)[ADF-W] (1).adf"
    assert rc == 0
    assert occupied_path.exists()
    assert renamed_path.exists()
    assert not adf_path.exists()
    assert f"Renamed to: {renamed_path}" in output


def test_main_rename_skips_when_name_unchanged(
    monkeypatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    adf_path = tmp_path / "Test Disk (1993)[ADF-W].adf"
    adf_path.write_bytes(b"\x00" * 512)

    monkeypatch.setattr(
        cli_adf_ident,
        "_identify_adf_path",
        lambda input_path, **kwargs: cli_adf_ident._AdfIdentifyResult(
            input_path=input_path,
            label="Test Disk (1993)",
            output_label="Test Disk (1993)[ADF-W]",
            disk_identification={"selected_source": "adfw"},
            bad_sector_list=(),
            underdumped=False,
        ),
    )

    rc = cli_adf_ident.main([str(adf_path), "--rename"])

    output = capsys.readouterr().out
    assert rc == 0
    assert adf_path.exists()
    assert "Rename: skipped (name unchanged)" in output


def test_final_output_label_adds_vbss_bad_sector_suffix() -> None:
    label = cli_adf_ident._final_output_label("Test Disk (1993)[ADF-W]", ((0, 0), (0, 1)))

    assert label == "Test Disk (1993)[ADF-W][b 0-1]"


def test_final_output_label_adds_underdump_tag() -> None:
    label = cli_adf_ident._final_output_label("Test Disk (1993)[ADF-W]", (), underdumped=True)

    assert label == "Test Disk (1993)[ADF-W][u]"


def test_final_output_label_replaces_existing_bad_sector_suffix() -> None:
    label = cli_adf_ident._final_output_label(
        "Global Gladiators (1993)(Virgin)(Disk 1 of 2)[ADF-W 99.3%][b 0,1,2]",
        tuple((0, sector_nr) for sector_nr in range(11)),
    )

    assert label == "Global Gladiators (1993)(Virgin)(Disk 1 of 2)[ADF-W 99.3%][b 0-10]"


def test_existing_bad_sector_tag_extracts_both_forms() -> None:
    assert cli_adf_ident._existing_bad_sector_tag("049 - K240-1 [ADF-W 99.4%][b 859]") == "[b 859]"
    assert cli_adf_ident._existing_bad_sector_tag("x [b 145,167]") == "[b 145,167]"
    assert cli_adf_ident._existing_bad_sector_tag("y [b 134 sectors]") == "[b 134 sectors]"
    assert cli_adf_ident._existing_bad_sector_tag("no bad tag") is None
    assert cli_adf_ident._existing_bad_sector_tag("z [BAD]") is None


def test_final_output_label_preserves_existing_bad_sector_tag_over_detected_markers() -> None:
    # vbss recorded [b 859] (no in-image marker), adfid detects nothing: keep the
    # original tag verbatim instead of dropping it or recomputing from markers.
    label = cli_adf_ident._final_output_label(
        "K240 v1.886 (1994-05-20)(Gremlin)(M3)(Disk 1 of 3)[cr TRZ][m][ADF-W 99.4%]",
        (),
        preserved_bad_tag="[b 859]",
    )

    assert label == "K240 v1.886 (1994-05-20)(Gremlin)(M3)(Disk 1 of 3)[cr TRZ][m][ADF-W 99.4%][b 859]"


def test_final_output_label_preserved_tag_wins_over_recomputed_marker_list() -> None:
    label = cli_adf_ident._final_output_label(
        "Some Game (1992)(Pub)[ADF-W 90.0%]",
        tuple((0, sector_nr) for sector_nr in range(11)),
        preserved_bad_tag="[b 134 sectors]",
    )

    assert label == "Some Game (1992)(Pub)[ADF-W 90.0%][b 134 sectors]"


def test_numeric_index_prefix_only_matches_digit_dash_prefix() -> None:
    assert cli_adf_ident._numeric_index_prefix("049 - K240-1 [b 859]") == "049"
    assert cli_adf_ident._numeric_index_prefix("162 - Disk5") == "162"
    assert cli_adf_ident._numeric_index_prefix("K240-1") is None
    assert cli_adf_ident._numeric_index_prefix("Test Disk (1993)") is None


def test_final_output_label_keeps_numeric_index_prefix_on_identified_name() -> None:
    label = cli_adf_ident._final_output_label(
        "K240 v1.886 (1994-05-20)(Gremlin)(M3)(Disk 1 of 3)[cr TRZ][m][ADF-W 99.4%]",
        (),
        preserved_bad_tag="[b 859]",
        index_prefix="049",
    )

    assert label == "049 - K240 v1.886 (1994-05-20)(Gremlin)(M3)(Disk 1 of 3)[cr TRZ][m][ADF-W 99.4%][b 859]"


def test_print_unapplied_adfw_notice_explains_and_hints_threshold(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli_adf_ident._print_unapplied_adfw_notice(
        disk_identification={
            "selected_source": "adfw",
            "selected_label": "64 Plus 4 i Amiga Public Domain Pack #02 (1991-02)(ABUK)(PL)",
            "selected_similarity_ratio": 0.63125,
        },
        resolved_label="030 - PD Pack #2",
        threshold=0.85,
    )

    out = capsys.readouterr().out
    assert "Not renamed, 63.1% is below the 85.0% apply threshold" in out
    assert "(rerun with --threshold 63)" in out


def test_print_unapplied_adfw_notice_silent_when_label_applied(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli_adf_ident._print_unapplied_adfw_notice(
        disk_identification={
            "selected_source": "adfw",
            "selected_label": "Theme Park (1994)(Electronic Arts)",
            "selected_similarity_ratio": 0.97,
        },
        resolved_label="Theme Park (1994)(Electronic Arts)",
        threshold=0.9,
    )

    assert capsys.readouterr().out == ""


def test_main_threshold_must_be_percent(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    adf_path = tmp_path / "Custom Disk.adf"
    adf_path.write_bytes(b"\x00" * 512)

    with pytest.raises(SystemExit):
        cli_adf_ident.main([str(adf_path), "--threshold", "150"])

    assert "--threshold must be a percent between 0 and 100" in capsys.readouterr().err


def test_main_builds_quarterback_fallback_label_for_ndos_without_match(
    monkeypatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    adf_path = tmp_path / "053 - NDOS [QB backup disk 02].adf"
    adf_path.write_bytes(b"Qb02" + (b"\x00" * ((160 * 11 * 512) - 4)))

    monkeypatch.setattr(
        cli_adf_ident,
        "_identify_merged_disk",
        lambda *, request: SimpleNamespace(
            label=request.label,
            output_label=request.output_label,
            disk_identification=None,
            adfw_index=request.adfw_index,
        ),
    )

    rc = cli_adf_ident.main([str(adf_path)])

    output = capsys.readouterr().out
    assert rc == 0
    assert "New filename: 053 - Backup volume (Quarterback 5-6 backup)(Disk 02).adf" in output


def test_main_rename_formats_antique_quarterback_label_without_match(
    monkeypatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    adf_path = tmp_path / "083 - Lotustri.hd - Lotustr1 [QB backup disk 01].adf"
    adf_path.write_bytes(b"QB01" + (b"\x00" * ((160 * 11 * 512) - 4)))

    monkeypatch.setattr(
        cli_adf_ident,
        "_identify_merged_disk",
        lambda *, request: SimpleNamespace(
            label=request.label,
            output_label=request.output_label,
            disk_identification=None,
            adfw_index=request.adfw_index,
        ),
    )

    rc = cli_adf_ident.main([str(adf_path), "--rename"])

    output = capsys.readouterr().out
    renamed_path = tmp_path / "083 - Lotustri.hd - Lotustr1 (Quarterback 4 backup)(Disk 01).adf"
    assert rc == 0
    assert renamed_path.exists()
    assert not adf_path.exists()
    assert "New filename: 083 - Lotustri.hd - Lotustr1 (Quarterback 4 backup)(Disk 01).adf" in output
    assert f"Renamed to: {renamed_path}" in output


def test_final_output_label_does_not_double_numeric_index_prefix_on_kept_backup() -> None:
    # ADF-W kept the already-identified backup label, which still carries the
    # "023 - " prefix; the canonical prefix must be applied exactly once.
    label = cli_adf_ident._final_output_label(
        "023 - Reach for the Skies v1.0D3 (1993-04-05)(Virgin)(Disk 1 of 3)[cr QTX][ADF-W 98.8%]",
        (),
        preserved_bad_tag="[b 1252]",
        index_prefix="023",
    )

    assert label == ("023 - Reach for the Skies v1.0D3 (1993-04-05)(Virgin)(Disk 1 of 3)[cr QTX][ADF-W 98.8%][b 1252]")


def test_final_output_label_heals_already_doubled_numeric_index_prefix() -> None:
    label = cli_adf_ident._final_output_label(
        "023 - 023 - Reach for the Skies v1.0D3 (1993-04-05)(Virgin)(Disk 1 of 3)[cr QTX][ADF-W 98.8%]",
        (),
        preserved_bad_tag="[b 1252]",
        index_prefix="023",
    )

    assert label == ("023 - Reach for the Skies v1.0D3 (1993-04-05)(Virgin)(Disk 1 of 3)[cr QTX][ADF-W 98.8%][b 1252]")


def test_main_rename_keeps_numeric_index_prefix_in_target_name(
    monkeypatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    adf_path = tmp_path / "049 - K240-1 [b 859].adf"
    adf_path.write_bytes(b"\x00" * 512)

    monkeypatch.setattr(
        cli_adf_ident,
        "_identify_adf_path",
        lambda input_path, **kwargs: cli_adf_ident._AdfIdentifyResult(
            input_path=input_path,
            label="K240 v1.886 (1994-05-20)(Gremlin)(M3)(Disk 1 of 3)[cr TRZ][m]",
            output_label="K240 v1.886 (1994-05-20)(Gremlin)(M3)(Disk 1 of 3)[cr TRZ][m][ADF-W 99.4%]",
            disk_identification={"selected_source": "adfw"},
            bad_sector_list=(),
            underdumped=False,
        ),
    )

    rc = cli_adf_ident.main([str(adf_path), "--rename"])

    output = capsys.readouterr().out
    renamed_path = tmp_path / (
        "049 - K240 v1.886 (1994-05-20)(Gremlin)(M3)(Disk 1 of 3)[cr TRZ][m][ADF-W 99.4%][b 859].adf"
    )
    assert rc == 0
    assert renamed_path.exists()
    assert not adf_path.exists()
    assert (
        "New filename: 049 - K240 v1.886 (1994-05-20)(Gremlin)(M3)(Disk 1 of 3)[cr TRZ][m][ADF-W 99.4%][b 859].adf"
        in output
    )
    assert f"Renamed to: {renamed_path}" in output


def test_main_rename_includes_bad_sector_suffix_in_target_name(
    monkeypatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    adf_path = tmp_path / "Custom Disk.adf"
    adf_path.write_bytes(b"\x00" * 512)

    monkeypatch.setattr(
        cli_adf_ident,
        "_identify_adf_path",
        lambda input_path, **kwargs: cli_adf_ident._AdfIdentifyResult(
            input_path=input_path,
            label="Test Disk (1993)",
            output_label="Test Disk (1993)[ADF-W]",
            disk_identification={"selected_source": "adfw"},
            bad_sector_list=((0, 0),),
            underdumped=False,
        ),
    )

    rc = cli_adf_ident.main([str(adf_path), "--rename"])

    output = capsys.readouterr().out
    renamed_path = tmp_path / "Test Disk (1993)[ADF-W][b 0].adf"
    assert rc == 0
    assert renamed_path.exists()
    assert "New filename: Test Disk (1993)[ADF-W][b 0].adf" in output
    assert f"Renamed to: {renamed_path}" in output


def test_main_rename_includes_underdump_tag_in_target_name(
    monkeypatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    adf_path = tmp_path / "Custom Disk.adf"
    adf_path.write_bytes(b"\x00" * 512)

    monkeypatch.setattr(
        cli_adf_ident,
        "_identify_adf_path",
        lambda input_path, **kwargs: cli_adf_ident._AdfIdentifyResult(
            input_path=input_path,
            label="Test Disk (1993)",
            output_label="Test Disk (1993)[ADF-W]",
            disk_identification={"selected_source": "adfw"},
            bad_sector_list=(),
            underdumped=True,
        ),
    )

    rc = cli_adf_ident.main([str(adf_path), "--rename"])

    output = capsys.readouterr().out
    renamed_path = tmp_path / "Test Disk (1993)[ADF-W][u].adf"
    assert rc == 0
    assert renamed_path.exists()
    assert "New filename: Test Disk (1993)[ADF-W][u].adf" in output
    assert f"Renamed to: {renamed_path}" in output
