from __future__ import annotations

from pathlib import Path

from vbsdecode.compressed_io import decompress_bytes
from vbsdecode.disk_identification import (
    TosecBuildProgress,
    build_tosec_index,
    default_tosec_cache_path,
    load_or_build_tosec_index,
)


def test_default_tosec_cache_path_points_to_databases_directory() -> None:
    cache_path = default_tosec_cache_path()

    assert cache_path.parent.name == "databases"
    assert cache_path.name == "tosec.cache"


def _write_tosec_dat(
    path: Path,
    *,
    game_name: str,
    roms: list[tuple[str, str]],
    header_name: str = "Commodore Amiga - Games",
) -> None:
    rom_xml = "\n".join(f'    <rom name="{rom_name}" size="901120" md5="{md5_hex}" />' for rom_name, md5_hex in roms)
    path.write_text(
        "\n".join(
            (
                "<datafile>",
                "  <header>",
                f"    <name>{header_name}</name>",
                "  </header>",
                f'  <game name="{game_name}">',
                rom_xml,
                "  </game>",
                "</datafile>",
            )
        ),
        encoding="utf-8",
    )


def test_build_tosec_index_parses_md5_entries_and_keeps_duplicates(tmp_path: Path) -> None:
    tosec_dir = tmp_path / "TOSEC"
    tosec_dir.mkdir()
    _write_tosec_dat(
        tosec_dir / "sample.dat",
        game_name="Alpha Disk",
        roms=[
            ("alpha.adf", "0123456789abcdef0123456789abcdef"),
            ("alpha-alt.adf", "0123456789abcdef0123456789abcdef"),
            ("broken.adf", "not-an-md5"),
        ],
    )
    progress_events: list[TosecBuildProgress] = []

    index = build_tosec_index(tosec_dir, progress=progress_events.append)

    matches = index.lookup_md5("0123456789abcdef0123456789abcdef")
    assert [match.rom_name for match in matches] == ["alpha.adf", "alpha-alt.adf"]
    assert [match.game_name for match in matches] == ["Alpha Disk", "Alpha Disk"]
    assert len(index.entries) == 2
    assert progress_events[-1].current_file == 1
    assert progress_events[-1].total_files == 1
    assert progress_events[-1].entry_count == 2
    assert progress_events[-1].completed_steps < progress_events[-1].total_steps


def test_build_tosec_index_keeps_only_amiga_adf_entries(tmp_path: Path) -> None:
    tosec_dir = tmp_path / "TOSEC"
    tosec_dir.mkdir()
    _write_tosec_dat(
        tosec_dir / "amiga.dat",
        game_name="Amiga Disk",
        roms=[
            ("amiga.adf", "0123456789abcdef0123456789abcdef"),
            ("amiga.exe", "abcdefabcdefabcdefabcdefabcdefab"),
        ],
    )
    _write_tosec_dat(
        tosec_dir / "other.dat",
        game_name="Other Disk",
        roms=[("other.adf", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")],
        header_name="Nintendo - Games",
    )

    index = build_tosec_index(tosec_dir)

    assert [(entry.source_dat, entry.rom_name) for entry in index.entries] == [("amiga.dat", "amiga.adf")]


def test_load_or_build_tosec_index_uses_pickle_cache_and_rebuilds_after_source_change(tmp_path: Path) -> None:
    tosec_dir = tmp_path / "TOSEC"
    tosec_dir.mkdir()
    cache_path = tmp_path / "build" / "tosec-cache.pickle"
    dat_path = tosec_dir / "sample.dat"
    _write_tosec_dat(
        dat_path,
        game_name="Alpha Disk",
        roms=[("alpha.adf", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")],
    )

    first_progress: list[TosecBuildProgress] = []
    first_index = load_or_build_tosec_index(tosec_dir=tosec_dir, cache_path=cache_path, progress=first_progress.append)
    assert first_index.lookup_md5("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")[0].game_name == "Alpha Disk"
    assert first_progress
    assert first_progress[-2].completed_steps < first_progress[-2].total_steps
    assert first_progress[-1].completed_steps == first_progress[-1].total_steps
    assert first_progress[-1].label == "Writing TOSEC MD5 cache"
    payload = decompress_bytes(cache_path.read_bytes())
    payload = __import__("pickle").loads(payload)
    assert isinstance(payload, dict)
    assert payload["version"] == 1

    second_progress: list[TosecBuildProgress] = []
    second_index = load_or_build_tosec_index(
        tosec_dir=tosec_dir, cache_path=cache_path, progress=second_progress.append
    )
    assert second_index.lookup_md5("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")[0].rom_name == "alpha.adf"
    assert second_progress == []

    _write_tosec_dat(
        dat_path,
        game_name="Beta Disk",
        roms=[("beta.adf", "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb")],
    )
    third_progress: list[TosecBuildProgress] = []
    third_index = load_or_build_tosec_index(tosec_dir=tosec_dir, cache_path=cache_path, progress=third_progress.append)
    assert third_index.lookup_md5("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb")[0].game_name == "Beta Disk"
    assert third_progress
    assert third_progress[-1].completed_steps == third_progress[-1].total_steps


def test_load_or_build_tosec_index_uses_cache_without_manifest_when_source_dir_is_empty(tmp_path: Path) -> None:
    source_tosec_dir = tmp_path / "source-TOSEC"
    source_tosec_dir.mkdir()
    cache_only_tosec_dir = tmp_path / "cache-only-TOSEC"
    cache_only_tosec_dir.mkdir()
    cache_path = tmp_path / "build" / "tosec-cache.pickle"

    _write_tosec_dat(
        source_tosec_dir / "sample.dat",
        game_name="Alpha Disk",
        roms=[("alpha.adf", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")],
    )
    load_or_build_tosec_index(tosec_dir=source_tosec_dir, cache_path=cache_path)

    progress_events: list[TosecBuildProgress] = []
    index = load_or_build_tosec_index(
        tosec_dir=cache_only_tosec_dir,
        cache_path=cache_path,
        progress=progress_events.append,
    )

    assert index.lookup_md5("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")[0].game_name == "Alpha Disk"
    assert progress_events == []
