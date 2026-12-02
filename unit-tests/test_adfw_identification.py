from __future__ import annotations

import binascii
import hashlib
from pathlib import Path

import vbsdecode.adfw_identification as adfw_identification
from vbsdecode.adfw_identification import (
    AdfTrackMetadata,
    AdfwBuildProgress,
    AdfwQueryTimings,
    build_adf_identification_metadata,
    build_adfw_index,
    build_adfw_index_for_file,
    compute_adfw_track_signatures,
    default_adfw_cache_path,
    identify_adf_with_adfw,
    identify_adf_with_adfw_metadata,
    load_or_build_adfw_index,
)
from vbsdecode.amigados_verify import DOS_ROOT_BLOCK_INDEX
from vbsdecode.compressed_io import decompress_bytes


def test_default_adfw_cache_path_points_to_databases_directory() -> None:
    cache_path = default_adfw_cache_path()

    assert cache_path.parent.name == "databases"
    assert cache_path.name == "adfw.cache"


def _make_adf_bytes(*, cylinders: int = 80) -> bytes:
    chunks: list[bytes] = []
    for cylinder_nr in range(cylinders):
        for side in range(2):
            seed = (cylinder_nr * 17 + side * 53) & 0xFF
            chunks.append(bytes((seed + offset) & 0xFF for offset in range(11 * 512)))
    return b"".join(chunks)


def _signature_blob(adf_bytes: bytes) -> str:
    signatures = compute_adfw_track_signatures(adf_bytes)
    return "".join(
        f"{signatures[index].crc16:04X}{signatures[index + 1].crc16:04X}0000" for index in range(0, len(signatures), 2)
    )


def _write_adfw_db(path: Path, rows: list[tuple[str, str, str, str, str]]) -> None:
    lines = ["ADF database v12"]
    lines.extend(";".join(row) for row in rows)
    path.write_text("\n".join(lines), encoding="utf-8")


def _set_normal_block_checksum(block: bytearray, *, checksum_offset: int) -> None:
    block[checksum_offset : checksum_offset + 4] = b"\x00\x00\x00\x00"
    total = 0
    for offset in range(0, len(block), 4):
        if offset == checksum_offset:
            continue
        total = (total + int.from_bytes(block[offset : offset + 4], "big", signed=False)) & 0xFFFFFFFF
    block[checksum_offset : checksum_offset + 4] = ((-total) & 0xFFFFFFFF).to_bytes(4, "big", signed=False)


def _make_dos_adf_bytes() -> bytes:
    adf_bytes = bytearray(_make_adf_bytes())
    root_offset = DOS_ROOT_BLOCK_INDEX * 512
    root_block = bytearray(512)
    root_block[0:4] = (2).to_bytes(4, "big", signed=False)
    root_block[312:316] = (0xFFFFFFFF).to_bytes(4, "big", signed=False)
    root_block[316:320] = (881).to_bytes(4, "big", signed=False)
    root_block[508:512] = (1).to_bytes(4, "big", signed=True)
    _set_normal_block_checksum(root_block, checksum_offset=20)
    adf_bytes[root_offset : root_offset + 512] = root_block

    bitmap_offset = 881 * 512
    bitmap_block = bytearray(512)
    _set_normal_block_checksum(bitmap_block, checksum_offset=0)
    adf_bytes[bitmap_offset : bitmap_offset + 512] = bitmap_block
    return bytes(adf_bytes)


def test_build_adfw_index_parses_rows_and_identifies_by_crc16_similarity(tmp_path: Path) -> None:
    adfw_dir = tmp_path / "ADF-W"
    adfw_dir.mkdir()
    adf_bytes = _make_adf_bytes()
    signature_blob = _signature_blob(adf_bytes)
    _write_adfw_db(
        adfw_dir / "sample.db",
        [(signature_blob, "00000000" + "0" * 32, "!", "0", "Project-X (1992)(Team 17)(Disk 1 of 4)[cr SR]")],
    )
    progress_events: list[AdfwBuildProgress] = []

    index = build_adfw_index(adfw_dir, progress=progress_events.append)
    matches = identify_adf_with_adfw(adf_bytes, index=index)

    assert len(index.disk_names) == 1
    assert progress_events[-1].current_file == 1
    assert progress_events[-1].total_files == 1
    assert progress_events[-1].entry_count == 1
    assert progress_events[-1].completed_steps < progress_events[-1].total_steps
    assert matches[0].name == "Project-X (1992)(Team 17)(Disk 1 of 4)[cr SR]"
    assert matches[0].disk_id == 0
    assert matches[0].matched_tracks == 160
    assert matches[0].similarity_ratio == 1.0


def test_build_adf_identification_metadata_captures_hashes_and_track_checksums() -> None:
    adf_bytes = _make_dos_adf_bytes()

    metadata = build_adf_identification_metadata(adf_bytes)

    assert metadata.adf_size == len(adf_bytes)
    assert metadata.bootblock_dword0 == int.from_bytes(adf_bytes[:4], "big", signed=False)
    assert metadata.rootblock_disk_name is None
    assert metadata.md5_hex == hashlib.md5(adf_bytes).hexdigest()
    assert metadata.adf_crc32 == (binascii.crc32(adf_bytes) & 0xFFFFFFFF)
    assert metadata.doscopy_crc32 == adfw_identification._calculate_adf_doscopy_crc32(adf_bytes)
    assert metadata.bamcopy_crc32 == adfw_identification._calculate_adf_bamcopy_crc32(adf_bytes)
    assert len(metadata.tracks) == 160
    assert all(isinstance(track, AdfTrackMetadata) for track in metadata.tracks)


def test_load_or_build_adfw_index_uses_pickle_cache_and_rebuilds_after_source_change(tmp_path: Path) -> None:
    adfw_dir = tmp_path / "ADF-W"
    adfw_dir.mkdir()
    cache_path = tmp_path / "build" / "adfw-cache.pickle"
    adf_bytes = _make_adf_bytes()
    _write_adfw_db(
        adfw_dir / "sample.db",
        [(_signature_blob(adf_bytes), "00000000" + "0" * 32, "!", "0", "Alpha Disk")],
    )

    first_progress: list[AdfwBuildProgress] = []
    first_index = load_or_build_adfw_index(adfw_dir=adfw_dir, cache_path=cache_path, progress=first_progress.append)
    assert first_index.disk_names[0] == "Alpha Disk"
    assert first_index.frequent_prefixes == ()
    assert first_progress
    assert first_progress[-2].completed_steps < first_progress[-2].total_steps
    assert first_progress[-1].completed_steps == first_progress[-1].total_steps
    assert first_progress[-1].label == "Writing ADF-W cache"
    payload = decompress_bytes(cache_path.read_bytes())
    payload = __import__("pickle").loads(payload)
    assert isinstance(payload, dict)
    assert payload["version"] == adfw_identification._CACHE_VERSION
    assert payload["frequent_prefixes"] == ()

    second_progress: list[AdfwBuildProgress] = []
    second_index = load_or_build_adfw_index(adfw_dir=adfw_dir, cache_path=cache_path, progress=second_progress.append)
    assert second_index.disk_names[0] == "Alpha Disk"
    assert second_progress == []

    beta_bytes = _make_adf_bytes()
    mutated = bytearray(beta_bytes)
    mutated[0] ^= 0x5A
    beta_bytes = bytes(mutated)
    _write_adfw_db(
        adfw_dir / "sample.db",
        [(_signature_blob(beta_bytes), "00000000" + "0" * 32, "!", "0", "Beta Disk")],
    )

    third_progress: list[AdfwBuildProgress] = []
    third_index = load_or_build_adfw_index(adfw_dir=adfw_dir, cache_path=cache_path, progress=third_progress.append)
    assert third_index.disk_names[0] == "Beta Disk"
    assert third_progress
    assert third_progress[-1].completed_steps == third_progress[-1].total_steps


def test_load_or_build_adfw_index_uses_cache_without_manifest_when_source_dir_is_empty(tmp_path: Path) -> None:
    source_adfw_dir = tmp_path / "source-ADF-W"
    source_adfw_dir.mkdir()
    cache_only_adfw_dir = tmp_path / "cache-only-ADF-W"
    cache_only_adfw_dir.mkdir()
    cache_path = tmp_path / "build" / "adfw-cache.pickle"
    adf_bytes = _make_adf_bytes()

    _write_adfw_db(
        source_adfw_dir / "sample.db",
        [(_signature_blob(adf_bytes), "00000000" + "0" * 32, "!", "0", "Alpha Disk")],
    )
    load_or_build_adfw_index(adfw_dir=source_adfw_dir, cache_path=cache_path)

    progress_events: list[AdfwBuildProgress] = []
    index = load_or_build_adfw_index(
        adfw_dir=cache_only_adfw_dir,
        cache_path=cache_path,
        progress=progress_events.append,
    )

    assert index.disk_names[0] == "Alpha Disk"
    assert progress_events == []


def test_build_adfw_index_collects_frequent_multi_segment_prefixes(tmp_path: Path) -> None:
    adfw_dir = tmp_path / "ADF-W"
    adfw_dir.mkdir()
    adf_bytes = _make_adf_bytes()
    signature_blob = _signature_blob(adf_bytes)
    repeated_rows = [
        (
            signature_blob,
            f"{index:08X}" + "0" * 32,
            "!",
            "0",
            f"Warez scene - Abaddon Games #2 - ECS - Title {index:02d}",
        )
        for index in range(21)
    ]
    repeated_rows.append(
        (signature_blob, "FFFFFFFF" + "0" * 32, "!", "0", "UFO - Enemy Unknown (1994)(MicroProse)(Disk 1 of 4)")
    )
    _write_adfw_db(adfw_dir / "sample.db", repeated_rows)

    index = build_adfw_index(adfw_dir)

    assert "Warez scene - Abaddon Games #2" in index.frequent_prefixes
    assert "Warez scene - Abaddon Games #2 - ECS" in index.frequent_prefixes
    assert "UFO" not in index.frequent_prefixes


def test_build_adfw_index_collects_frequent_single_segment_prefix_only_for_diverse_suffixes(tmp_path: Path) -> None:
    adfw_dir = tmp_path / "ADF-W"
    adfw_dir.mkdir()
    adf_bytes = _make_adf_bytes()
    signature_blob = _signature_blob(adf_bytes)
    rows: list[tuple[str, str, str, str, str]] = []
    for index in range(21):
        rows.append(
            (
                signature_blob,
                f"{index:08X}" + "0" * 32,
                "!",
                "0",
                f"Yori's Unrenamed part 101 - Title {index:02d}",
            )
        )
    for index in range(21, 42):
        rows.append(
            (
                signature_blob,
                f"{index:08X}" + "0" * 32,
                "!",
                "0",
                f"UFO - Enemy Unknown (1995)(MicroProse)(M3)(Disk {(index - 20):d} of 21)",
            )
        )
    _write_adfw_db(adfw_dir / "sample.db", rows)

    index = build_adfw_index(adfw_dir)

    assert "Yori's Unrenamed part 101" in index.frequent_prefixes
    assert "UFO" not in index.frequent_prefixes


def test_build_adfw_index_rejects_title_prefixes_even_with_many_suffix_variants(tmp_path: Path) -> None:
    adfw_dir = tmp_path / "ADF-W"
    adfw_dir.mkdir()
    adf_bytes = _make_adf_bytes()
    signature_blob = _signature_blob(adf_bytes)
    rows: list[tuple[str, str, str, str, str]] = []
    for index in range(21):
        rows.append(
            (
                signature_blob,
                f"{index:08X}" + "0" * 32,
                "!",
                "0",
                f"Xenon 2 - Megablast Variant {index:02d} (1989)(Image Works)(Disk 1 of 2)",
            )
        )
    _write_adfw_db(adfw_dir / "sample.db", rows)

    index = build_adfw_index(adfw_dir)

    assert "Xenon 2" not in index.frequent_prefixes


def test_identify_adf_with_adfw_prefers_descriptive_name_and_filters_low_similarity(tmp_path: Path) -> None:
    adfw_dir = tmp_path / "ADF-W"
    adfw_dir.mkdir()
    cache_path = tmp_path / "build" / "adfw-cache.pickle"
    adf_bytes = _make_adf_bytes()
    alias_name = "simon6"
    full_name = "Simon the Sorcerer (1993)(Adventure Soft)(AGA)(Disk 6 of 9)[cr CSL]"

    weak_bytes = bytearray(adf_bytes)
    for cylinder_nr in range(20):
        offset = cylinder_nr * 2 * 11 * 512
        weak_bytes[offset] ^= 0xFF
        weak_bytes[offset + 11 * 512] ^= 0xFF
    weak_bytes = bytes(weak_bytes)

    _write_adfw_db(
        adfw_dir / "sample.db",
        [
            (_signature_blob(adf_bytes), "00000000" + "0" * 32, "!", "0", alias_name),
            (_signature_blob(adf_bytes), "00000000" + "0" * 32, "!", "0", full_name),
            (_signature_blob(weak_bytes), "00000000" + "0" * 32, "!", "0", "Weak Match"),
        ],
    )

    matches = identify_adf_with_adfw(adf_bytes, adfw_dir=adfw_dir, cache_path=cache_path, similarity_threshold=0.8)

    assert [match.name for match in matches[:2]] == [full_name, alias_name]
    assert all(match.name != "Weak Match" for match in matches)


def test_identify_adf_with_adfw_prefers_exact_adf_crc32_before_track_similarity(tmp_path: Path) -> None:
    adfw_dir = tmp_path / "ADF-W"
    adfw_dir.mkdir()
    cache_path = tmp_path / "build" / "adfw-cache.pickle"
    adf_bytes = _make_adf_bytes()
    mutated = bytearray(adf_bytes)
    mutated[0] ^= 0x5A
    mutated = bytes(mutated)
    exact_crc32 = f"{(binascii.crc32(adf_bytes) & 0xFFFFFFFF):08X}"
    _write_adfw_db(
        adfw_dir / "sample.db",
        [
            (
                _signature_blob(mutated),
                exact_crc32 + "0" * 32,
                "!",
                "0",
                "Lotus III - The Ultimate Challenge (1992)(Gremlin)(Disk 1 of 2)",
            )
        ],
    )

    matches = identify_adf_with_adfw(
        adf_bytes,
        adfw_dir=adfw_dir,
        cache_path=cache_path,
        similarity_threshold=0.99,
    )

    assert len(matches) == 1
    assert matches[0].name == "Lotus III - The Ultimate Challenge (1992)(Gremlin)(Disk 1 of 2)"
    assert matches[0].matched_tracks == 160
    assert matches[0].similarity_ratio == 1.0


def test_identify_adf_with_adfw_records_exact_crc32_timings(tmp_path: Path) -> None:
    adfw_dir = tmp_path / "ADF-W"
    adfw_dir.mkdir()
    cache_path = tmp_path / "build" / "adfw-cache.pickle"
    adf_bytes = _make_adf_bytes()
    mutated = bytearray(adf_bytes)
    mutated[0] ^= 0x5A
    mutated = bytes(mutated)
    exact_crc32 = f"{(binascii.crc32(adf_bytes) & 0xFFFFFFFF):08X}"
    _write_adfw_db(
        adfw_dir / "sample.db",
        [(_signature_blob(mutated), exact_crc32 + "0" * 32, "!", "0", "Exact CRC32 Disk")],
    )

    timings = AdfwQueryTimings()
    matches = identify_adf_with_adfw(adf_bytes, adfw_dir=adfw_dir, cache_path=cache_path, timings=timings)

    assert len(matches) == 1
    assert timings.load_measured is True
    assert timings.prepare_adf_crc32_measured is True
    assert timings.adf_crc32_query_measured is True
    assert timings.prepare_doscopy_crc32_measured is True
    assert timings.prepare_bamcopy_crc32_measured is True
    assert timings.prepare_track_signatures_measured is True
    assert timings.doscopy_crc32_query_measured is False
    assert timings.bamcopy_crc32_query_measured is False
    assert timings.similarity_query_measured is False


def test_doscopy_crc32_uses_adfw_mask_and_preserves_volume_modification_date() -> None:
    original = _make_adf_bytes()
    assert adfw_identification._calculate_adf_doscopy_crc32(original) == 0x705C9B3B

    modified = bytearray(original)
    root_offset = DOS_ROOT_BLOCK_INDEX * 512
    modified[:1024] = bytes(1024)
    for field_offset in (20, 312, 420, 424, 428, 484, 488, 492):
        modified[root_offset + field_offset : root_offset + field_offset + 4] = bytes(4)
    modified[root_offset + 432 : root_offset + 464] = bytes(32)
    assert adfw_identification._calculate_adf_doscopy_crc32(bytes(modified)) == 0x705C9B3B

    modified[root_offset + 472] ^= 1
    assert adfw_identification._calculate_adf_doscopy_crc32(bytes(modified)) != 0x705C9B3B


def test_bamcopy_crc32_normalizes_root_and_only_free_sectors() -> None:
    data = bytearray(_make_dos_adf_bytes())
    bitmap_offset = 881 * 512
    bitmap = bytearray(data[bitmap_offset : bitmap_offset + 512])
    bitmap[4:8] = (1).to_bytes(4, "big")
    _set_normal_block_checksum(bitmap, checksum_offset=0)
    data[bitmap_offset : bitmap_offset + 512] = bitmap
    assert adfw_identification._calculate_adf_bamcopy_crc32(bytes(data)) == 0x1760B679

    data[2 * 512 : 3 * 512] = bytes(512)
    root_offset = DOS_ROOT_BLOCK_INDEX * 512
    root = bytearray(data[root_offset : root_offset + 512])
    root[484:488] = (12345).to_bytes(4, "big")
    _set_normal_block_checksum(root, checksum_offset=20)
    data[root_offset : root_offset + 512] = root
    assert adfw_identification._calculate_adf_bamcopy_crc32(bytes(data)) == 0x1760B679

    data[3 * 512] ^= 1
    assert adfw_identification._calculate_adf_bamcopy_crc32(bytes(data)) != 0x1760B679


def test_identify_adf_with_adfw_prefers_exact_doscopy_crc32_before_track_similarity(tmp_path: Path) -> None:
    adfw_dir = tmp_path / "ADF-W"
    adfw_dir.mkdir()
    cache_path = tmp_path / "build" / "adfw-cache.pickle"
    adf_bytes = _make_adf_bytes()
    mutated = bytearray(adf_bytes)
    mutated[0] ^= 0x5A
    mutated = bytes(mutated)
    doscopy_crc32 = adfw_identification._calculate_adf_doscopy_crc32(adf_bytes)
    assert doscopy_crc32 is not None
    _write_adfw_db(
        adfw_dir / "sample.db",
        [
            (
                _signature_blob(mutated),
                "00000000" + f"{doscopy_crc32:08X}" + "0" * 24,
                "!",
                "0",
                "533_v-lab 4.0 - 1dysk",
            )
        ],
    )

    matches = identify_adf_with_adfw(
        adf_bytes,
        adfw_dir=adfw_dir,
        cache_path=cache_path,
        similarity_threshold=0.99,
    )

    assert len(matches) == 1
    assert matches[0].name == "533_v-lab 4.0 - 1dysk"
    assert matches[0].match_method == "doscopy"
    assert matches[0].matched_tracks == 160
    assert matches[0].similarity_ratio == 1.0


def test_identify_adf_with_adfw_prefers_exact_bamcopy_crc32_before_track_similarity(tmp_path: Path) -> None:
    adfw_dir = tmp_path / "ADF-W"
    adfw_dir.mkdir()
    cache_path = tmp_path / "build" / "adfw-cache.pickle"
    adf_bytes = _make_dos_adf_bytes()
    mutated = bytearray(adf_bytes)
    mutated[0] ^= 0x5A
    mutated = bytes(mutated)
    bamcopy_crc32 = adfw_identification._calculate_adf_bamcopy_crc32(adf_bytes)
    assert bamcopy_crc32 is not None
    _write_adfw_db(
        adfw_dir / "sample.db",
        [
            (
                _signature_blob(mutated),
                "00000000" + "00000000" + f"{bamcopy_crc32:08X}" + "0" * 16,
                "!",
                "0",
                "Saint Dragon (1990)(Storm)",
            )
        ],
    )

    matches = identify_adf_with_adfw(
        adf_bytes,
        adfw_dir=adfw_dir,
        cache_path=cache_path,
        similarity_threshold=0.99,
    )

    assert len(matches) == 1
    assert matches[0].name == "Saint Dragon (1990)(Storm)"
    assert matches[0].match_method == "bamcopy"
    assert matches[0].matched_tracks == 160
    assert matches[0].similarity_ratio == 1.0


def test_bamcopy_match_survives_similarity_merge_with_missing_free_sector(tmp_path: Path) -> None:
    data = bytearray(_make_dos_adf_bytes())
    bitmap_offset = 881 * 512
    bitmap = bytearray(data[bitmap_offset : bitmap_offset + 512])
    bitmap[4:8] = (1).to_bytes(4, "big")
    _set_normal_block_checksum(bitmap, checksum_offset=0)
    data[bitmap_offset : bitmap_offset + 512] = bitmap
    original = bytes(data)
    bamcopy_crc = adfw_identification._calculate_adf_bamcopy_crc32(original)
    assert bamcopy_crc is not None
    _write_adfw_db(
        tmp_path / "sample.db",
        [(_signature_blob(original), f"0000000000000000{bamcopy_crc:08X}", "!", "0", "Copy (1993)(Test)")],
    )
    data[2 * 512 : 3 * 512] = adfw_identification._BAD_SECTOR_MARKER
    metadata = build_adf_identification_metadata(bytes(data))
    assert metadata.ignored_track_nrs == (0,)

    matches = identify_adf_with_adfw_metadata(
        metadata,
        index=build_adfw_index(tmp_path),
        include_similarity_matches_for_exact=True,
    )

    assert matches[0].match_method == "bamcopy"
    assert matches[0].similarity_ratio == 1.0
    assert metadata.ignored_track_nrs == (0,)


def test_identify_adf_with_adfw_records_similarity_timings(tmp_path: Path) -> None:
    adfw_dir = tmp_path / "ADF-W"
    adfw_dir.mkdir()
    adf_bytes = _make_adf_bytes()
    _write_adfw_db(
        adfw_dir / "sample.db",
        [(_signature_blob(adf_bytes), "00000000" + "0" * 32, "!", "0", "Similarity Disk")],
    )
    index = build_adfw_index(adfw_dir)

    timings = AdfwQueryTimings()
    matches = identify_adf_with_adfw(adf_bytes, index=index, timings=timings)

    assert len(matches) == 1
    assert timings.load_measured is False
    assert timings.prepare_adf_crc32_measured is True
    assert timings.prepare_doscopy_crc32_measured is True
    assert timings.prepare_bamcopy_crc32_measured is True
    assert timings.prepare_track_signatures_measured is True
    assert timings.adf_crc32_query_measured is True
    assert timings.doscopy_crc32_query_measured is True
    assert timings.bamcopy_crc32_query_measured is False
    assert timings.similarity_query_measured is True


def test_identify_adf_with_adfw_metadata_matches_byte_based_query(tmp_path: Path) -> None:
    adfw_dir = tmp_path / "ADF-W"
    adfw_dir.mkdir()
    adf_bytes = _make_adf_bytes()
    _write_adfw_db(
        adfw_dir / "sample.db",
        [(_signature_blob(adf_bytes), "00000000" + "0" * 32, "!", "0", "Similarity Disk")],
    )
    index = build_adfw_index(adfw_dir)
    metadata = build_adf_identification_metadata(adf_bytes)

    byte_matches = identify_adf_with_adfw(adf_bytes, index=index)
    metadata_matches = identify_adf_with_adfw_metadata(metadata, index=index)

    assert metadata_matches == byte_matches


def test_identify_adf_with_adfw_counts_bad_tracks_per_cylinder(tmp_path: Path) -> None:
    adfw_dir = tmp_path / "ADF-W"
    adfw_dir.mkdir()
    adf_bytes = _make_adf_bytes()
    _write_adfw_db(
        adfw_dir / "sample.db",
        [(_signature_blob(adf_bytes), "00000000" + "0" * 32, "!", "0", "Superfrog (1993)(Team 17)(Disk 1 of 4)")],
    )
    index = build_adfw_index(adfw_dir)

    track_size = 11 * 512
    one_bad_track = bytearray(adf_bytes)
    one_bad_track[0:track_size] = b"\x00" * track_size
    one_bad_track = bytes(one_bad_track)

    matches = identify_adf_with_adfw(
        one_bad_track,
        index=index,
        present_track_nrs=tuple(range(160)),
        ignored_track_nrs=(0,),
    )

    assert matches[0].matched_tracks == 159
    assert matches[0].total_tracks == 160
    assert matches[0].similarity_ratio == 159 / 160


def test_identify_adf_with_adfw_excludes_missing_tracks_from_partial_query(tmp_path: Path) -> None:
    adfw_dir = tmp_path / "ADF-W"
    adfw_dir.mkdir()
    track_size = 11 * 512
    present_track_count = 56
    partial_adf = bytearray(_make_adf_bytes())
    partial_adf[present_track_count * track_size :] = b"\x00" * ((160 - present_track_count) * track_size)
    partial_adf = bytes(partial_adf)
    _write_adfw_db(
        adfw_dir / "sample.db",
        [(_signature_blob(partial_adf), "00000000" + "0" * 32, "!", "0", "Partial Disk")],
    )
    index = build_adfw_index(adfw_dir)

    matches = identify_adf_with_adfw(
        partial_adf,
        index=index,
        similarity_threshold=0.0,
        present_track_nrs=tuple(range(present_track_count)),
    )

    assert matches[0].matched_tracks == present_track_count
    assert matches[0].total_tracks == 160
    assert matches[0].similarity_ratio == present_track_count / 160


def test_identify_adf_with_adfw_reports_similarity_ratio_when_exact_query_ignores_bad_track(
    tmp_path: Path,
) -> None:
    adfw_dir = tmp_path / "ADF-W"
    adfw_dir.mkdir()
    adf_bytes = _make_adf_bytes()
    track_size = 11 * 512
    masked_bad_track = bytearray(adf_bytes)
    masked_bad_track[0:track_size] = b"\x00" * track_size
    masked_bad_track = bytes(masked_bad_track)
    exact_crc32 = f"{(binascii.crc32(masked_bad_track) & 0xFFFFFFFF):08X}"
    _write_adfw_db(
        adfw_dir / "sample.db",
        [
            (
                _signature_blob(adf_bytes),
                exact_crc32 + "0" * 32,
                "!",
                "0",
                "Jurassic Park v1.00 (1993)(Ocean)(M5)(Disk 1 of 5)[cr PDX]",
            )
        ],
    )
    index = build_adfw_index(adfw_dir)
    metadata = build_adf_identification_metadata(masked_bad_track)

    matches = identify_adf_with_adfw_metadata(
        metadata,
        index=index,
        present_track_nrs=tuple(range(160)),
        ignored_track_nrs=(0,),
        include_similarity_matches_for_exact=True,
    )

    assert matches[0].matched_tracks == 159
    assert matches[0].total_tracks == 160
    assert matches[0].similarity_ratio == 159 / 160


def test_identify_adf_with_adfw_counts_zero_crc16_query_tracks(tmp_path: Path) -> None:
    adfw_dir = tmp_path / "ADF-W"
    adfw_dir.mkdir()
    adf_bytes = bytearray(_make_adf_bytes())
    track_size = 11 * 512
    zero_track_numbers = list(range(150, 160))
    for track_nr in zero_track_numbers:
        start = track_nr * track_size
        adf_bytes[start : start + track_size] = b"\x00" * track_size
    adf_bytes = bytes(adf_bytes)
    zero_crc_tracks = [
        signature.track_nr for signature in compute_adfw_track_signatures(adf_bytes) if signature.crc16 == 0
    ]
    assert zero_crc_tracks == zero_track_numbers

    _write_adfw_db(
        adfw_dir / "sample.db",
        [(_signature_blob(adf_bytes), "00000000" + "0" * 32, "!", "0", "Trailing Blank Tracks")],
    )

    index = build_adfw_index(adfw_dir)
    matches = identify_adf_with_adfw(adf_bytes, index=index)

    assert matches[0].matched_tracks == 160
    assert matches[0].total_tracks == 160
    assert matches[0].similarity_ratio == 1.0

    two_bad_tracks_same_cylinder = bytearray(adf_bytes)
    two_bad_tracks_same_cylinder[0:track_size] = b"\x00" * track_size
    two_bad_tracks_same_cylinder[track_size : track_size * 2] = b"\x00" * track_size
    two_bad_tracks_same_cylinder = bytes(two_bad_tracks_same_cylinder)

    matches = identify_adf_with_adfw(
        two_bad_tracks_same_cylinder,
        index=index,
        present_track_nrs=tuple(range(160)),
        ignored_track_nrs=(0, 1),
    )

    assert matches[0].matched_tracks == 159
    assert matches[0].total_tracks == 160
    assert matches[0].similarity_ratio == 159 / 160


def test_build_adfw_index_skips_all_zero_crc16_buckets(tmp_path: Path) -> None:
    adfw_dir = tmp_path / "ADF-W"
    adfw_dir.mkdir()
    zero_signature_blob = "0" * (80 * 12)
    _write_adfw_db(
        adfw_dir / "sample.db",
        [
            (zero_signature_blob, "12345678" + "0" * 32, "!", "0", "Blank Disk"),
            (zero_signature_blob[:-12] + "ABCD12340010", "23456789" + "0" * 32, "!", "0", "Single Track Disk"),
        ],
    )

    index = build_adfw_index(adfw_dir)

    assert len(index.disk_names) == 2
    assert sum(index.crc16_offsets[value + 1] - index.crc16_offsets[value] for value in range(65536)) == 2


def test_build_adfw_index_for_file_limits_to_one_source(tmp_path: Path) -> None:
    adfw_dir = tmp_path / "ADF-W"
    adfw_dir.mkdir()
    adf_bytes = _make_adf_bytes()
    signature_blob = _signature_blob(adf_bytes)
    first = adfw_dir / "first.db"
    second = adfw_dir / "second.db"
    _write_adfw_db(first, [(signature_blob, "00000000" + "0" * 32, "!", "0", "Alpha")])
    _write_adfw_db(second, [(signature_blob, "00000000" + "0" * 32, "!", "0", "Beta")])

    index = build_adfw_index_for_file(first)

    assert index.disk_names == ("Alpha",)
