from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
from dataclasses import replace
from pathlib import Path

import pytest


def _load_compare_script_module():
    module_name = "compare_dump_directories_script"
    if module_name in sys.modules:
        return sys.modules[module_name]
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "compare-dump-directories.py"
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


compare_script = _load_compare_script_module()


def test_quick_identification_prefers_tosec_tag_over_adfw_score() -> None:
    assert compare_script._identification_from_filename(Path("Disk[ADF-W 99.4%].adf")) == ("adfw", 9940)
    assert compare_script._identification_from_filename(Path("Disk[TOSEC][ADF-W 99.4%].adf")) == ("tosec", 10000)
    assert compare_script._identification_from_filename(Path("Disk[ADF-W].adf")) == ("adfw", 10000)


def test_quick_bad_sector_count_from_filename() -> None:
    assert compare_script._bad_sector_count_from_filename(Path("Disk.adf")) == 0
    assert compare_script._bad_sector_count_from_filename(Path("Disk[b 0,171,512-513,527].adf")) == 5
    assert compare_script._bad_sector_count_from_filename(Path("Disk[b 38 sectors].adf")) == 38


def test_quick_label_from_filename_strips_quality_tags() -> None:
    label = compare_script._label_from_filename(Path("001 - Disk[TOSEC][ADF-W 99.4%][b 1-2][u].adf"))

    assert label == "001 - Disk"


def test_default_pairing_matches_identical_images_outside_old_window(tmp_path: Path) -> None:
    left_path = tmp_path / "153 - North & South.adf"
    right_path = tmp_path / "North & South.adf"
    left_path.write_bytes(b"north south".ljust(512, b"\x00"))
    right_path.write_bytes(left_path.read_bytes())
    other_path = tmp_path / "Other.adf"
    other_path.write_bytes(b"other".ljust(512, b"\x00"))
    left = _dump(left_path, 0)
    other = _dump(other_path, 1)
    right = _dump(right_path, 1)
    pairs = compare_script._pair_dumps((left,), (other,) * 10 + (right,))
    assert len(pairs) == 1
    assert pairs[0].right == right


def _dump(path: Path, directory_index: int = 0):
    return compare_script._AnalyzedDump(
        directory_index,
        0,
        compare_script._quick_analyze_adf_path(path),
        compare_script._whole_file_crc32(path),
        compare_script._sector_md5s(path.read_bytes()),
    )


def _analyze(directory: Path, *, quick: bool = True, token: str = "test", load_indexes=None):
    return compare_script._analyze_directory(
        0,
        directory,
        preloaded_tosec_index=None,
        preloaded_adfw_index=None,
        brief=True,
        quick=quick,
        analysis_token=token,
        load_indexes=load_indexes,
    )


def test_sector_md5s_include_trailing_partial_sector() -> None:
    data = b"a" * 512 + b"tail"
    assert compare_script._sector_md5s(data) == (
        hashlib.md5(b"a" * 512).digest(),
        hashlib.md5(b"tail").digest(),
    )


def test_warm_cache_does_not_read_or_hash_adfs(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "Disk[TOSEC].adf"
    path.write_bytes(b"a" * 1024)
    cold = _analyze(tmp_path)

    def forbidden(*args, **kwargs):
        pytest.fail("warm cache must not read ADFs or recalculate hashes")

    monkeypatch.setattr(Path, "read_bytes", forbidden)
    monkeypatch.setattr(compare_script, "_sector_md5s", forbidden)
    monkeypatch.setattr(compare_script, "_quick_analyze_adf_path", forbidden)
    assert _analyze(tmp_path) == cold


def test_modified_file_invalidates_only_its_cache(tmp_path: Path, monkeypatch) -> None:
    changed = tmp_path / "Changed.adf"
    unchanged = tmp_path / "Unchanged.adf"
    changed.write_bytes(b"a" * 512)
    unchanged.write_bytes(b"b" * 512)
    cold = _analyze(tmp_path)
    stamp = changed.stat()
    changed.write_bytes(b"c" * 512)
    os.utime(changed, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 1_000_000_000))
    original = Path.read_bytes
    reads = []

    def counted_read(path):
        reads.append(path)
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", counted_read)
    warm = _analyze(tmp_path)
    assert reads == [changed]
    assert cold.dumps[0].sector_md5s != warm.dumps[0].sector_md5s
    assert cold.dumps[1] == warm.dumps[1]


def test_analysis_token_change_reuses_sector_hashes(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "Disk.adf"
    path.write_bytes(b"a" * 512)
    cold = _analyze(tmp_path, token="old")

    def forbidden(*args, **kwargs):
        pytest.fail("analysis invalidation must preserve cached sector hashes")

    monkeypatch.setattr(compare_script, "_sector_md5s", forbidden)
    assert _analyze(tmp_path, token="new") == cold


def test_full_analysis_is_cached_separately_and_indexes_load_only_on_miss(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "Disk.adf"
    path.write_bytes(b"a" * 512)
    _analyze(tmp_path, token="quick")
    calls = []

    def identify(path, **kwargs):
        calls.append(path)
        return replace(
            compare_script._quick_analyze_adf_path(path, kwargs["adf_bytes"]),
            label="verified",
            identification_source="tosec",
            identification_score_bp=10000,
        )

    def load_indexes():
        calls.append("indexes")
        return None, None

    monkeypatch.setattr(compare_script, "_analyze_adf_path", identify)
    cold = _analyze(tmp_path, quick=False, token="full", load_indexes=load_indexes)
    assert calls == ["indexes", path]
    calls.clear()
    assert _analyze(tmp_path, quick=False, token="full", load_indexes=load_indexes) == cold
    assert calls == []
    assert cold.dumps[0].entry.label == "verified"
    assert _analyze(tmp_path, token="quick").dumps[0].entry.label == "Disk"


def test_matching_uses_sector_position_not_unordered_hashes(tmp_path: Path) -> None:
    left = tmp_path / "Left.adf"
    right = tmp_path / "Right.adf"
    left.write_bytes(b"a" * 512 + b"b" * 512)
    right.write_bytes(b"b" * 512 + b"a" * 512)
    assert compare_script._pair_dumps((_dump(left),), (_dump(right),)) == ()


@pytest.mark.parametrize(("changed_sectors", "expected_pairs"), [(0, 1), (1, 1), (2, 0)])
def test_sector_similarity_threshold(tmp_path: Path, changed_sectors: int, expected_pairs: int) -> None:
    left = tmp_path / "Left.adf"
    right = tmp_path / "Right.adf"
    left.write_bytes(b"a" * (512 * 20))
    right.write_bytes(b"b" * (512 * changed_sectors) + b"a" * (512 * (20 - changed_sectors)))
    pairs = compare_script._pair_dumps((_dump(left),), (_dump(right),))
    assert len(pairs) == expected_pairs
    if pairs:
        assert pairs[0].candidate.matching_sectors == 20 - changed_sectors


@pytest.mark.parametrize("partial_sector_count", [1, 4, 9, 10])
@pytest.mark.parametrize("reverse", [False, True])
def test_partial_image_matches_using_shared_sector_similarity(
    tmp_path: Path, partial_sector_count: int, reverse: bool
) -> None:
    left = tmp_path / "Left.adf"
    right = tmp_path / "Right.adf"
    left.write_bytes(b"a" * (512 * 20))
    right.write_bytes(b"a" * (512 * partial_sector_count))
    left_dump, right_dump = _dump(left), _dump(right)
    if reverse:
        left_dump, right_dump = right_dump, left_dump
    pairs = compare_script._pair_dumps((left_dump,), (right_dump,))
    assert len(pairs) == 1
    assert pairs[0].candidate.sector_match_bp == partial_sector_count * 10000 // 20
    assert pairs[0].candidate.shared_sector_match_bp == 10000
    assert not pairs[0].identical_crc


@pytest.mark.parametrize(("changed_sectors", "expected_pairs"), [(1, 1), (2, 0)])
def test_short_underdump_requires_nearly_identical_shared_sectors(
    tmp_path: Path, changed_sectors: int, expected_pairs: int
) -> None:
    full = tmp_path / "Full.adf"
    partial = tmp_path / "Partial.adf"
    full.write_bytes(b"a" * (512 * 200))
    partial.write_bytes(b"b" * (512 * changed_sectors) + b"a" * (512 * (50 - changed_sectors)))
    assert len(compare_script._pair_dumps((_dump(full),), (_dump(partial),))) == expected_pairs


def test_exact_md5_wins_over_partial_match_and_crc_collision(tmp_path: Path) -> None:
    left = tmp_path / "Left.adf"
    partial = tmp_path / "Partial.adf"
    exact = tmp_path / "Exact.adf"
    left.write_bytes(b"a" * (512 * 20))
    partial.write_bytes(b"a" * (512 * 10))
    exact.write_bytes(left.read_bytes())
    pairs = compare_script._pair_dumps((_dump(left),), (_dump(partial), _dump(exact)))
    assert pairs[0].right.entry.path == exact
    collision = replace(_dump(partial), adf_crc32=_dump(left).adf_crc32)
    assert not compare_script._pair_dumps((_dump(left),), (collision,))[0].identical_crc


def test_posting_index_matches_exhaustive_sector_counts(tmp_path: Path) -> None:
    dumps = []
    for ordinal in range(8):
        path = tmp_path / f"{ordinal}.adf"
        path.write_bytes(bytes([ordinal % 3]) * (512 * (10 + ordinal)))
        dumps.append(_dump(path))
    left, right = tuple(dumps[:4]), tuple(reversed(dumps[4:]))
    expected = []
    for left_index, left_dump in enumerate(left):
        for right_index, right_dump in enumerate(right):
            matches = sum(
                first == second for first, second in zip(left_dump.sector_md5s, right_dump.sector_md5s, strict=False)
            )
            candidate = compare_script._SectorMatch(
                left_index,
                right_index,
                matches,
                max(len(left_dump.sector_md5s), len(right_dump.sector_md5s)),
                min(len(left_dump.sector_md5s), len(right_dump.sector_md5s)),
                left_dump.entry.md5_hex == right_dump.entry.md5_hex,
            )
            if candidate.is_plausible:
                expected.append(candidate)
    expected.sort(key=lambda candidate: candidate.pairing_key, reverse=True)
    used_left, used_right, selected = set(), set(), []
    for candidate in expected:
        if candidate.left_index not in used_left and candidate.right_index not in used_right:
            selected.append(candidate)
            used_left.add(candidate.left_index)
            used_right.add(candidate.right_index)
    assert [pair.candidate for pair in compare_script._pair_dumps(left, right)] == selected
