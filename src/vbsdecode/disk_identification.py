from __future__ import annotations

import os
import pickle
import tempfile
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ._database_paths import default_databases_dir
from ._source_manifest import SourceManifest, build_source_manifest
from .compressed_io import compress_bytes, decompress_bytes

_CACHE_VERSION = 1
_CACHE_NAME = "tosec.cache"
_TOSEC_PROGRESS_STEPS_PER_FILE = 2
_TOSEC_PROGRESS_CACHE_WRITE_STEPS = 1


@dataclass(frozen=True, slots=True)
class TosecEntry:
    game_name: str
    rom_name: str
    md5_hex: str
    source_dat: str


@dataclass(frozen=True, slots=True)
class TosecBuildProgress:
    current_file: int
    total_files: int
    source_path: Path
    entry_count: int
    completed_steps: int = 0
    total_steps: int = 0
    label: str = "Building TOSEC MD5 index"


@dataclass(frozen=True, slots=True)
class TosecMatch:
    game_name: str
    rom_name: str
    md5_hex: str
    source_dat: str


@dataclass(frozen=True, slots=True)
class TosecIndex:
    entries: tuple[TosecEntry, ...]
    md5_index: dict[bytes, int | tuple[int, ...]]
    source_manifest: SourceManifest

    def lookup_md5(self, md5_hex: str) -> tuple[TosecMatch, ...]:
        digest = _md5_digest_from_hex(md5_hex)
        if digest is None:
            return ()
        entry_ids = self.md5_index.get(digest)
        if entry_ids is None:
            return ()
        if isinstance(entry_ids, int):
            return (_match_from_entry(self.entries[entry_ids]),)
        return tuple(_match_from_entry(self.entries[index]) for index in entry_ids)


@dataclass(slots=True)
class TosecQueryTimings:
    load_seconds: float = 0.0
    query_seconds: float = 0.0
    load_measured: bool = False
    query_measured: bool = False


def default_tosec_dir() -> Path:
    return default_databases_dir() / "TOSEC"


def default_tosec_cache_path() -> Path:
    return default_databases_dir() / _CACHE_NAME


def load_or_build_tosec_index(
    *,
    tosec_dir: Path | None = None,
    cache_path: Path | None = None,
    progress: Callable[[TosecBuildProgress], None] | None = None,
    timings: TosecQueryTimings | None = None,
) -> TosecIndex:
    load_started = time.perf_counter() if timings is not None else 0.0
    resolved_tosec_dir = tosec_dir or default_tosec_dir()
    resolved_cache_path = cache_path or default_tosec_cache_path()
    manifest = _build_source_manifest(resolved_tosec_dir)
    cached = _load_tosec_index_from_cache(
        resolved_cache_path,
        expected_manifest=manifest,
        skip_manifest_validation=not manifest,
    )
    if cached is not None:
        if timings is not None:
            timings.load_seconds += time.perf_counter() - load_started
            timings.load_measured = True
        return cached
    index = build_tosec_index(resolved_tosec_dir, progress=progress)
    total_steps = _tosec_total_progress_steps(len(manifest))
    if progress is not None:
        progress(
            TosecBuildProgress(
                current_file=len(manifest),
                total_files=len(manifest),
                source_path=resolved_cache_path,
                entry_count=len(index.entries),
                completed_steps=max(0, total_steps - 1),
                total_steps=total_steps,
                label="Writing TOSEC MD5 cache",
            )
        )
    _write_tosec_index_cache(resolved_cache_path, index)
    if progress is not None:
        progress(
            TosecBuildProgress(
                current_file=len(manifest),
                total_files=len(manifest),
                source_path=resolved_cache_path,
                entry_count=len(index.entries),
                completed_steps=total_steps,
                total_steps=total_steps,
                label="Writing TOSEC MD5 cache",
            )
        )
    if timings is not None:
        timings.load_seconds += time.perf_counter() - load_started
        timings.load_measured = True
    return index


def build_tosec_index(tosec_dir: Path, *, progress: Callable[[TosecBuildProgress], None] | None = None) -> TosecIndex:
    dat_files = sorted(tosec_dir.glob("*.dat"))
    total_progress_steps = _tosec_total_progress_steps(len(dat_files))
    entries: list[TosecEntry] = []
    md5_index: dict[bytes, int | tuple[int, ...]] = {}

    for file_index, dat_path in enumerate(dat_files, start=1):
        file_base_step = (file_index - 1) * _TOSEC_PROGRESS_STEPS_PER_FILE
        file_entries = tuple(_iter_tosec_entries(dat_path))
        if progress is not None:
            progress(
                TosecBuildProgress(
                    current_file=file_index,
                    total_files=len(dat_files),
                    source_path=dat_path,
                    entry_count=len(entries),
                    completed_steps=file_base_step + 1,
                    total_steps=total_progress_steps,
                    label="Parsing TOSEC XML",
                )
            )
        for entry in file_entries:
            entry_index = len(entries)
            entries.append(entry)
            digest = bytes.fromhex(entry.md5_hex)
            existing = md5_index.get(digest)
            if existing is None:
                md5_index[digest] = entry_index
            elif isinstance(existing, int):
                md5_index[digest] = (existing, entry_index)
            else:
                md5_index[digest] = (*existing, entry_index)

        if progress is not None:
            progress(
                TosecBuildProgress(
                    current_file=file_index,
                    total_files=len(dat_files),
                    source_path=dat_path,
                    entry_count=len(entries),
                    completed_steps=file_base_step + _TOSEC_PROGRESS_STEPS_PER_FILE,
                    total_steps=total_progress_steps,
                    label="Building TOSEC MD5 index",
                )
            )

    return TosecIndex(
        entries=tuple(entries),
        md5_index=md5_index,
        source_manifest=_build_manifest_from_paths(dat_files),
    )


def identify_adf_by_md5(
    md5_hex: str,
    *,
    tosec_dir: Path | None = None,
    cache_path: Path | None = None,
    progress: Callable[[TosecBuildProgress], None] | None = None,
    index: TosecIndex | None = None,
    timings: TosecQueryTimings | None = None,
) -> tuple[TosecMatch, ...]:
    active_index = (
        index
        if index is not None
        else load_or_build_tosec_index(
            tosec_dir=tosec_dir,
            cache_path=cache_path,
            progress=progress,
            timings=timings,
        )
    )
    query_started = time.perf_counter() if timings is not None else 0.0
    matches = active_index.lookup_md5(md5_hex)
    if timings is not None:
        timings.query_seconds += time.perf_counter() - query_started
        timings.query_measured = True
    return matches


def _iter_tosec_entries(dat_path: Path):
    current_game_name = ""
    header_name = ""
    is_amiga_database = False
    in_header = False
    root: ET.Element | None = None
    for event, elem in ET.iterparse(dat_path, events=("start", "end")):
        if root is None:
            root = elem
        if event == "start":
            if elem.tag == "header":
                in_header = True
            elif elem.tag == "game":
                current_game_name = (elem.get("name") or "").strip()
            continue
        if event != "end":
            continue
        if elem.tag == "name" and in_header:
            header_name = (elem.text or "").strip()
            continue
        if elem.tag == "header":
            is_amiga_database = header_name.casefold().startswith("commodore amiga")
            in_header = False
            elem.clear()
            continue
        if elem.tag == "rom":
            rom_name = (elem.get("name") or "").strip()
            md5_hex = (elem.get("md5") or "").strip().lower()
            digest = _md5_digest_from_hex(md5_hex)
            if is_amiga_database and rom_name.casefold().endswith(".adf") and digest is not None:
                yield TosecEntry(
                    game_name=current_game_name,
                    rom_name=rom_name,
                    md5_hex=md5_hex,
                    source_dat=dat_path.name,
                )
            elem.clear()
            continue
        if elem.tag == "game":
            elem.clear()
            if root is not None:
                root.clear()


def _load_tosec_index_from_cache(
    cache_path: Path,
    *,
    expected_manifest: SourceManifest,
    skip_manifest_validation: bool = False,
) -> TosecIndex | None:
    if not cache_path.exists():
        return None
    try:
        payload = pickle.loads(decompress_bytes(cache_path.read_bytes()))
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("version") != _CACHE_VERSION:
        return None
    manifest = payload.get("source_manifest")
    if not skip_manifest_validation and manifest != expected_manifest:
        return None
    entries = payload.get("entries")
    md5_index = payload.get("md5_index")
    if not isinstance(entries, tuple) or not isinstance(md5_index, dict):
        return None
    try:
        return TosecIndex(entries=entries, md5_index=md5_index, source_manifest=manifest)
    except Exception:
        return None


def _write_tosec_index_cache(cache_path: Path, index: TosecIndex) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": _CACHE_VERSION,
        "source_manifest": index.source_manifest,
        "entries": index.entries,
        "md5_index": index.md5_index,
    }
    fd, temp_name = tempfile.mkstemp(prefix=cache_path.stem + ".", suffix=".tmp", dir=str(cache_path.parent))
    temp_path = Path(temp_name)
    os.close(fd)
    try:
        temp_path.write_bytes(compress_bytes(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)))
        temp_path.replace(cache_path)
    finally:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)


def _build_source_manifest(tosec_dir: Path) -> SourceManifest:
    return _build_manifest_from_paths(sorted(tosec_dir.glob("*.dat")))


def _build_manifest_from_paths(paths: list[Path]) -> SourceManifest:
    return build_source_manifest(paths)


def _tosec_total_progress_steps(total_files: int) -> int:
    return total_files * _TOSEC_PROGRESS_STEPS_PER_FILE + _TOSEC_PROGRESS_CACHE_WRITE_STEPS


def _md5_digest_from_hex(md5_hex: str) -> bytes | None:
    normalized = md5_hex.strip().lower()
    if len(normalized) != 32:
        return None
    try:
        return bytes.fromhex(normalized)
    except ValueError:
        return None


def _match_from_entry(entry: TosecEntry) -> TosecMatch:
    return TosecMatch(
        game_name=entry.game_name,
        rom_name=entry.rom_name,
        md5_hex=entry.md5_hex,
        source_dat=entry.source_dat,
    )
