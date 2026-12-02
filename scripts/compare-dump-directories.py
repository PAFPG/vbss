from __future__ import annotations

# ruff: noqa: E402, I001

import argparse
from collections import Counter, defaultdict
import datetime as dt
import hashlib
import importlib.util
import json
import re
import sqlite3
import sys
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(ROOT / "src"))


def _load_recovered_backups_module() -> None:
    module_name = "compare_recovered_backups"
    spec = importlib.util.spec_from_file_location(module_name, SCRIPT_DIR / "compare-recovered-backups.py")
    if spec is None or spec.loader is None:
        raise ImportError("could not load compare-recovered-backups.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)


_load_recovered_backups_module()

from compare_recovered_backups import (  # noqa: PLC2701
    _ADF_SECTOR_SIZE,
    _DirectorySummary,
    _EntryAnalysis,
    _FULL_ADF_SECTOR_COUNT,
    _FULL_ADF_SIZE,
    _analyze_adf_path,
    _entry_identification_text,
    _extract_index_prefix,
    _format_score_percent,
    _iter_adf_paths,
    _score_basis_points,
    _summarize_directory,
)
from vbsdecode._identification_preload import _preload_identification_indexes
from vbsdecode.adfw_identification import AdfwIndex
from vbsdecode.disk_identification import TosecIndex

_ADFW_TAG_PATTERN = re.compile(r"\[ADF-W(?:\s+(?P<percent>\d+(?:\.\d+)?)%)?\]", re.IGNORECASE)
_BAD_SECTOR_TAG_PATTERN = re.compile(r"\[b\s+(?P<body>[^\]]+)\]", re.IGNORECASE)
_QUALITY_TAG_PATTERN = re.compile(r"\[(?:TOSEC|ADF-W(?:\s+\d+(?:\.\d+)?%)?|b\s+[^\]]+|nc\s+[^\]]+|u)\]", re.IGNORECASE)
_BAD_SECTOR_RANGE_PATTERN = re.compile(r"(?P<start>\d+)(?:\s*-\s*(?P<end>\d+))?")
_CACHE_NAME = ".adf-compare-cache.sqlite3"


def _file_stamp(path: Path) -> tuple[int, int, int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino


def _analysis_token(*, quick: bool) -> str:
    roots = (SCRIPT_DIR, ROOT / "src" / "vbsdecode")
    sources = sorted(path for root in roots for path in root.rglob("*.py"))
    databases = [] if quick else sorted(path for path in (ROOT / "databases").rglob("*") if path.is_file())
    stamps = [(str(path), _file_stamp(path)) for path in sources + databases]
    return hashlib.sha256(json.dumps((quick, stamps)).encode()).hexdigest()


class _AnalysisCache:
    def __init__(self, directory: Path) -> None:
        self.connection = sqlite3.connect(directory / _CACHE_NAME)
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS hashes ("
            "name TEXT PRIMARY KEY, stamp TEXT NOT NULL, crc INTEGER NOT NULL, "
            "md5 TEXT NOT NULL, sectors BLOB NOT NULL)"
        )
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS analyses ("
            "name TEXT NOT NULL, token TEXT NOT NULL, payload TEXT NOT NULL, PRIMARY KEY (name, token))"
        )
        self.hits = 0
        self.misses = 0

    def hashes(self, path: Path) -> tuple[int, str, tuple[bytes, ...], bytes | None]:
        stamp = json.dumps(_file_stamp(path))
        row = self.connection.execute(
            "SELECT crc, md5, sectors FROM hashes WHERE name = ? AND stamp = ?", (path.name, stamp)
        ).fetchone()
        if row is not None:
            self.hits += 1
            crc, md5, packed = row
            return crc, md5, tuple(packed[offset : offset + 16] for offset in range(0, len(packed), 16)), None
        self.misses += 1
        adf_bytes = path.read_bytes()
        if json.dumps(_file_stamp(path)) != stamp:
            raise RuntimeError(f"ADF changed while reading: {path}")
        crc = zlib.crc32(adf_bytes) & 0xFFFFFFFF
        md5 = hashlib.md5(adf_bytes).hexdigest()
        sectors = _sector_md5s(adf_bytes)
        self.connection.execute("DELETE FROM analyses WHERE name = ?", (path.name,))
        self.connection.execute(
            "INSERT OR REPLACE INTO hashes VALUES (?, ?, ?, ?, ?)",
            (path.name, stamp, crc, md5, b"".join(sectors)),
        )
        return crc, md5, sectors, adf_bytes

    def entry(self, path: Path, token: str) -> _EntryAnalysis | None:
        row = self.connection.execute(
            "SELECT payload FROM analyses WHERE name = ? AND token = ?", (path.name, token)
        ).fetchone()
        if row is None:
            return None
        payload = json.loads(row[0])
        payload["bad_sector_list"] = tuple(tuple(sector) for sector in payload["bad_sector_list"])
        return _EntryAnalysis(path=path, sector_crcs=(), track_crc16s=(), **payload)

    def store_entry(self, entry: _EntryAnalysis, token: str) -> None:
        payload = asdict(entry)
        for key in ("path", "sector_crcs", "track_crc16s"):
            del payload[key]
        self.connection.execute(
            "INSERT OR REPLACE INTO analyses VALUES (?, ?, ?)", (entry.path.name, token, json.dumps(payload))
        )

    def close(self) -> None:
        self.connection.commit()
        self.connection.close()


@dataclass(frozen=True)
class _ProgressReporter:
    label: str
    total: int

    def step(self, ordinal: int) -> None:
        print(f"\r  {self.label}: {ordinal + 1}/{self.total}", end="", flush=True)

    def finish(self) -> None:
        print()


@dataclass(frozen=True)
class _AnalyzedDump:
    directory_index: int
    ordinal: int
    entry: _EntryAnalysis
    adf_crc32: int
    sector_md5s: tuple[bytes, ...]


@dataclass(frozen=True)
class _SectorMatch:
    left_index: int
    right_index: int
    matching_sectors: int
    sector_total_max: int
    sector_total_shared: int
    identical_md5: bool

    @property
    def sector_match_bp(self) -> int:
        return _score_basis_points(self.matching_sectors, self.sector_total_max)

    @property
    def shared_sector_match_bp(self) -> int:
        return _score_basis_points(self.matching_sectors, self.sector_total_shared)

    @property
    def coverage_bp(self) -> int:
        return _score_basis_points(self.sector_total_shared, self.sector_total_max)

    @property
    def pairing_key(self) -> tuple[bool, int, int, int]:
        return self.identical_md5, self.shared_sector_match_bp, self.sector_match_bp, self.matching_sectors

    @property
    def is_plausible(self) -> bool:
        return (
            self.identical_md5
            or self.sector_match_bp >= 9500
            or self.shared_sector_match_bp >= 9800
        )


@dataclass(frozen=True)
class _AnalyzedDirectory:
    index: int
    path: Path
    label: str
    dumps: tuple[_AnalyzedDump, ...]
    summary: _DirectorySummary


@dataclass(frozen=True)
class _DirectoryMetrics:
    directory: _AnalyzedDirectory
    average_quality_bp: int
    tosec_ratio_bp: int
    average_adfw_score_bp: int | None
    average_bad_sectors_milli: int
    total_bad_sectors: int


@dataclass(frozen=True)
class _DumpPair:
    left: _AnalyzedDump
    right: _AnalyzedDump
    candidate: _SectorMatch
    better_side: str
    identical_crc: bool


@dataclass(frozen=True)
class _PairwiseComparison:
    left: _AnalyzedDirectory
    right: _AnalyzedDirectory
    pairs: tuple[_DumpPair, ...]
    unmatched_left: tuple[_AnalyzedDump, ...]
    unmatched_right: tuple[_AnalyzedDump, ...]


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare two or more directories with recovered ADF dumps and write a Markdown quality report. "
            "Every directory pair is compared."
        )
    )
    parser.add_argument("directories", type=Path, nargs="+", help="Directories containing .adf dumps")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("dump-directory-comparison.md"),
        help="Markdown report path (default: dump-directory-comparison.md)",
    )
    parser.add_argument("--brief", action="store_true", help="Reduce identification cache chatter")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Skip TOSEC/ADF-W database identification and estimate quality from filename tags only",
    )
    return parser


def _whole_file_crc32(path: Path) -> int:
    return zlib.crc32(path.read_bytes()) & 0xFFFFFFFF


def _sector_md5s(adf_bytes: bytes) -> tuple[bytes, ...]:
    view = memoryview(adf_bytes)
    return tuple(
        hashlib.md5(view[offset : offset + _ADF_SECTOR_SIZE]).digest()
        for offset in range(0, len(view), _ADF_SECTOR_SIZE)
    )


def _identification_from_filename(path: Path) -> tuple[str | None, int]:
    stem = path.stem
    if "[TOSEC]" in stem.upper():
        return "tosec", 10_000
    adfw_match = _ADFW_TAG_PATTERN.search(stem)
    if adfw_match is None:
        return None, 0
    percent_text = adfw_match.group("percent")
    if percent_text is None:
        return "adfw", 10_000
    return "adfw", max(0, min(10_000, round(float(percent_text) * 100)))


def _bad_sector_count_from_filename(path: Path) -> int:
    match = _BAD_SECTOR_TAG_PATTERN.search(path.stem)
    if match is None:
        return 0
    body = match.group("body")
    if "sector" in body.casefold():
        sector_count_match = re.search(r"\d+", body)
        return int(sector_count_match.group(0)) if sector_count_match else 0
    count = 0
    for range_match in _BAD_SECTOR_RANGE_PATTERN.finditer(body):
        start = int(range_match.group("start"))
        end_text = range_match.group("end")
        end = int(end_text) if end_text is not None else start
        count += max(0, end - start + 1)
    return count


def _label_from_filename(path: Path) -> str:
    label = _QUALITY_TAG_PATTERN.sub("", path.stem)
    return re.sub(r"\s+", " ", label).strip() or path.stem


def _quick_analyze_adf_path(path: Path, adf_bytes: bytes | None = None) -> _EntryAnalysis:
    if adf_bytes is None:
        adf_bytes = path.read_bytes()
    identification_source, identification_score_bp = _identification_from_filename(path)
    sector_count = len(adf_bytes) // _ADF_SECTOR_SIZE
    bad_sector_count = _bad_sector_count_from_filename(path)
    recovery_score_bp = _score_basis_points(max(0, sector_count - bad_sector_count), _FULL_ADF_SECTOR_COUNT)
    return _EntryAnalysis(
        path=path,
        size_bytes=len(adf_bytes),
        md5_hex=hashlib.md5(adf_bytes).hexdigest(),
        sector_crcs=(),
        track_crc16s=(),
        label=_label_from_filename(path),
        identification_source=identification_source,
        identification_score_bp=identification_score_bp,
        recovery_score_bp=recovery_score_bp,
        bad_sector_list=tuple((0, sector_nr) for sector_nr in range(bad_sector_count)),
        underdumped="[u]" in path.stem.casefold() or 0 < len(adf_bytes) < _FULL_ADF_SIZE,
        index_prefix=_extract_index_prefix(path),
    )


def _dump_quality_score_bp(dump: _AnalyzedDump) -> int:
    entry = dump.entry
    return (entry.effective_identification_score_bp * 3 + entry.recovery_score_bp) // 4


def _dump_quality_key(dump: _AnalyzedDump) -> tuple[int, int, int, int, int, int]:
    entry = dump.entry
    return (
        entry.source_rank,
        entry.effective_identification_score_bp,
        -entry.bad_sector_count,
        entry.recovery_score_bp,
        1 if not entry.underdumped else 0,
        entry.size_bytes,
    )


def _better_side(left: _AnalyzedDump, right: _AnalyzedDump) -> str:
    left_key = _dump_quality_key(left)
    right_key = _dump_quality_key(right)
    if left_key > right_key:
        return "left"
    if right_key > left_key:
        return "right"
    return "tie"


def _analyze_directory(
    directory_index: int,
    directory: Path,
    *,
    preloaded_tosec_index: TosecIndex | None,
    preloaded_adfw_index: AdfwIndex | None,
    brief: bool,
    quick: bool,
    analysis_token: str,
    load_indexes=None,
) -> _AnalyzedDirectory:
    paths = _iter_adf_paths(directory)
    dumps: list[_AnalyzedDump] = []
    progress = _ProgressReporter(label=f"D{directory_index + 1}", total=len(paths))
    cache = _AnalysisCache(directory)
    try:
        for ordinal, path in enumerate(paths):
            progress.step(ordinal)
            stamp = _file_stamp(path)
            crc, _md5, sectors, adf_bytes = cache.hashes(path)
            entry = cache.entry(path, analysis_token)
            if entry is None:
                if quick:
                    entry = _quick_analyze_adf_path(path, adf_bytes)
                else:
                    if load_indexes is not None:
                        preloaded_tosec_index, preloaded_adfw_index = load_indexes()
                    entry = _analyze_adf_path(
                        path,
                        preloaded_tosec_index=preloaded_tosec_index,
                        preloaded_adfw_index=preloaded_adfw_index,
                        brief=brief,
                        adf_bytes=adf_bytes,
                        include_signatures=False,
                    )
                if _file_stamp(path) != stamp:
                    raise RuntimeError(f"ADF changed while analyzing: {path}")
                cache.store_entry(entry, analysis_token)
            dumps.append(
                _AnalyzedDump(
                    directory_index=directory_index,
                    ordinal=ordinal,
                    entry=entry,
                    adf_crc32=crc,
                    sector_md5s=sectors,
                )
            )
    finally:
        cache.close()
    progress.finish()
    print(f"  Hash cache: {cache.hits} reused, {cache.misses} computed")
    entries = tuple(dump.entry for dump in dumps)
    return _AnalyzedDirectory(
        index=directory_index,
        path=directory,
        label=f"D{directory_index + 1}",
        dumps=tuple(dumps),
        summary=_summarize_directory(directory, entries),
    )


def _pair_dumps(
    left_dumps: tuple[_AnalyzedDump, ...],
    right_dumps: tuple[_AnalyzedDump, ...],
) -> tuple[_DumpPair, ...]:
    postings: dict[tuple[int, bytes], list[int]] = defaultdict(list)
    whole_md5_indexes: dict[str, list[int]] = defaultdict(list)
    for right_index, right_dump in enumerate(right_dumps):
        whole_md5_indexes[right_dump.entry.md5_hex].append(right_index)
        for sector_index, digest in enumerate(right_dump.sector_md5s):
            postings[sector_index, digest].append(right_index)
    candidates: list[_SectorMatch] = []
    for left_index, left_dump in enumerate(left_dumps):
        counts: Counter[int] = Counter()
        for sector_index, digest in enumerate(left_dump.sector_md5s):
            counts.update(postings.get((sector_index, digest), ()))
        for right_index in whole_md5_indexes.get(left_dump.entry.md5_hex, ()):
            counts.setdefault(right_index, 0)
        for right_index, matching_sectors in sorted(counts.items()):
            right_dump = right_dumps[right_index]
            candidate = _SectorMatch(
                left_index,
                right_index,
                matching_sectors,
                max(len(left_dump.sector_md5s), len(right_dump.sector_md5s)),
                min(len(left_dump.sector_md5s), len(right_dump.sector_md5s)),
                left_dump.entry.md5_hex == right_dump.entry.md5_hex,
            )
            if candidate.is_plausible:
                candidates.append(candidate)
    candidates.sort(key=lambda candidate: candidate.pairing_key, reverse=True)

    used_left: set[int] = set()
    used_right: set[int] = set()
    pairs: list[_DumpPair] = []
    for candidate in candidates:
        if candidate.left_index in used_left or candidate.right_index in used_right:
            continue
        used_left.add(candidate.left_index)
        used_right.add(candidate.right_index)
        left_dump = left_dumps[candidate.left_index]
        right_dump = right_dumps[candidate.right_index]
        pairs.append(
            _DumpPair(
                left=left_dump,
                right=right_dump,
                candidate=candidate,
                better_side=_better_side(left_dump, right_dump),
                identical_crc=candidate.identical_md5 and left_dump.adf_crc32 == right_dump.adf_crc32,
            )
        )
    return tuple(pairs)


def _build_pairwise_comparison(
    left: _AnalyzedDirectory,
    right: _AnalyzedDirectory,
) -> _PairwiseComparison:
    pairs = _pair_dumps(left.dumps, right.dumps)
    matched_left = {pair.left.entry.path for pair in pairs}
    matched_right = {pair.right.entry.path for pair in pairs}
    return _PairwiseComparison(
        left=left,
        right=right,
        pairs=pairs,
        unmatched_left=tuple(dump for dump in left.dumps if dump.entry.path not in matched_left),
        unmatched_right=tuple(dump for dump in right.dumps if dump.entry.path not in matched_right),
    )


def _directory_metrics(directory: _AnalyzedDirectory) -> _DirectoryMetrics:
    summary = directory.summary
    total_bad_sectors = sum(dump.entry.bad_sector_count for dump in directory.dumps)
    total_quality_bp = sum(_dump_quality_score_bp(dump) for dump in directory.dumps)
    adfw_scores = [
        dump.entry.identification_score_bp
        for dump in directory.dumps
        if dump.entry.identification_source == "adfw"
    ]
    return _DirectoryMetrics(
        directory=directory,
        average_quality_bp=total_quality_bp // summary.entry_count if summary.entry_count else 0,
        tosec_ratio_bp=summary.exact_tosec_count * 10_000 // summary.entry_count if summary.entry_count else 0,
        average_adfw_score_bp=sum(adfw_scores) // len(adfw_scores) if adfw_scores else None,
        average_bad_sectors_milli=total_bad_sectors * 1000 // summary.entry_count if summary.entry_count else 0,
        total_bad_sectors=total_bad_sectors,
    )


def _directory_quality_key(metrics: _DirectoryMetrics) -> tuple[int, int, int, int, int, int]:
    summary = metrics.directory.summary
    return (
        metrics.tosec_ratio_bp,
        summary.average_effective_identification_score_bp,
        -metrics.average_bad_sectors_milli,
        summary.average_recovery_score_bp,
        metrics.average_quality_bp,
        -summary.underdumped_count,
    )


def _format_milli(value: int) -> str:
    return f"{value / 1000:.2f}"


def _format_optional_bp(value: int | None) -> str:
    if value is None:
        return "-"
    return _format_score_percent(value)


def _md_escape(value: object) -> str:
    return str(value).replace("\\", "\\\\").replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def _crc_text(dump: _AnalyzedDump) -> str:
    return f"`{dump.adf_crc32:08X}`"


def _dump_quality_text(dump: _AnalyzedDump) -> str:
    entry = dump.entry
    return (
        f"{_format_score_percent(_dump_quality_score_bp(dump))}; "
        f"{_entry_identification_text(entry)}; "
        f"recovery {_format_score_percent(entry.recovery_score_bp)}; "
        f"bad {entry.bad_sector_count}"
    )


def _write_pair_table(lines: list[str], pairs: tuple[_DumpPair, ...], left_label: str, right_label: str) -> None:
    if not pairs:
        lines.append("Brak.")
        return
    lines.append(
        f"| {left_label} dump | {right_label} dump | Match | {left_label} quality | {right_label} quality | CRC |"
    )
    lines.append("|---|---|---:|---|---|---|")
    for pair in pairs:
        crc = _crc_text(pair.left) if pair.identical_crc else f"{_crc_text(pair.left)} / {_crc_text(pair.right)}"
        lines.append(
            "| "
            f"{_md_escape(pair.left.entry.path.name)} | "
            f"{_md_escape(pair.right.entry.path.name)} | "
            f"sectors MD5 {pair.candidate.matching_sectors}/{pair.candidate.sector_total_max} "
            f"({_format_score_percent(pair.candidate.sector_match_bp)}), "
            f"shared {_format_score_percent(pair.candidate.shared_sector_match_bp)}, "
            f"coverage {_format_score_percent(pair.candidate.coverage_bp)} | "
            f"{_md_escape(_dump_quality_text(pair.left))} | "
            f"{_md_escape(_dump_quality_text(pair.right))} | "
            f"{crc} |"
        )


def _write_unmatched_table(lines: list[str], dumps: tuple[_AnalyzedDump, ...], label: str) -> None:
    if not dumps:
        lines.append(f"Brak niepołączonych dumpów w {label}.")
        return
    lines.append(f"| {label} dump | Quality | CRC |")
    lines.append("|---|---|---|")
    for dump in dumps:
        lines.append(
            "| "
            f"{_md_escape(dump.entry.path.name)} | "
            f"{_md_escape(_dump_quality_text(dump))} | "
            f"{_crc_text(dump)} |"
        )


def _write_directory_summary(lines: list[str], metrics: tuple[_DirectoryMetrics, ...]) -> None:
    ranked_metrics = sorted(metrics, key=_directory_quality_key, reverse=True)
    best = ranked_metrics[0]
    lines.append("## Ranking katalogów")
    lines.append(
        "Reguła rankingu: większy udział TOSEC, potem wyższy średni wynik identyfikacji ADF-W/TOSEC, "
        "potem mniej bad sectorów."
    )
    lines.append("")
    lines.append(f"Najlepszy katalog: **{best.directory.label}** `{best.directory.path}`")
    lines.append("")
    lines.append(
        "| Rank | Dir | ADFs | Avg quality | TOSEC | Avg ID | Avg ADF-W | Avg recovery | Bad sectors | Avg bad |"
    )
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for rank, item in enumerate(ranked_metrics, start=1):
        summary = item.directory.summary
        lines.append(
            "| "
            f"{rank} | "
            f"{item.directory.label}: `{_md_escape(item.directory.path)}` | "
            f"{summary.entry_count} | "
            f"{_format_score_percent(item.average_quality_bp)} | "
            f"{summary.exact_tosec_count}/{summary.entry_count} ({_format_score_percent(item.tosec_ratio_bp)}) | "
            f"{_format_score_percent(summary.average_effective_identification_score_bp)} | "
            f"{_format_optional_bp(item.average_adfw_score_bp)} | "
            f"{_format_score_percent(summary.average_recovery_score_bp)} | "
            f"{item.total_bad_sectors} | "
            f"{_format_milli(item.average_bad_sectors_milli)} |"
        )


def _write_pairwise_report(lines: list[str], comparison: _PairwiseComparison) -> None:
    left_label = comparison.left.label
    right_label = comparison.right.label
    identical = tuple(pair for pair in comparison.pairs if pair.identical_crc)
    better_left = tuple(pair for pair in comparison.pairs if not pair.identical_crc and pair.better_side == "left")
    better_right = tuple(pair for pair in comparison.pairs if not pair.identical_crc and pair.better_side == "right")
    quality_ties = tuple(pair for pair in comparison.pairs if not pair.identical_crc and pair.better_side == "tie")

    lines.append(f"## Porównanie {left_label} vs {right_label}")
    lines.append(
        f"Połączone dumpy: {len(comparison.pairs)}. "
        f"Lepsze w {left_label}: {len(better_left)}. "
        f"Lepsze w {right_label}: {len(better_right)}. "
        f"Identyczne CRC: {len(identical)}."
    )
    lines.append("")

    lines.append(f"### Lepsze w {left_label}")
    _write_pair_table(lines, better_left, left_label, right_label)
    lines.append("")

    lines.append(f"### Lepsze w {right_label}")
    _write_pair_table(lines, better_right, left_label, right_label)
    lines.append("")

    lines.append("### Identyczne CRC")
    _write_pair_table(lines, identical, left_label, right_label)
    lines.append("")

    if quality_ties:
        lines.append("### Remis jakości bez identycznego CRC")
        _write_pair_table(lines, quality_ties, left_label, right_label)
        lines.append("")

    lines.append("### Niepołączone")
    _write_unmatched_table(lines, comparison.unmatched_left, left_label)
    lines.append("")
    _write_unmatched_table(lines, comparison.unmatched_right, right_label)
    lines.append("")


def _write_report(
    output_path: Path,
    directories: tuple[_AnalyzedDirectory, ...],
    comparisons: tuple[_PairwiseComparison, ...],
    *,
    quick: bool,
) -> None:
    generated_at = dt.datetime.now(tz=dt.datetime.now().astimezone().tzinfo).isoformat(timespec="seconds")
    metrics = tuple(_directory_metrics(directory) for directory in directories)
    lines: list[str] = [
        "# ADF dump directory comparison",
        "",
        f"Generated: {generated_at}",
        f"Mode: {'quick filename tags only' if quick else 'full TOSEC/ADF-W identification'}",
        "Matching: positional sector MD5, all directory entries (no window)",
        "",
    ]
    _write_directory_summary(lines, metrics)
    lines.append("")
    for comparison in comparisons:
        _write_pairwise_report(lines, comparison)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if len(args.directories) < 2:
        parser.error("provide at least two directories")

    directories = tuple(path.resolve() for path in args.directories)
    for directory in directories:
        if not directory.is_dir():
            parser.error(f"directory does not exist: {directory}")
        if not _iter_adf_paths(directory):
            parser.error(f"no .adf files found in {directory}")

    print(f"Comparing {len(directories)} directories")
    if args.quick:
        print("Quick mode: skipping TOSEC/ADF-W database identification; using filename tags only")
    indexes = None

    def load_indexes():
        nonlocal indexes
        if indexes is None:
            indexes = _preload_identification_indexes(identify_disk=True, brief=args.brief, stream=sys.stdout)
        return indexes

    analysis_token = _analysis_token(quick=args.quick)

    analyzed_directories: list[_AnalyzedDirectory] = []
    for directory_index, directory in enumerate(directories):
        adf_count = len(_iter_adf_paths(directory))
        print(f"Analyzing D{directory_index + 1}: {directory} ({adf_count} ADFs)")
        analyzed_directories.append(
            _analyze_directory(
                directory_index,
                directory,
                preloaded_tosec_index=None,
                preloaded_adfw_index=None,
                brief=args.brief,
                quick=args.quick,
                analysis_token=analysis_token,
                load_indexes=load_indexes,
            )
        )

    comparisons = tuple(
        _build_pairwise_comparison(left_directory, right_directory)
        for left_index, left_directory in enumerate(analyzed_directories)
        for right_directory in analyzed_directories[left_index + 1 :]
    )
    output_path = args.output.resolve()
    _write_report(
        output_path,
        tuple(analyzed_directories),
        comparisons,
        quick=args.quick,
    )
    print(f"Report written: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())