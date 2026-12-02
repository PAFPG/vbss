from __future__ import annotations

import argparse
import glob
import hashlib
import json
import re
import shutil
import sys
import zlib
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

INDEX = re.compile(r"^(\d+)\s+-\s+")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
FINGERPRINT = re.compile(r"ADF fingerprint:.*?MD5 ([0-9a-f]{32})", re.I)
DISK_SECTORS = re.compile(
    r"^\s*Disk Sectors:\s*\d+(?:\s*\([^)]*\))?\s+correct"
    r"(?:,\s*(\d+)(?:\s*\([^)]*\))?\s+bad)?"
    r"(?:,\s*(\d+)(?:\s*\([^)]*\))?\s+missing)?\s*$",
    re.I | re.M,
)
ADFW = re.compile(r"\[ADF-W\s+(\d+(?:\.\d+)?)%\]", re.I)


@dataclass(frozen=True)
class Entry:
    path: Path
    md5: str
    source: str
    score: float | None
    bad: int | None
    log: Path | None
    sectors: frozenset[tuple[int, int]]

    @property
    def label(self) -> str:
        return INDEX.sub("", self.path.stem)

    @property
    def name_key(self) -> str:
        return re.sub(r"\s+", " ", re.sub(r"\[[^]]*\]", "", self.label)).strip().casefold()

    @property
    def quality(self) -> tuple[int, float, float]:
        return (
            {"TOSEC": 2, "ADF-W": 1, "unknown": 0}[self.source],
            self.score if self.score is not None else -1,
            -self.bad if self.bad is not None else float("-inf"),
        )


def read_logs(directory: Path) -> dict[str, list[tuple[Path, int | None]]]:
    result: dict[str, list[tuple[Path, int | None]]] = {}
    logs = directory / "logs"
    if not logs.is_dir():
        return result
    for path in sorted(logs.iterdir()):
        if path.suffix.lower() != ".log" or INDEX.match(path.stem) is None or path.stem.startswith("000 - "):
            continue
        text = ANSI.sub("", path.read_text(encoding="utf-8-sig", errors="replace"))
        fingerprints = FINGERPRINT.findall(text)
        counts = DISK_SECTORS.findall(text)
        if len(fingerprints) == 1:
            count = sum(int(value or 0) for value in counts[-1]) if counts else None
            result.setdefault(fingerprints[0].lower(), []).append((path, count))
    return result


def sort_key(path: Path) -> tuple[int, str]:
    match = INDEX.match(path.stem)
    return (int(match[1]) if match else sys.maxsize, path.name.casefold())


def read_directory(directory: Path, messages: list[str]) -> list[Entry]:
    logs = read_logs(directory)
    entries = []
    for path in sorted(directory.iterdir(), key=sort_key):
        if not path.is_file() or path.suffix.lower() != ".adf":
            continue
        data = path.read_bytes()
        if not data or len(data) % 512 or data.startswith(b"UAE-"):
            raise ValueError(f"Not a standard sector ADF: {path}")
        md5 = hashlib.md5(data).hexdigest()
        matches = logs.get(md5, [])
        same_index = [item for item in matches if sort_key(item[0])[0] == sort_key(path)[0]]
        if same_index:
            matches = same_index
        counts = {count for _, count in matches}
        bad = next(iter(counts)) if len(counts) == 1 else None
        log = matches[0][0] if matches and bad is not None else None
        if bad is None:
            messages.append(f"UNKNOWN bad sectors (missing or conflicting MD5-verified log): {path}")
        score_match = ADFW.search(path.stem)
        source = (
            "TOSEC"
            if "[TOSEC]" in path.stem.upper()
            else ("ADF-W" if score_match or "[ADF-W]" in path.stem.upper() else "unknown")
        )
        sectors = set()
        for offset in range(0, len(data), 512):
            sector = data[offset : offset + 512]
            if b"-=[BAD SECTOR]=-" not in sector and sector != sector[:1] * 512:
                sectors.add((offset // 512, zlib.crc32(sector)))
        score = float(score_match[1]) if score_match else 100.0 if source == "ADF-W" else None
        entries.append(Entry(path, md5, source, score, bad, log, frozenset(sectors)))
    if not entries:
        raise ValueError(f"No ADF files: {directory}")
    return entries


def evidence(left: Entry, right: Entry) -> int:
    if left.md5 == right.md5 and left.sectors and right.sectors:
        return 100
    shared = len(left.sectors & right.sectors)
    if shared >= 16 and shared >= 0.6 * max(len(left.sectors), len(right.sectors)):
        return 80
    if left.name_key == right.name_key and left.name_key not in {"", "unknown", "ndos", "empty", "blank"}:
        return 40
    return 0


def align(groups: list[list[Entry]], entries: list[Entry], messages: list[str]) -> list[tuple[int, int]]:
    weights = [[max(evidence(member, entry) for member in group) for entry in entries] for group in groups]
    table = [[0] * (len(entries) + 1) for _ in range(len(groups) + 1)]
    for row in range(1, len(groups) + 1):
        for column in range(1, len(entries) + 1):
            table[row][column] = max(
                table[row - 1][column],
                table[row][column - 1],
                table[row - 1][column - 1] + weights[row - 1][column - 1],
            )
    pairs = []
    row, column = len(groups), len(entries)
    ambiguous = False
    while row and column:
        diagonal = table[row - 1][column - 1] + weights[row - 1][column - 1]
        if weights[row - 1][column - 1] and table[row][column] == diagonal:
            ambiguous |= diagonal in (table[row - 1][column], table[row][column - 1])
            pairs.append((row - 1, column - 1))
            row -= 1
            column -= 1
        elif table[row - 1][column] >= table[row][column - 1]:
            row -= 1
        else:
            column -= 1
    pairs.reverse()
    if ambiguous:
        messages.append(f"AMBIGUOUS sequence alignment: {entries[0].path.parent}; deterministic order used")
    inferred = []
    for (left_row, left_col), (right_row, right_col) in zip(pairs, pairs[1:], strict=False):
        if right_row - left_row == 2 and right_col - left_col == 2:
            inferred.append((left_row + 1, left_col + 1))
            messages.append(
                f"NEIGHBORS inferred match: {groups[left_row + 1][0].path} <-> {entries[left_col + 1].path}"
            )
    return sorted(pairs + inferred)


def merge_groups(groups: list[list[Entry]], entries: list[Entry], messages: list[str]) -> list[list[Entry]]:
    pairs = align(groups, entries, messages)
    merged = []
    previous_row = previous_col = 0
    for row, column in pairs:
        merged.extend(groups[previous_row:row])
        for entry in entries[previous_col:column]:
            merged.append([entry])
            messages.append(f"UNMATCHED kept separately: {entry.path}")
        merged.append([*groups[row], entries[column]])
        previous_row, previous_col = row + 1, column + 1
    merged.extend(groups[previous_row:])
    for entry in entries[previous_col:]:
        merged.append([entry])
        messages.append(f"UNMATCHED kept separately: {entry.path}")
    return merged


def entry_record(entry: Entry) -> dict[str, object]:
    return {
        "path": str(entry.path),
        "md5": entry.md5,
        "source": entry.source,
        "adfw_percent": entry.score,
        "bad_sectors": entry.bad,
        "log": str(entry.log) if entry.log else None,
    }


def write_selection(groups: list[list[Entry]], out: Path, messages: list[str], *, dry_run: bool) -> None:
    records = []
    for number, group in enumerate(groups, 1):
        best = max(group, key=lambda entry: entry.quality)
        name = f"{number:03d} - {best.label}.adf"
        messages.append(
            f"{number:03d} - {best.label} - best in {best.path.parent.name} "
            f"(bad sectors: {best.bad if best.bad is not None else 'unknown'})"
        )
        for left, right in combinations(group, 2):
            same_score = left.source == right.source == "ADF-W" and left.score is not None and left.score == right.score
            same_bad = left.bad is not None and left.bad == right.bad
            if left.md5 != right.md5 and (same_score or same_bad):
                reasons = ", ".join(
                    label for flag, label in ((same_score, "same ADF-W %"), (same_bad, "same bad sectors")) if flag
                )
                messages.append(f"MD5 DIFFERENCE ({reasons}): {left.path} [{left.md5}] <-> {right.path} [{right.md5}]")
        records.append(
            {"output": name, "selected": entry_record(best), "candidates": [entry_record(entry) for entry in group]}
        )
    if not dry_run:
        out.mkdir(parents=True, exist_ok=False)
        for record in records:
            selected = record["selected"]
            source = Path(selected["path"])
            if hashlib.md5(source.read_bytes()).hexdigest() != selected["md5"]:
                raise ValueError(f"Source changed during selection: {source}")
            shutil.copy2(source, out / record["output"])
        (out / "selection.json").write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
        (out / "selection.log").write_text("\n".join(messages) + "\n", encoding="utf-8")
    for message in messages:
        print(message)


def expand_directories(patterns: list[Path]) -> list[Path]:
    directories: list[Path] = []
    seen: set[Path] = set()
    for pattern in patterns:
        escaped = glob.escape(str(pattern)).replace("[*]", "*").replace("[?]", "?")
        matches = sorted(
            (Path(value).resolve() for value in glob.glob(escaped) if Path(value).is_dir()),
            key=lambda path: str(path).casefold(),
        )
        if not matches:
            raise ValueError(f"No directories match: {pattern}")
        for directory in matches:
            if directory not in seen:
                seen.add(directory)
                directories.append(directory)
    return directories


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Select the best recovered ADF for each backup in tape order.")
    parser.add_argument(
        "directories", nargs="+", type=Path, help="Directories or patterns (* and ?; brackets are literal)"
    )
    parser.add_argument("--out", required=True, type=Path, help="New output directory (must not exist)")
    parser.add_argument("--dry-run", action="store_true", help="Report choices without creating output")
    args = parser.parse_args(argv)
    out = args.out.resolve()
    if out.exists():
        parser.error("Output directory must not exist")
    messages: list[str] = []
    groups: list[list[Entry]] = []
    try:
        directories = expand_directories(args.directories)
        for directory in directories:
            print(f"Reading {directory}", flush=True)
            messages.append(f"INPUT {directory}")
            entries = read_directory(directory, messages)
            groups = merge_groups(groups, entries, messages) if groups else [[entry] for entry in entries]
        write_selection(groups, out, messages, dry_run=args.dry_run)
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
