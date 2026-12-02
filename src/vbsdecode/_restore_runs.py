from __future__ import annotations

import json
import shutil
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from ._atomic_replace import replace_file
from ._output_paths import _sanitize_output_component
from ._restore_report import restore_comparison


def matches_filter(entry: dict, category: str) -> bool:
    if category == "All":
        return True
    if category == "<100%":
        score = entry.get("quality_score_bp")
        if score is None:
            score = entry.get("recovery_score_bp")
        if type(score) is int:
            return score < 10_000
        score = entry.get("score")
        if isinstance(score, str) and score.endswith("%"):
            try:
                return float(score[:-1]) < 100
            except ValueError:
                return False
        return False
    label = {"MFM bads": "Bad MFM", "DOS bads": "Bad DOS"}.get(category)
    if label is not None:
        lines = str(entry.get("sector_status_tooltip") or "").splitlines()
        return any(
            key == label and value.strip() not in ("", "none", "unknown")
            for line in lines
            for key, separator, value in [line.partition(":")]
            if separator
        )
    from .restore_browser import needs_attention

    return needs_attention(entry)


def score_text(entry: dict) -> str:
    score = entry.get("quality_score_bp")
    if type(score) is int:
        return f"{score / 100:.2f}%"
    return str(entry.get("score") or "unknown")


def comparison(previous: dict, current: dict) -> tuple[str, str]:
    status, details = restore_comparison(previous, current)
    return {"Improved": "better", "Worsened": "worse"}.get(status, ""), f"{status}: {details}"


def progress_text(completed: int, total: int, elapsed: float) -> str:
    text = f"{completed}/{total} ({completed / total:.0%}) | elapsed {elapsed:.0f}s" if total else "0/0"
    if completed and completed < total:
        remaining = elapsed / completed * (total - completed)
        finish = datetime.fromtimestamp(datetime.now().timestamp() + remaining).strftime("%H:%M:%S")
        text += f" | remaining ~{remaining:.0f}s | finish ~{finish}"
    return text


@dataclass
class RestoreRun:
    directory: Path
    name: str
    mode: str
    selected: list[int]
    settings: dict[int, list[str]]
    results: dict[int, dict] = field(default_factory=dict)
    errors: dict[int, str] = field(default_factory=dict)
    state: str = "running"
    elapsed: float = 0.0
    dry_run: bool = False
    profile_name: str = ""

    @classmethod
    def create(
        cls,
        catalog_dir: Path,
        name: str,
        mode: str,
        settings: dict[int, list[str]],
        *,
        dry_run: bool = False,
        profile_name: str = "",
    ) -> RestoreRun:
        parent = catalog_dir / "restore-runs"
        parent.mkdir(exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("%Y%m%d-%H%M%S-"), dir=parent))
        run = cls(directory, name, mode, list(settings), settings, dry_run=dry_run, profile_name=profile_name)
        run.save()
        return run

    def save(self) -> None:
        payload = {
            "version": 1,
            "name": self.name,
            "mode": self.mode,
            "selected": self.selected,
            "settings": self.settings,
            "results": self.results,
            "errors": self.errors,
            "state": self.state,
            "elapsed": self.elapsed,
            "dry_run": self.dry_run,
            "profile_name": self.profile_name,
        }
        target = self.directory / "run.json"
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        replace_file(temporary, target)

    def delete(self, catalog_dir: Path) -> None:
        directory = self.directory.resolve()
        parent = (catalog_dir / "restore-runs").resolve()
        if directory.parent != parent:
            raise ValueError("Only a run directory inside this catalog's restore-runs can be deleted")
        if directory.exists():
            shutil.rmtree(directory)

    @classmethod
    def load(cls, path: Path) -> RestoreRun:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("version") != 1 or data.get("mode") not in ("video", "vbss"):
            raise ValueError(f"Unsupported run: {path}")
        run = cls(
            path.parent,
            data["name"],
            data["mode"],
            data["selected"],
            {int(key): value for key, value in data["settings"].items()},
            {int(key): value for key, value in data["results"].items()},
            {int(key): value for key, value in data["errors"].items()},
            data["state"],
            data.get("elapsed", 0.0),
            data.get("dry_run", False),
            data.get("profile_name", ""),
        )
        if run.state == "running":
            run.state = "interrupted"
        return run

    def read_result(self, number: int, source_dump: Path | None, *, output_dir: Path | None = None) -> dict:
        output = output_dir if output_dir is not None else self.directory / f"{number:03d}"
        payload = json.loads((output / "index.json").read_text(encoding="utf-8"))
        entries = payload.get("backups", [])
        if len(entries) != 1 or not isinstance(entries[0], dict) or entries[0].get("decoded") is not True:
            raise ValueError("The decoder did not produce exactly one decoded backup")
        entry = dict(entries[0])
        entry["backup_number"] = number
        if self.dry_run:
            entry["output_path"] = None
            entry["dump_path"] = None
            self.results[number] = entry
            return entry
        dumps = sorted(output.rglob("*.vbss"))
        if len(dumps) == 1:
            entry["dump_path"] = str(dumps[0].resolve())
        elif self.mode == "vbss" and source_dump is not None:
            destination = output / "vbss" / source_dump.name
            destination.parent.mkdir(exist_ok=True)
            shutil.copy2(source_dump, destination)
            entry["dump_path"] = str(destination.resolve())
        self.results[number] = entry
        return entry

    def copy_to_catalog(self, number: int, catalog_dir: Path) -> list[Path]:
        if self.dry_run:
            raise ValueError("Dry run results have no saved backup to copy")
        entry = self.results[number]
        output = (self.directory / f"{number:03d}").resolve()
        recorded = entry.get("output_path")
        if not isinstance(recorded, str):
            raise ValueError("The result has no recorded output artifact")
        image = Path(recorded)
        image = image.resolve() if image.is_absolute() else (output / image).resolve()
        if not image.is_relative_to(output) or not image.exists():
            raise ValueError("The recorded output artifact is missing or outside this run")
        artifacts = [image]
        dump = entry.get("dump_path")
        if isinstance(dump, str):
            path = Path(dump)
            path = path.resolve() if path.is_absolute() else (output / path).resolve()
            if not path.is_relative_to(output) or not path.is_file():
                raise ValueError("The recorded dump is missing or outside this run")
            artifacts.append(path)
        logs = sorted(output.rglob("*.log"))
        artifacts.extend(path for path in logs if path not in artifacts)
        if any(not artifact.resolve().is_relative_to(output) for artifact in artifacts):
            raise ValueError("A result artifact is outside this run")
        label = _sanitize_output_component(str(entry.get("backup_name") or image.stem))
        version = 1
        while any(catalog_dir.rglob(f"{number:03d}_{version} - *")):
            version += 1
        stem = f"{number:03d}_{version} - {label}"
        targets = []
        for artifact in artifacts:
            subdir = {".vbss": "vbss", ".log": "logs"}.get(artifact.suffix.lower(), "")
            log_number = len([path for path in targets if path.suffix.lower() == ".log"])
            extra = f" - log{log_number + 1}" if subdir == "logs" and log_number else ""
            target = catalog_dir / subdir / f"{stem}{extra}{artifact.suffix}"
            if target in targets or target.exists():
                raise ValueError(f"Conflicting catalog artifact: {target.name}")
            targets.append(target)
        copied: list[Path] = []
        try:
            for source, target in zip(artifacts, targets, strict=True):
                target.parent.mkdir(parents=True, exist_ok=True)
                if source.is_dir():
                    target.mkdir()
                    copied.append(target)
                    shutil.copytree(source, target, dirs_exist_ok=True)
                else:
                    with target.open("xb") as destination:
                        copied.append(target)
                        with source.open("rb") as stream:
                            shutil.copyfileobj(stream, destination)
        except OSError:
            for target in copied:
                if target.is_dir():
                    shutil.rmtree(target)
                else:
                    target.unlink(missing_ok=True)
            raise
        return targets
