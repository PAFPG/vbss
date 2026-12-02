from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def artifact_output_dir(video_path: Path) -> Path:
    return video_path.parent / video_path.stem


def manifest_path_for_video(video_path: Path) -> Path:
    return video_path.with_suffix(".json")


def load_fixture_metadata(video_path: Path) -> dict[str, object]:
    metadata_path = manifest_path_for_video(video_path)
    if not metadata_path.is_file():
        return {}
    data = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SystemExit(f"Fixture metadata must be a JSON object: {metadata_path}")
    return dict(data)


def iter_manifest_files(output_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in output_dir.rglob("*")
        if path.is_file() and path.suffix.lower() != ".log" and path.relative_to(output_dir).parts[0] != "vbss"
    )


def compute_file_md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest().lower()


def build_manifest(output_dir: Path) -> dict[str, str]:
    manifest: dict[str, str] = {}
    for path in iter_manifest_files(output_dir):
        manifest[path.relative_to(output_dir).as_posix()] = compute_file_md5(path)
    return manifest


def write_manifest(manifest_path: Path, metadata: dict[str, object], files: dict[str, str]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    updated = dict(metadata)
    updated["files"] = {path: checksum for path, checksum in files.items() if Path(path).parts[0] != "vbss"}
    updated["files_restored"] = len(updated["files"])
    manifest_path.write_text(
        json.dumps(updated, indent=2) + "\n",
        encoding="utf-8",
    )


def build_decoder_command(video_path: Path, python_exe: Path, fixture_metadata: dict[str, object]) -> list[str]:
    cmd = [
        str(python_exe),
        str(ROOT / "vbss.py"),
        str(video_path),
        "--no-repair",
    ]
    cmd.extend(str(arg) for arg in fixture_metadata.get("args", []))
    return cmd


def run_decoder(video_path: Path, python_exe: Path, clean_output: bool) -> None:
    fixture_metadata = load_fixture_metadata(video_path)
    output_dir = artifact_output_dir(video_path)
    if clean_output and output_dir.is_dir():
        shutil.rmtree(output_dir)
    subprocess.run(
        build_decoder_command(video_path, python_exe, fixture_metadata),
        cwd=str(ROOT),
        check=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Update <fixture>.json metadata with FileSystem file hashes"
    )
    parser.add_argument(
        "video",
        type=Path,
        help="Path to the filesystem fixture video",
    )
    parser.add_argument(
        "--skip-decode",
        action="store_true",
        help="Reuse the existing artifact directory instead of running the decoder first",
    )
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        help="Override the artifact directory root (defaults to <video stem>/ next to the fixture)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Override the metadata output path (defaults to <video stem>.json)",
    )
    parser.add_argument(
        "--python",
        type=Path,
        default=Path(sys.executable),
        help="Python executable used to invoke vbss.py when decode is not skipped",
    )
    parser.add_argument(
        "--keep-output",
        action="store_true",
        help="Do not delete an existing artifact directory before decoding",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    video_path = args.video.resolve()
    if not video_path.is_file():
        raise SystemExit(f"Fixture video not found: {video_path}")

    output_dir = args.artifact_dir.resolve() if args.artifact_dir else artifact_output_dir(video_path)
    manifest_path = args.output.resolve() if args.output else manifest_path_for_video(video_path)

    if not args.skip_decode:
        run_decoder(
            video_path=video_path,
            python_exe=args.python.resolve(),
            clean_output=not args.keep_output,
        )

    if not output_dir.is_dir():
        raise SystemExit(f"Artifact directory not found: {output_dir}")

    files = build_manifest(output_dir)
    if not files:
        raise SystemExit(f"No files found under artifact directory: {output_dir}")

    write_manifest(manifest_path, load_fixture_metadata(video_path), files)
    print(f"Wrote {manifest_path}")
    print(f"Files hashed: {len(files)}")
    print(f"Artifact root: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())