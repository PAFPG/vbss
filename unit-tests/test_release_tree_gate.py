from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).parents[1]
_GATE_SCRIPT = _PROJECT_ROOT / "scripts" / "check-release-tree.ps1"


def _write_public_fixture_tree(repository: Path) -> None:
    fixture_path = repository / "unit-tests" / "fixtures" / "sample.png"
    fixture_path.parent.mkdir(parents=True)
    fixture_bytes = b"public fixture"
    fixture_path.write_bytes(fixture_bytes)
    (repository / "README.md").write_text("# Public release\n", encoding="utf-8")
    (repository / "LICENSE").write_text("MIT\n", encoding="utf-8")
    tosec = repository / "databases" / "TOSEC"
    tosec.mkdir(parents=True)
    (tosec / "README.md").write_text("# TOSEC\n", encoding="utf-8")
    manifest = {
        "schema_version": 1,
        "files": [
            {
                "path": "unit-tests/fixtures/sample.png",
                "role": "png-regression-fixture",
                "size": len(fixture_bytes),
                "sha256": hashlib.sha256(fixture_bytes).hexdigest(),
            }
        ],
    }
    (repository / "fixtures-public-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def _run_git(repository: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repository, check=True, capture_output=True, text=True)


def _run_gate(repository: Path) -> subprocess.CompletedProcess[str]:
    powershell = shutil.which("powershell")
    assert powershell is not None
    return subprocess.run(
        [
            powershell,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(_GATE_SCRIPT),
            "-RepositoryRoot",
            str(repository),
        ],
        cwd=repository,
        capture_output=True,
        text=True,
    )


def _create_staged_repository(tmp_path: Path) -> Path:
    repository = tmp_path / "public-release"
    repository.mkdir()
    _run_git(repository, "init", "--quiet")
    _write_public_fixture_tree(repository)
    _run_git(repository, "add", "--all")
    return repository


def test_release_tree_gate_accepts_manifested_public_inputs(tmp_path: Path) -> None:
    result = _run_gate(_create_staged_repository(tmp_path))

    assert result.returncode == 0, result.stderr
    assert "Release-tree check passed" in result.stdout


def test_release_tree_gate_accepts_its_own_script(tmp_path: Path) -> None:
    repository = _create_staged_repository(tmp_path)
    script = repository / "scripts" / _GATE_SCRIPT.name
    script.parent.mkdir()
    shutil.copyfile(_GATE_SCRIPT, script)
    _run_git(repository, "add", "scripts")

    result = _run_gate(repository)

    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("private_path", ("C:" + "\\Users\\example\\capture.avi", "/" + "Users/example/capture.avi"))
def test_release_tree_gate_rejects_private_user_paths(tmp_path: Path, private_path: str) -> None:
    repository = _create_staged_repository(tmp_path)
    (repository / "README.md").write_text(private_path, encoding="utf-8")
    _run_git(repository, "add", "README.md")

    result = _run_gate(repository)

    assert result.returncode == 1
    assert "Possible private path or secret in: README.md" in result.stderr.replace("\r", "").replace("\n", "")


def test_release_tree_gate_rejects_forbidden_binary(tmp_path: Path) -> None:
    repository = _create_staged_repository(tmp_path)
    (repository / "private.adf").write_bytes(b"not public")
    _run_git(repository, "add", "private.adf")

    result = _run_gate(repository)

    assert result.returncode == 1
    assert "Forbidden extension: private.adf" in result.stderr.replace("\r", "").replace("\n", "")


def test_release_tree_gate_rejects_database_cache(tmp_path: Path) -> None:
    repository = _create_staged_repository(tmp_path)
    (repository / "databases" / "tosec.cache").write_bytes(b"local cache")
    _run_git(repository, "add", "databases/tosec.cache")

    result = _run_gate(repository)

    assert result.returncode == 1
    assert "databases/tosec.cache" in result.stderr.replace("\r", "").replace("\n", "")


def test_release_tree_gate_rejects_unmanifested_fixture(tmp_path: Path) -> None:
    repository = _create_staged_repository(tmp_path)
    unmanifested_fixture = repository / "unit-tests" / "fixtures" / "unmanifested.png"
    unmanifested_fixture.write_bytes(b"not allowlisted")
    _run_git(repository, "add", str(unmanifested_fixture.relative_to(repository)))

    result = _run_gate(repository)

    assert result.returncode == 1
    assert "Fixture is not allowlisted by manifest: unit-tests/fixtures/unmanifested.png" in result.stderr.replace(
        "\r", ""
    ).replace("\n", "")


@pytest.mark.parametrize("public_release", (False, True))
def test_prepare_release_tree_preserves_source_index_and_excludes_private_files(
    tmp_path: Path, public_release: bool
) -> None:
    repository = _create_staged_repository(tmp_path)
    scripts = repository / "scripts"
    scripts.mkdir()
    for name in ("check-release-tree.ps1", "prepare-release-tree.ps1"):
        shutil.copyfile(_PROJECT_ROOT / "scripts" / name, scripts / name)
    (scripts / "private-tool.py").write_text("print('private')\n", encoding="utf-8")
    helper = repository / "unit-tests" / "fixtures" / "identification" / "add_adf_name_case.py"
    helper.parent.mkdir()
    helper.write_text("print('helper')\n", encoding="utf-8")
    docs = repository / "docs"
    docs.mkdir()
    for name in ("TESTING.md", "VBS-ERRORS.md", "VBS-STRUCTURE.md"):
        (docs / name).write_text("Public documentation\n", encoding="utf-8")
    github = repository / ".github"
    github.mkdir()
    (github / "ci.yml").write_text("name: tests\n", encoding="utf-8")
    (repository / "obsolete.txt").write_text("Old release file\n", encoding="utf-8")
    (repository / "private.adf").write_bytes(b"not public")
    _run_git(repository, "add", "--all")
    original_index = subprocess.run(
        ["git", "ls-files", "--stage"], cwd=repository, check=True, capture_output=True, text=True
    ).stdout
    destination = tmp_path / "release-snapshot"
    powershell = shutil.which("powershell")
    assert powershell is not None

    command = [
        powershell,
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(scripts / "prepare-release-tree.ps1"),
        "-Destination",
        str(destination),
    ]
    result = subprocess.run(command, capture_output=True, text=True)

    assert result.returncode == 0, result.stderr
    assert "Release-tree check passed" in result.stdout
    assert (destination / "unit-tests" / "fixtures" / "sample.png").is_file()
    assert not (destination / "private.adf").exists()
    assert (repository / "private.adf").read_bytes() == b"not public"
    _run_git(destination, "config", "release.test", "preserved")
    (destination / "README.md").write_text("Local release edit\n", encoding="utf-8")
    (repository / "README.md").write_text("Updated release\n", encoding="utf-8")
    (repository / "obsolete.txt").unlink()
    command += ["-Update"]
    if public_release:
        command += ["-PublicRelease"]

    updated = subprocess.run(command, capture_output=True, text=True)

    assert updated.returncode == 0, updated.stderr
    assert (destination / "README.md").read_text(encoding="utf-8") == "Updated release\n"
    assert not (destination / "obsolete.txt").exists()
    assert (destination / "docs" / "VBS-STRUCTURE.md").is_file()
    assert (destination / "docs" / "TESTING.md").exists() is not public_release
    assert (destination / "docs" / "VBS-ERRORS.md").exists() is not public_release
    assert (destination / ".github").exists() is not public_release
    assert (destination / "scripts" / "check-release-tree.ps1").is_file()
    assert (destination / "scripts" / "prepare-release-tree.ps1").is_file()
    assert (destination / "scripts" / "private-tool.py").exists() is not public_release
    assert (destination / "fixtures-public-manifest.json").is_file()
    assert (destination / helper.relative_to(repository)).is_file()
    assert (
        subprocess.run(
            ["git", "config", "release.test"], cwd=destination, check=True, capture_output=True, text=True
        ).stdout.strip()
        == "preserved"
    )
    backups = list((repository / "tmp").glob("release-backup-*/README.md"))
    assert len(backups) == 1
    assert backups[0].read_text(encoding="utf-8") == "Local release edit\n"
    assert (
        subprocess.run(
            ["git", "ls-files", "--stage"], cwd=repository, check=True, capture_output=True, text=True
        ).stdout
        == original_index
    )
