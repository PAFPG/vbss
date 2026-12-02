from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_BUILD_EXT_PATH = Path(__file__).parents[1] / "build-ext.py"


def _load_build_ext_module():
    spec = importlib.util.spec_from_file_location("vbss_build_ext", _BUILD_EXT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_mingw_precedence(monkeypatch, tmp_path: Path) -> None:
    build_ext = _load_build_ext_module()
    ucrt = tmp_path / "ucrt" / "bin" / "clang.exe"
    ucrt.parent.mkdir(parents=True)
    ucrt.touch()
    msvcrt = tmp_path / "msvcrt" / "clang.exe"
    msvcrt.parent.mkdir()
    msvcrt.touch()
    monkeypatch.setenv("CLANG_MINGW_UCRT", str(ucrt.parents[1]))
    monkeypatch.setenv("CLANG_MINGW_MSVCRT", str(msvcrt))
    monkeypatch.setenv("CC", "unrelated-compiler")
    assert build_ext._resolve_clang() == ucrt
    assert build_ext._resolve_clang(str(msvcrt.parent)) == msvcrt
    monkeypatch.delenv("CLANG_MINGW_UCRT")
    assert build_ext._resolve_clang() == msvcrt


def test_invalid_ucrt_does_not_fall_back(monkeypatch, tmp_path: Path) -> None:
    build_ext = _load_build_ext_module()
    msvcrt = tmp_path / "clang.exe"
    msvcrt.touch()
    monkeypatch.setenv("CLANG_MINGW_MSVCRT", str(msvcrt))
    monkeypatch.setenv("CLANG_MINGW_UCRT", str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError, match="CLANG_MINGW_UCRT"):
        build_ext._resolve_clang()


def test_no_implicit_compiler_from_msvc_or_path(monkeypatch, tmp_path: Path) -> None:
    build_ext = _load_build_ext_module()
    compiler = tmp_path / "clang.exe"
    compiler.touch()
    monkeypatch.delenv("CLANG_MINGW_UCRT", raising=False)
    monkeypatch.delenv("CLANG_MINGW_MSVCRT", raising=False)
    for name in ("CLANG_MSVC", "CC", "PATH", "CLANG_DIR"):
        monkeypatch.setenv(name, str(compiler if name in {"CC", "CLANG_MSVC"} else tmp_path))
    with pytest.raises(FileNotFoundError, match="CLANG_MINGW_MSVCRT"):
        build_ext._resolve_clang()


@pytest.mark.parametrize("triple", ["x86_64-pc-windows-msvc", "i686-w64-windows-gnu"])
def test_windows_compiler_rejects_wrong_target(monkeypatch, tmp_path: Path, triple: str) -> None:
    build_ext = _load_build_ext_module()
    compiler = tmp_path / "clang.exe"
    compiler.touch()
    monkeypatch.setattr(build_ext.subprocess, "check_output", lambda *a, **kw: triple)
    with pytest.raises(ValueError, match=triple):
        build_ext._windows_compiler(str(compiler))


def test_clean_preserves_checked_in_c_fallback(monkeypatch, tmp_path: Path) -> None:
    build_ext = _load_build_ext_module()
    source_dir = tmp_path / "src" / "vbsdecode"
    source_dir.mkdir(parents=True)
    fallback_source = source_dir / "_mfm_accel.c"
    fallback_source.write_text("fallback source", encoding="utf-8")
    native_extension = source_dir / "_mfm_accel.pyd"
    native_extension.touch()
    build_dir = tmp_path / "build"
    build_dir.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(build_ext, "PYX_SOURCE", source_dir / "_mfm_accel.pyx")

    build_ext.clean()

    assert fallback_source.exists()
    assert not native_extension.exists()
    assert not build_dir.exists()
