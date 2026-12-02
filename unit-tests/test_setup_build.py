from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import Cython.Build
import pytest
import setuptools

_SETUP_PATH = Path(__file__).parents[1] / "setup.py"


def _load_setup_module(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(Cython.Build, "cythonize", lambda extensions, **_kwargs: extensions)
    monkeypatch.setattr(setuptools, "setup", lambda **_kwargs: None)
    spec = importlib.util.spec_from_file_location("vbss_setup", _SETUP_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("compiler_type", "expected"),
    (
        ("msvc", ["/O2"]),
        ("mingw32", ["-O2"]),
        ("cygwin", ["-O2"]),
        ("unix", ["-O2"]),
        ("unknown", []),
    ),
)
def test_mfm_compile_args_follow_compiler_syntax(monkeypatch, compiler_type: str, expected: list[str]) -> None:
    setup_module = _load_setup_module(monkeypatch)

    assert setup_module._mfm_compile_args(compiler_type) == expected


def test_mfm_build_ext_applies_flags_for_selected_compiler(monkeypatch) -> None:
    setup_module = _load_setup_module(monkeypatch)
    extension = SimpleNamespace(name="vbsdecode._mfm_accel", extra_compile_args=None)
    command = object.__new__(setup_module._MfmBuildExt)
    command.compiler = SimpleNamespace(compiler_type="mingw32")
    command.extensions = [extension]
    monkeypatch.setattr(setup_module.build_ext, "build_extensions", lambda _self: None)

    command.build_extensions()

    assert extension.extra_compile_args == ["-O2"]


def test_mfm_build_ext_continues_when_compiler_fails(monkeypatch, capsys) -> None:
    setup_module = _load_setup_module(monkeypatch)
    extension = SimpleNamespace(name="vbsdecode._mfm_accel", extra_compile_args=None)
    command = object.__new__(setup_module._MfmBuildExt)
    command.compiler = SimpleNamespace(compiler_type="msvc")
    command.extensions = [extension]
    wheel_command = SimpleNamespace(root_is_pure=False)
    command.distribution = SimpleNamespace(ext_modules=[extension], command_obj={"bdist_wheel": wheel_command})

    def raise_compiler_error(_self) -> None:
        raise setup_module.CCompilerError("compiler unavailable")

    monkeypatch.setattr(setup_module.build_ext, "build_extensions", raise_compiler_error)

    command.build_extensions()

    assert extension.extra_compile_args == ["/O2"]
    assert command.extensions == []
    assert command.distribution.ext_modules == []
    assert wheel_command.root_is_pure is True
    assert "Python fallback will be used" in capsys.readouterr().err
