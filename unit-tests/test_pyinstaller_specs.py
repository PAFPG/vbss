from __future__ import annotations

import ast
from pathlib import Path

import pytest


@pytest.mark.parametrize("spec_name", ("vbs.spec", "vbse.spec"))
def test_pyinstaller_specs_do_not_exclude_runtime_dependencies(spec_name: str) -> None:
    spec_path = Path(__file__).parents[1] / spec_name
    tree = ast.parse(spec_path.read_text(encoding="utf-8"), filename=str(spec_path))
    analysis_call = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "Analysis"
    )
    excludes = next(keyword.value for keyword in analysis_call.keywords if keyword.arg == "excludes")
    assert isinstance(excludes, ast.List)
    excluded_modules = {element.value for element in excludes.elts if isinstance(element, ast.Constant)}

    assert "backports.zstd" not in excluded_modules
    assert "email" not in excluded_modules


def test_decoder_executable_is_named_vbss() -> None:
    spec_path = Path(__file__).parents[1] / "vbs.spec"
    tree = ast.parse(spec_path.read_text(encoding="utf-8"), filename=str(spec_path))
    exe_call = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "EXE"
    )
    name = next(keyword.value for keyword in exe_call.keywords if keyword.arg == "name")
    assert isinstance(name, ast.Constant)
    assert name.value == "vbss"


@pytest.mark.parametrize("spec_name", ("vbs.spec", "vbse.spec"))
@pytest.mark.parametrize("target", ("EXE", "COLLECT"))
def test_pyinstaller_specs_enable_upx(spec_name: str, target: str) -> None:
    spec_path = Path(__file__).parents[1] / spec_name
    tree = ast.parse(spec_path.read_text(encoding="utf-8"), filename=str(spec_path))
    target_call = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == target
    )
    upx = next(keyword.value for keyword in target_call.keywords if keyword.arg == "upx")
    assert isinstance(upx, ast.Constant)
    assert upx.value is True
